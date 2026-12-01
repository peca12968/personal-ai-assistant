"""Compare a direct answer, a second direct attempt and a field-first answer on the same tasks."""
import argparse
from datetime import datetime
import json

from assistant.store import Store
from scripts.learning import compare_scoped_turns as turns

ARMS = ('pair_reasoning_direct', 'pair_reasoning_step')


def common_context(context, previous_attempt):
    # verify() independently binds the actual questions, earlier replies and complete worker input.
    shared = dict(context)
    shared.pop('current_request')
    if previous_attempt is not None:
        attempts = context['answer_attempts']
        if len(attempts) != 1 or any(attempts[0].get(k) != v for k, v in previous_attempt.items()):
            raise ValueError('第二次回答引用的執行紀錄無法核對。')
        trial_metadata = {'id', 'session_id', 'started_at', 'finished_at'}
        shared['answer_attempts'] = [{k: v for k, v in attempts[0].items() if k not in trial_metadata}]
        shared['recent_conversation'] = shared['recent_conversation'][:-2]
    return json.dumps(shared, ensure_ascii=False, separators=(',', ':'))


def read_arm(run_id):
    turns.verify(run_id)
    folder = turns.checks.ROOT / 'data/learning-batches/_scoped-turns' / run_id
    report = turns.checks.models.local_models.read_json(folder / 'report.json', 4 * 1024 * 1024)
    arm = report['suite_name']
    if (arm not in ARMS or report['entry_point'] != 'daily_chat'
            or report['fields_only'] is not True or report['without_reference'] is not False):
        raise ValueError('比較需要指定的兩組桌面原始欄值實測。')
    cases = turns.read_suite(arm)
    store = Store(folder / 'chat.sqlite3')
    results = []
    shared = []
    rows = iter(report['rows'])
    with store.connect() as db:
        for case in cases.values():
            previous_attempt = None
            for index, (question, expected) in enumerate(case['turns']):
                row = next(rows)
                context = store.answer_context(row['message_id'])
                trail = context['recent_conversation']
                if index and [(m['role'], m['content']) for m in trail[-2:]] != [
                        ('user', first_question), ('assistant', first_answer)]:
                    raise ValueError('模型的第二次作答沒有取得自己的第一次回答。')
                first_question, first_answer = question, row['answer']
                shared.append(common_context(context, previous_attempt))
                attempt = db.execute('''SELECT id, session_id, user_message_id, answer_message_id, status,
                                               error_code, started_at, finished_at FROM answer_runs WHERE id=?''',
                                     (row['run_id'],)).fetchone()
                previous_attempt = dict(attempt)
                start = datetime.fromisoformat(attempt['started_at'])
                finish = datetime.fromisoformat(attempt['finished_at'])
                seconds = (finish - start).total_seconds()
                if seconds < 0:
                    raise ValueError('模型執行時間不符。')
                result = {'exact': row['exact'], 'raw_exact': row['raw_exact'], 'seconds': seconds}
                if index or not case['field_first']:
                    a, b, layout = turns.grade_pair(case, expected, row['answer'], index)
                    result.update(first_cell=a, second_cell=b, layout=layout)
                results.append(result)
    return arm, (report['selection'], report['sources'], shared), results


def summarize(rows):
    keys = tuple(rows[0])
    return {**{k: sum(row[k] for row in rows) for k in keys}, 'calls': len(rows)}


def compare(first, second):
    a, protocol_a, rows_a = read_arm(first)
    b, protocol_b, rows_b = read_arm(second)
    if {a, b} != set(ARMS) or protocol_a != protocol_b:
        raise ValueError('兩組的題目背景、模型、程式版本或輸入條件不符。')
    direct, step = (rows_a, rows_b) if a == ARMS[0] else (rows_b, rows_a)
    return {'direct': summarize(direct[::2]), 'direct_repeat': summarize(direct[1::2]),
            'identify_field': summarize(step[::2]), 'after_field': summarize(step[1::2])}


def compare_isolated(control_id, hinted_id):
    arms = []
    inputs = []
    for run_id in (control_id, hinted_id):
        score = turns.verify(run_id)
        folder = turns.checks.ROOT / 'data/learning-batches/_scoped-turns' / run_id
        report = turns.checks.models.local_models.read_json(folder / 'report.json', 4 * 1024 * 1024)
        if (report['suite_name'] != 'pair_reasoning_delivery' or report['entry_point'] != 'daily_chat'
                or report['without_reference'] is not False or report['fields_only'] is not True
                or ('prediction_run' in report) != bool(arms)):
            raise ValueError('需要依序指定獨立交付的直接組及帶欄位判斷組。')
        store = Store(folder / 'chat.sqlite3')
        shared = []
        for row in report['rows']:
            ctx = store.answer_context(row['message_id'])
            if 'prediction_run' in report:
                del ctx['本輪接續']['模型先前判斷的更動欄位（可能有誤）']
            shared.append(json.dumps(ctx, ensure_ascii=False, separators=(',', ':')))
        inputs.append((report['suite_sha256'], report['selection'], report['sources'], shared))
        arms.append((score, [r['raw'] for r in report['rows']]))
    if inputs[0] != inputs[1]:
        raise ValueError('兩組的實際原對話、起始欄值、權重或程式版本有差異。')
    return {'direct': arms[0][0], 'with_prediction': arms[1][0],
            'raw_answers_changed': sum(a != b for a, b in zip(arms[0][1], arms[1][1]))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated', action='store_true', help='比較獨立交付的直接組與帶欄位判斷組')
    parser.add_argument('runs', nargs=2)
    args = parser.parse_args()
    print(json.dumps((compare_isolated if args.isolated else compare)(*args.runs), ensure_ascii=False, indent=2))
