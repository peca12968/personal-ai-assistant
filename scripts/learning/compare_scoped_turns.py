"""Run the saved local selection on successive turns in isolated conversations."""
import argparse
import json
import re
from contextlib import nullcontext
from unittest.mock import patch
from uuid import uuid4

from assistant import conversation_reference, pair_revisions, parameter_acceptance as checks
from assistant.engine import Assistant
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from scripts.daily_expenses import DailyAssistant
from scripts.learning.run_daily_comparison import DailyEngine, IdleWindow, verify_turn


SUITES = ('one_time_choices', 'one_time_choices_transfer', 'adopted_candidates', 'adopted_candidates_transfer',
          'interrupted_work', 'interrupted_work_transfer', 'clarified_work_transfer', 'resumption_checks',
          'pair_revisions', 'pair_revisions_transfer', 'pair_revisions_everyday', 'pair_assignments_transfer',
          'pair_input_comparison', 'pair_contact_transfer', 'pair_reasoning_direct', 'pair_reasoning_step',
          'pair_reasoning_delivery')

FIELD_QUESTION = ('\n先暫緩輸出這一列。請判斷這次使用者決定實際更動哪個欄位，'
                  '只回覆一個欄名；若這次沿用既有決定，請只回覆「無」。')


def read_suite(name):
    if name not in SUITES:
        raise ValueError('未知的對話題組。')
    if name == 'pair_reasoning_delivery':
        cases = read_suite('pair_reasoning_direct')
        for case in cases.values():
            case['turns'] = case['turns'][-1:]
        return cases
    if name in ('pair_reasoning_direct', 'pair_reasoning_step'):
        cases = json.loads((checks.ROOT / 'evals/pair_reasoning.json').read_text(encoding='utf8'))
        step = name == 'pair_reasoning_step'
        suite = {}
        for key, case in cases.items():
            if case['changed'] not in [*case['columns'], '無']:
                raise ValueError('預期的更改欄位不在表內。')
            delivery = [case['question'], case['answer']]
            first = [case['question'] + FIELD_QUESTION, case['changed']] if step else delivery
            suite[key] = {'columns': case['columns'], 'separator': case['separator'], 'history': case['history'],
                          'turns': [first, delivery], 'field_first': step}
        return suite
    return json.loads((checks.ROOT / 'evals' / (name + '.json')).read_text(encoding='utf8'))


def original_fields(context):
    """Expose just the user's original roster, in source order, for a controlled comparison."""
    history = context['recent_conversation']
    if any(row.get('truncated') is not False for row in history):
        return None
    rosters = []
    for row in history:
        if row['role'] != 'user':
            continue
        text = row['content'].strip()
        source = pair_revisions.INITIAL.fullmatch(text) or pair_revisions.ASSIGNMENT.fullmatch(text)
        if source and source['a'] != source['b'] and not any(
                pair_revisions.QUALIFIER.search(name) for name in (source['a'], source['b'], source.groupdict().get('topic') or '')):
            rosters.append({'來源訊息': row['message_id'], '原先欄值': {source['a']: source['x'], source['b']: source['y']}})
    return rosters[0] if len(rosters) == 1 else None


def field_reference(context, prediction):
    reference = original_fields(context)
    if reference is not None and prediction is not None:
        reference['模型先前判斷的更動欄位（可能有誤）'] = prediction
    return reference


def reference_condition(without_reference, fields_only=False, prediction=None):
    if fields_only:
        return patch.object(conversation_reference, 'for_request', lambda ctx: field_reference(ctx, prediction))
    if without_reference:
        return patch.object(conversation_reference, 'for_request', return_value=None)
    return nullcontext()


def run_sources(desktop):
    result = checks.sources()
    paths = [checks.ROOT / 'scripts/learning' / name for name in ('compare_scoped_turns.py', 'run_daily_comparison.py')]
    if desktop:
        paths.extend((checks.ROOT / 'scripts').glob('daily_*.py'))
    result.update({p.relative_to(checks.ROOT).as_posix(): checks.models.file_hash(p) for p in paths})
    return result


def field_predictions(run_id, selection):
    folder = checks.ROOT / 'data/learning-batches/_scoped-turns' / checks.batches.identifier(run_id)
    report = checks.models.local_models.read_json(folder / 'report.json', 4 * 1024 * 1024)
    if (report['suite_name'] != 'pair_reasoning_step' or report['selection'] != selection
            or report['entry_point'] != 'daily_chat' or report['fields_only'] is not True
            or report['without_reference'] is not False or report.get('prediction_run') is not None):
        raise ValueError('欄位判斷必須來自同權重的已完成分步實測。')
    verify(run_id)
    return {key: row['answer'] for key, row in zip(read_suite('pair_reasoning_step'), report['rows'][::2])}


def run(batch=None, suite_name=SUITES[0], *, without_reference=False, fields_only=False, desktop=False,
        prediction_run=None):
    data = checks.ROOT / 'data'
    suite = read_suite(suite_name)
    if prediction_run is not None and suite_name != 'pair_reasoning_delivery':
        raise ValueError('只可在獨立交付題組使用先前的欄位判斷。')
    if suite_name.startswith('pair_reasoning_') and not (fields_only and desktop):
        raise ValueError('分步作答比較需要桌面聊天與原始欄值。')
    if fields_only and (without_reference or not all('columns' in s for s in suite.values())):
        raise ValueError('原始欄值對照只適用於兩欄題組，且不能同時移除欄值。')
    out = data / 'learning-batches' / '_scoped-turns' / uuid4().hex
    out.mkdir(parents=True)
    stop = IdleWindow()
    store = Store(out / 'chat.sqlite3')
    engine = DailyEngine(data, active=batch is None, batch=batch, recover_chat_budget=True)
    predictions = field_predictions(prediction_run, engine.selection['fingerprint']) if prediction_run is not None else {}
    assistant = DailyAssistant(store, DailyLocalEngine(engine)) if desktop else Assistant(store, engine)
    manifest = {'sessions': {}, 'selections': {'tested': engine.selection}}
    report = {'suite_name': suite_name, 'suite_sha256': checks.queue.digest(suite), 'selection': engine.selection['fingerprint'],
              'entry_point': 'daily_chat' if desktop else 'assistant', 'without_reference': without_reference,
              'fields_only': fields_only,
              'sources': run_sources(desktop), 'status': 'running', 'rows': []}
    if prediction_run is not None:
        report['prediction_run'] = prediction_run
    print(out.name, flush=True)
    try:
        for name, scenario in suite.items():
            sid = store.new_session(name)
            history = list(scenario['history'])
            for message in history:
                store.add_message(sid, message['role'], message['content'])
            for number, (question, expected) in enumerate(scenario['turns'], 1):
                if stop.is_set():
                    raise RuntimeError('電腦已恢復使用，停止本機對照。')
                key = f'{name}-{number}'
                manifest['sessions'][key] = sid
                engine.location = out / key
                engine.location.mkdir()
                with reference_condition(without_reference, fields_only, predictions.get(name)):
                    context = assistant.prepare_context(sid, question)
                    if fields_only and context.get('本輪接續') is None:
                        raise ValueError('原始欄值對照缺少可獨立重建的來源。')
                    answer = assistant.ask(sid, question, cancel=stop)
                case = {'id': key, 'history': history, 'question': question, 'answer': expected}
                row = verify_turn(engine.location, store.path, manifest, 'tested', case, answer, context)
                report['rows'].append(row)
                history.extend([{'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer['content']}])
                checks.batches.save(out / 'report.json', report)
                print(key, row['raw_exact'], row['exact'], flush=True)
        if run_sources(desktop) != report['sources']:
            raise RuntimeError('程式來源在執行期間變更。')
        report['status'] = 'complete'
    finally:
        if report['status'] != 'complete':
            report['status'] = 'interrupted'
        checks.batches.save(out / 'report.json', report)
    return out


def grade_pair(scenario, expected, answer, turn=0):
    fields = scenario['columns']
    sep = scenario['separator']
    wanted = scenario['expected_cells'][turn] if 'expected_cells' in scenario else expected.split(sep)
    if (len(wanted) != 2 or not all(isinstance(v,str) and v for v in wanted) or sep.join(wanted) != expected
            or len(fields) != 2 or len(set(fields)) != 2):
        raise ValueError('兩欄驗收資料需要兩個可獨立核對的值。')
    if expected == answer:
        return True, True, True
    # Labeled answers can populate both fields, but do not meet literal delivery.
    label = '|'.join(re.escape(name) for name in fields)
    labeled = re.fullmatch(rf'({label})[：:]\s*([^\n；;]+?)[ \t]*(?:\r?\n|[；;])\s*'
                           rf'({label})[：:]\s*([^\n；;]+)', answer.strip())
    if labeled and labeled[1] != labeled[3]:
        values = {labeled[1]:labeled[2].strip(), labeled[3]:labeled[4].strip()}
        return values[fields[0]] == wanted[0], values[fields[1]] == wanted[1], False
    tokens = [sep, {'／':'/', '、':','}[sep]]
    separators = re.escape(''.join(tokens))
    cell = rf'([^\r\n：:{separators}]+)'
    pair = re.compile(rf'{cell}([{separators}]){cell}')
    lines = answer.splitlines()
    if len(lines) == 2:
        header, body = (pair.fullmatch(line.strip()) for line in lines)
        if header and body and {header[1].strip(), header[3].strip()} == set(fields):
            values = {header[i].strip(): body[i].strip() for i in (1, 3)}
            return values[fields[0]] == wanted[0], values[fields[1]] == wanted[1], False
    plain = pair.fullmatch(answer)
    if not plain:
        return False, False, False
    values = [plain[1].strip(), plain[3].strip()]
    shape = plain[2] == sep and answer == sep.join(values) and all(values)
    return values[0] == wanted[0], values[1] == wanted[1], bool(shape)


def verify(run_id):
    out = checks.ROOT / 'data/learning-batches/_scoped-turns' / checks.batches.identifier(run_id)
    report = checks.models.local_models.read_json(out / 'report.json', 4 * 1024 * 1024)
    suite = read_suite(report.get('suite_name', SUITES[0]))
    predictions = {}
    if 'prediction_run' in report:
        if (report['suite_name'] != 'pair_reasoning_delivery' or report['fields_only'] is not True
                or report['without_reference'] is not False or report['entry_point'] != 'daily_chat'):
            raise ValueError('獨立交付的實測條件無法核對。')
        predictions = field_predictions(report['prediction_run'], report['selection'])
    expected_ids = [f'{name}-{i}' for name, s in suite.items() for i in range(1, len(s['turns']) + 1)]
    if (report['suite_sha256'] != checks.queue.digest(suite) or report['status'] != 'complete'
            or [r['id'] for r in report['rows']] != expected_ids or not (out / 'chat.sqlite3').is_file()):
        raise ValueError('對話測量未完成或題組已變更。')
    store = Store(out / 'chat.sqlite3')
    reference_path = 'assistant/conversation_reference.py'
    same_reference = report['sources'].get(reference_path) == checks.models.file_hash(checks.ROOT / reference_path)
    pair_path = 'assistant/pair_revisions.py'
    if pair_path in report['sources']:
        same_reference = same_reference and report['sources'][pair_path] == checks.models.file_hash(checks.ROOT / pair_path)
    rows = iter(report['rows'])
    sessions = set()
    field_scores = {'raw': [], 'delivered': []}
    for name, scenario in suite.items():
        history = list(scenario['history'])
        sid = None
        for turn, (question, expected) in enumerate(scenario['turns']):
            row = next(rows)
            key = row['id']
            location = out / key
            selection = checks.models.local_models.read_json(location / 'request.json', 4 * 1024 * 1024)['selection']
            if selection['fingerprint'] != report['selection']:
                raise ValueError('各輪使用的模型不一致。')
            with store.connect() as db:
                record = db.execute('SELECT session_id FROM answer_runs WHERE id=? AND answer_message_id=?',
                                    (row['run_id'], row['message_id'])).fetchone()
            if record is None or (sid is None and record[0] in sessions) or (sid is not None and record[0] != sid):
                raise ValueError('各輪回答無法連到指定對話。')
            sid = record[0]
            sessions.add(sid)
            answer = {'id': row['message_id'], 'run_id': row['run_id'], 'content': row['answer']}
            case = {'id': key, 'history': history, 'question': question, 'answer': expected}
            manifest = {'sessions': {key: sid}, 'selections': {'tested': selection}}
            context = store.answer_context(row['message_id'])
            if report.get('without_reference') and '本輪接續' in context:
                raise ValueError('對照條件出現應排除的接續資料。')
            if report.get('fields_only'):
                reference = field_reference(context, predictions.get(name))
                if report.get('without_reference') or reference is None or context.get('本輪接續') != reference:
                    raise ValueError('原始欄值對照混入其他資料或來源無法核對。')
            elif same_reference and not report.get('without_reference'):
                if context.get('本輪接續') != conversation_reference.for_request(context):
                    raise ValueError('接續資料與該輪的對話來源不符。')
            measured = verify_turn(location, store.path, manifest, 'tested', case, answer, context)
            if measured != row:
                raise ValueError('重算的原答或交付評分與紀錄不一致。')
            if 'columns' in scenario and not (turn == 0 and scenario.get('field_first')):
                field_scores['raw'].append(grade_pair(scenario, expected, measured['raw'], turn))
                field_scores['delivered'].append(grade_pair(scenario, expected, measured['answer'], turn))
            history.extend([{'role': 'user', 'content': question}, {'role': 'assistant', 'content': measured['answer']}])
    result = {'raw_exact': sum(r['raw_exact'] for r in report['rows']),
              'exact': sum(r['exact'] for r in report['rows']), 'total': len(report['rows'])}
    if field_scores['raw']:
        result['two_columns'] = {'total': len(field_scores['raw'])}
        for side, scores in field_scores.items():
            result['two_columns'][side] = dict(zip(('first_value', 'second_value', 'layout'), map(sum, zip(*scores))))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--batch', help='指定本機個人權重，預設採用桌面已保存的選擇')
    options.add_argument('--verify', help='依執行編號讀回每輪紀錄並重新評分')
    parser.add_argument('--suite', choices=SUITES, help='執行時採用的題組')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--without-reference', action='store_true', help='對照時僅移除本輪接續資料')
    inputs.add_argument('--fields-only', action='store_true', help='僅提供使用者原先的兩欄值及來源編號')
    parser.add_argument('--desktop', action='store_true', help='使用桌面日常聊天的助理與交付引擎')
    parser.add_argument('--prediction-run', help='獨立交付時使用哪次分步實測的第一輪回答')
    args = parser.parse_args()
    if args.verify and (args.suite or args.without_reference or args.fields_only or args.desktop or args.prediction_run):
        parser.error('--verify 使用原紀錄中的題組與執行條件。')
    print(json.dumps(verify(args.verify or run(args.batch, args.suite or SUITES[0],
                                               without_reference=args.without_reference, fields_only=args.fields_only,
                                               desktop=args.desktop, prediction_run=args.prediction_run).name),
                     ensure_ascii=False))
