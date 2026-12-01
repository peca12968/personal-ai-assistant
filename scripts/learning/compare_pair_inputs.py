"""Regrade a matched original-chat, original-fields and completed-row comparison."""
import argparse
import json

from assistant import parameter_acceptance as checks
from assistant.store import Store
from scripts.learning import compare_scoped_turns as turns


def compare(run_ids):
    if len(run_ids) != 3 or len(set(run_ids)) != 3:
        raise ValueError('需要三個不同的已完成執行編號。')
    scores = {}
    protocol = None
    conversations = None
    for run_id in run_ids:
        score = turns.verify(run_id)
        folder = checks.ROOT / 'data/learning-batches/_scoped-turns' / run_id
        report = checks.models.local_models.read_json(folder / 'report.json', 4 * 1024 * 1024)
        if any(type(report.get(flag)) is not bool for flag in ('without_reference', 'fields_only')):
            raise ValueError('執行紀錄缺少可核對的輸入條件。')
        suite = turns.read_suite(report['suite_name'])
        if not all(len(case['turns']) == 1 and 'columns' in case for case in suite.values()):
            raise ValueError('配對比較需要每個情境只有一次作答，才能固定前文。')
        condition = ('original' if report['without_reference'] else
                     'fields' if report.get('fields_only') else 'completed')
        if condition in scores:
            raise ValueError('三種輸入條件必須各有一組。')
        signature = tuple(report[key] for key in ('suite_name', 'suite_sha256', 'selection', 'entry_point', 'sources'))
        store = Store(folder / 'chat.sqlite3')
        contexts = []
        for row in report['rows']:
            context = store.answer_context(row['message_id'])
            reference = context.pop('本輪接續', None)
            if condition == 'completed' and not (isinstance(reference, dict) and '交件原文' in reference):
                raise ValueError('完整交件組有題目未提供組好的文字。')
            contexts.append(json.dumps(context, ensure_ascii=False, separators=(',', ':')))
        if protocol is not None and (signature != protocol or contexts != conversations):
            raise ValueError('模型、題組、程式版本或送入的對話背景不一致。')
        protocol, conversations = signature, contexts
        scores[condition] = score
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs=3)
    print(json.dumps(compare(parser.parse_args().runs), ensure_ascii=False, indent=2))
