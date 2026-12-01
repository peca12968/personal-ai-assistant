"""Compare local notice drafts with and without the source reference on identical weights."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import re
from unittest.mock import patch
from uuid import uuid4

from assistant import learned_models, learning_batches as batches, response_delivery
from assistant.store import Store
from scripts import daily_dialogue
from scripts.learning.compare_daily_batch import ObservedEngine, sources, turn


def run_sources():
    runner = Path(__file__).resolve()
    return {**sources(), runner.relative_to(batches.ROOT).as_posix(): batches.file_hash(runner)}


def assess(case, answer):
    order = [answer.find(value) for value in case.get('ordered', [])]
    facts = (all(value in answer for value in case['required'])
             and not any(value in answer for value in case['forbidden'])
             and not (case.get('no_clock') and re.search(r'\d{1,2}[：:]\d\d|[\d零一二兩三四五六七八九十]+[點時]', answer))
             and all(any(value in answer for value in options) for options in case.get('any', []))
             and all(index >= 0 for index in order) and order == sorted(order))
    repeats_request = bool(re.search(r'(?:幫我|帮我|請|请)(?:寫|写|整理成|改寫)', answer))
    greeting = (r'^\s*(?:親愛的|各位)?' + re.escape(case['audience'])
                + r'(?:們)?(?:您好|你好|大家好|好|請注意)?[，,：:！!\s]')
    addresses_reader = bool(re.match(greeting, answer))
    return {'matches_terms': facts, 'repeats_request': repeats_request,
            'names_audience': case['audience'] in answer, 'addresses_reader': addresses_reader,
            'meets_requirements': facts and not repeats_request and (not case.get('require_salutation') or addresses_reader)}


def compare(batch, suite):
    data = batches.ROOT / 'data'
    cases = json.loads((batches.ROOT / 'evals' / (suite + '.json')).read_text(encoding='utf8'))
    engine = ObservedEngine(data, batch=batch, active=batch is None, recover_chat_budget=True)
    out = data / 'learning-batches' / '_notice_rewrites' / uuid4().hex
    out.mkdir(parents=True)
    fingerprints = run_sources()
    batches.save(out / 'plan.json', {'suite': suite, 'cases': cases, 'selection': engine.describe(),
                                     'sources': fingerprints})
    print(out, flush=True)
    stores = {phase: Store(out / (phase + '.sqlite3')) for phase in ('without_source', 'with_source')}
    results = []
    for case in cases:
        baseline = None
        for phase, store in stores.items():
            condition = (patch.object(daily_dialogue, 'notice_reference', return_value=None)
                         if phase == 'without_source' else nullcontext())
            with condition:
                row = turn(store, engine, {'history': [], **case})
            if 'error' in row or len(row['model_outputs']) != 1:
                raise RuntimeError(f"未取得單次本機模型回答：{case['id']} / {phase} / {row.get('error')}")
            context = store.answer_context(row['message_id'])
            receipt = response_delivery.read(store, row['message_id'])
            saved_raw = receipt['raw_answer'] if receipt else row['answer']
            if saved_raw != row['model_outputs'][0]:
                raise ValueError('保存的模型原答與實際回答不一致。')
            other_fields = {key: value for key, value in context.items() if key != 'notice_source'}
            if phase == 'without_source':
                baseline = other_fields
            elif other_fields != baseline:
                raise ValueError('兩組送入模型的其他背景不一致。')
            row.update(phase=phase, source=context.get('notice_source'),
                       raw_review=assess(case, row['model_outputs'][0]), review=assess(case, row['answer']))
            results.append(row)
            batches.save(out / 'results.json', results)
            print(phase, row['id'], repr(row['answer']), flush=True)
    learned_models.validate(engine.selection)
    if run_sources() != fingerprints:
        raise ValueError('對照期間程式來源已變更。')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', help='Use a specific personal batch, otherwise use the saved local selection.')
    parser.add_argument('--suite', choices=('notice_rewrite', 'notice_rewrite_transfer', 'notice_rewrite_followup',
                                           'notice_revision', 'notice_revision_sources'),
                        default='notice_rewrite')
    args = parser.parse_args()
    compare(args.batch, args.suite)
