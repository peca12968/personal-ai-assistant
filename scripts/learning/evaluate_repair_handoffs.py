"""Run successive repair handoff requests in isolated desktop chats on local weights."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from assistant import learned_models, learning_batches as batches, response_delivery
from assistant.engine import EngineError
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from scripts.daily_expenses import DailyAssistant
from scripts.learning.compare_daily_batch import ObservedEngine, sources


def evaluate(batch, suite):
    data = batches.ROOT / 'data'
    engine = ObservedEngine(data, batch=batch, active=batch is None, recover_chat_budget=True)
    cases = json.loads(suite.read_text(encoding='utf8'))
    folder = data / 'learning-batches' / '_repair_handoffs' / uuid4().hex
    folder.mkdir(parents=True)
    store = Store(folder / 'chat.sqlite3')
    app = DailyAssistant(store, DailyLocalEngine(engine))
    fingerprints = sources()
    runner = batches.file_hash(Path(__file__))
    batches.save(folder / 'plan.json', {'cases': cases, 'selection': engine.describe(), 'sources': fingerprints,
                                        'runner': runner})
    print(folder, flush=True)
    rows = []
    for case in cases:
        sid = store.new_session()
        for index, turn in enumerate(case['turns'], 1):
            engine.outputs = []
            try:
                reply = app.ask(sid, turn['question'])
            except EngineError as error:
                rows.append({'case': case['id'], 'turn': index, 'session': sid, 'error': error.code})
                batches.save(folder / 'results.json', rows)
                print(case['id'], index, error.code, flush=True)
                break
            answer = reply['content']
            context = store.answer_context(reply['id'])
            receipt = response_delivery.read(store, reply['id'])
            raw = receipt['raw_answer'] if receipt else answer
            if (engine.outputs != [raw] or store.messages(sid, 1)[0]['content'] != answer
                    or context['engine_selection'] != engine.describe() or context['current_request'] != turn['question']):
                raise ValueError('實際模型回答、交付或選用權重不符。')
            rows.append({'case': case['id'], 'turn': index, 'session': sid, 'id': reply['id'],
                         'task': 'clarification' if turn['clarification'] else 'handoff',
                         'raw': raw, 'answer': answer,
                         'missing_terms': [word for word in turn['required'] if word not in answer],
                         'forbidden_terms': [word for word in turn['forbidden'] if word in answer]})
            batches.save(folder / 'results.json', rows)
            print(case['id'], index, repr(answer), flush=True)
    learned_models.validate(engine.selection)
    if fingerprints != sources() or runner != batches.file_hash(Path(__file__)):
        raise ValueError('實測期間日常程式已變更。')
    completed = sum('answer' in row for row in rows)
    planned = sum(len(case['turns']) for case in cases)
    batches.save(folder / 'status.json', {'answered_turns': completed, 'planned_turns': planned})
    return completed == planned


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', help='A local personal batch ID, otherwise use the saved local selection.')
    parser.add_argument('--suite', type=Path, default=batches.ROOT / 'evals/repair_handoffs.json')
    args = parser.parse_args()
    raise SystemExit(0 if evaluate(args.batch, args.suite) else 1)
