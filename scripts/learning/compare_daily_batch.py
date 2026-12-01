"""Compare the desktop text path on a private, fixed suite without changing the active model."""
import argparse
import json
from pathlib import Path
import sqlite3
import uuid

from assistant import learned_models, learning_batches as batches, local_models, parameter_acceptance
from assistant.engine import EngineError
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from scripts.daily_expenses import DailyAssistant


class ObservedEngine(LocalEngine):
    """Observe successful local inferences before the desktop delivery layer."""

    def _answer(self, payload, texts, cancel):
        answer, receipt = super()._answer(payload, texts, cancel)
        self.outputs.append(receipt['raw_answer'] if receipt else answer)
        return answer, receipt


def sources():
    files = list((batches.ROOT / 'scripts').glob('daily*.py')) + [Path(__file__).resolve()]
    return {**parameter_acceptance.sources(), **{
        file.relative_to(batches.ROOT).as_posix(): batches.file_hash(file) for file in files}}


def turn(store, engine, case):
    session = store.new_session()
    for message in case['history']:
        store.add_message(session, message['role'], message['content'])
    engine.outputs = []
    app = DailyAssistant(store, DailyLocalEngine(engine))
    row = {'id': case['id'], 'session': session}
    try:
        reply = app.ask(session, case['question'])
    except EngineError as error:
        row.update(error=error.code, message=str(error))
    else:
        saved = store.messages(session, 1)[0]
        if saved['role'] != 'assistant' or saved['content'] != reply['content']:
            raise ValueError('日常交付與保存的答案不符。')
        context = store.answer_context(saved['id'])
        if engine.outputs and context.get('engine_selection') != engine.describe():
            raise ValueError('日常回答的引擎指紋不符。')
        row.update(answer=reply['content'], message_id=saved['id'])
    row['model_outputs'] = list(engine.outputs)
    return row


def summarize(cases, replies):
    rows = {row['id']: row for row in replies}
    if list(rows) != [case['id'] for case in cases] or len(replies) != len(cases):
        raise ValueError('未取得完整且不重複的案例紀錄。')
    scores = {}
    for group in ('target', 'control'):
        selected = [case for case in cases if case['group'] == group]
        scores[group] = {
            'total': len(selected),
            'delivered_exact': sum(rows[c['id']].get('answer') == c['answer'] for c in selected),
            'single_model_output_exact': sum(
                'answer' in rows[c['id']] and rows[c['id']]['model_outputs'] == [c['answer']] for c in selected),
            'errors': sum('error' in rows[c['id']] for c in selected),
        }
    return scores


def compare(data_dir, suite, candidate, baseline=None):
    cases = parameter_acceptance.suite(suite)['cases']
    source_hashes = sources()
    batches.identifier(candidate)
    if baseline is not None:
        batches.identifier(baseline)
    if candidate == baseline:
        raise ValueError('比較需要兩個不同版本。')
    # Validate the candidates and their current confirmed sources before writing.
    learned_models.select(data_dir, batch=candidate)
    if baseline:
        learned_models.select(data_dir, batch=baseline)
    folder = data_dir / 'learning-batches' / '_daily_comparisons' / uuid.uuid4().hex
    folder.mkdir(parents=True)
    engines, stores = {}, {}
    for label, batch in [('baseline', baseline), ('candidate', candidate)]:
        store = Store(folder / label / 'assistant.sqlite3')
        # A new store with no saved choice selects the base through the same
        # personal-chat launch path; the user's active selection is untouched.
        engines[label] = ObservedEngine(data_dir if batch else store.path.parent, batch=batch,
                                        active=batch is None, recover_chat_budget=True)
        stores[label] = store
    batches.save(folder / 'plan.json', {'cases': cases, 'sources': source_hashes, 'selections': {
        label: engine.describe() for label, engine in engines.items()}})
    replies = {label: [] for label in engines}
    for case in cases:
        for label, engine in engines.items():
            replies[label].append(turn(stores[label], engine, case))
            batches.save(folder / 'responses.json', replies)
    for engine in engines.values():
        learned_models.validate(engine.selection)
    if sources() != source_hashes:
        raise ValueError('對照期間日常程式已變更，保留逐題結果但不計總分。')
    scores = {label: summarize(cases, rows) for label, rows in replies.items()}
    batches.save(folder / 'scores.json', scores)
    return folder, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=batches.ROOT / 'data')
    parser.add_argument('--suite', required=True, type=Path)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--baseline', help='Optional earlier confirmed batch; otherwise use the unadapted base.')
    args = parser.parse_args()
    try:
        suite = local_models.read_json(args.suite, 1024 * 1024)
        folder, scores = compare(args.data_dir.resolve(), suite, args.candidate, args.baseline)
    except (OSError, KeyError, ValueError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f'日常模型對照未完成：{error}\n')
    print(json.dumps({'folder': str(folder), 'scores': scores}, ensure_ascii=False, indent=2))
    return int(any(group['errors'] for model in scores.values() for group in model.values()))


if __name__ == '__main__':
    raise SystemExit(main())
