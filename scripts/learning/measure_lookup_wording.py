"""Compare wording on fixed conversations and the same reloaded adapter."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import measure_lookup_authority as previous
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


study = previous.study
read = study.read
WORDING = {
    'original-order': '照原問題的順序重列兩個原值，用頓號隔開。',
    'ordinal': '用前面那份。如果仍待核准，先說明原因，再問同一欄。',
}


def pairs(suite):
    for before in suite['evaluation']:
        if before['intent'] in WORDING:
            yield before, {**before, 'id': before['id'] + '/explicit', 'messages': [
                *before['messages'][:-1], {'role': 'user', 'content': WORDING[before['intent']]}]}


def build(reference):
    old, baseline = previous.inputs(reference)
    receipt, _ = study.lora.result(reference, 'baseline', old)
    if receipt['weights'] != old['starting_adapter']['weights']:
        raise ValueError('同權重的原問法收據無法核對。')
    suite = {'evaluation': [after for _, after in pairs(baseline)]}
    new = {digest(row['messages']) for row in suite['evaluation']}
    if len(new) != 32 or new & {digest(row['messages']) for row in baseline['evaluation']}:
        raise ValueError('32 道改寫必須各自唯一，且有不同的原問法。')
    plan = {key: old[key] for key in ('model', 'starting_adapter')}
    plan.update(reference=reference.parent.name, arm=reference.name, previous=digest(old),
                previous_receipt=digest(receipt), suite=digest(suite), source=file_hash(Path(__file__)))
    return plan, suite, baseline


def prepare(folder, reference):
    plan, suite, _ = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    print('Frozen 32 one-message wording contrasts', flush=True)


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, _ = build(local_folder(plan['reference']) / plan['arm'])
    if plan != rebuilt or read(folder / 'suite.json') != suite:
        raise ValueError('固定的原始前文、改寫或權重已變動。')
    return plan, suite


def grade(cases, raw, tokenizer):
    encode = study.worker.trainer.approvals.prior.tokens
    signatures = [digest(encode(tokenizer, row)) for row in cases]
    return study.evaluator.parent.previous.prior.evaluate_rows(cases, raw, signatures, tokenizer)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    reference = local_folder(plan['reference']) / plan['arm']
    old, baseline = previous.inputs(reference)
    old_receipt, old_raw = study.lora.result(reference, 'baseline', old)
    receipt, raw = study.lora.result(folder, 'baseline', plan)
    if receipt['weights'] != old_receipt['weights'] or digest(old_receipt) != plan['previous_receipt']:
        raise ValueError('改寫與原問法的實際權重不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    answer_by_id = dict(zip((row['id'] for row in baseline['evaluation']),
                            grade(baseline['evaluation'], old_raw, tokenizer), strict=True))
    groups, results = defaultdict(Counter), []
    for (before, after), (new, is_right) in zip(pairs(baseline), grade(suite['evaluation'], raw, tokenizer), strict=True):
        original, was_right = answer_by_id[before['id']]
        label = f"{after['state']}/{after['intent']}"
        for tag in ('overall', label):
            groups[tag].update(total=1, original=was_right, explicit=is_right,
                               gained=is_right and not was_right, lost=was_right and not is_right)
        results.append({'id': after['id'], 'expect': after['expected'], 'before': original, 'after': new,
                        'before_exact': was_right, 'after_exact': is_right})
    save(folder / 'graded.json', results)
    save(folder / 'scores.json', {'groups': groups, 'original_receipt': digest(old_receipt),
                                  'new_receipt': digest(receipt), 'graded': digest(results)})
    for group, counts in groups.items():
        print(group, dict(counts), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'run', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='lookup-authority-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference) / 'continued')
    elif args.stage == 'score':
        score(folder)
    else:
        evaluator = study.worker.trainer.approvals.prior
        with patch.object(evaluator, 'save', study.evaluator.parent.recovery.save_with_retry):
            study.lora.run(folder, 'baseline', inputs)
