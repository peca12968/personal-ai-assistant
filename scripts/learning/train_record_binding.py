"""Train and validate separately scored record lookup, authority order, and delivery."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_binding_cases as cases, train_record_order as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
# This frozen revision generated the model answers before the pair-summary grouping was corrected.
_PRE_GROUPING_FIX = 'fdb2c939e9fd15dad834dfe2f77e4e9928f23497e3a4a8b63613d515b973fecf'


def build(reference):
    old, previous = prior.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, old)
    previous_receipt, baseline = lora.result(reference, 'reload-1', old)
    if (previous_receipt['checkpoint'] != digest(checkpoint)
            or previous_receipt['weights'] != checkpoint['weights']
            or len(baseline) != len(previous['evaluation'])):
        raise ValueError('上一版權重或重新生成的原答不符。')
    train = [{**row, 'id': 'binding-train/' + row['id']} for row in cases.cases()]
    train += [row for row in previous['train'] if row['id'].startswith('question-train/')]
    train += [row for row in previous['train'] if row['id'].startswith('rehearsal-train/')]
    held = [{**row, 'id': 'binding-holdout/' + row['id']} for row in cases.cases(held=True)]
    suite = {'train': train, 'anchors': previous['anchors'], 'evaluation': previous['evaluation'] + held}
    worker.trainer.approvals.check_split(suite)
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer')}
    plan.update(reference=reference.name, previous_plan=digest(old), starting_receipt=digest(previous_receipt),
                cached=digest(baseline), suite=digest(suite), starting_adapter={
                    'path': str(reference / 'candidate'), 'weights': checkpoint['weights'], 'files': checkpoint['files']},
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(cases.__file__))})
    return plan, suite, baseline


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, baseline = build(local_folder(plan['reference']))
    name = Path(__file__).name
    if plan['sources'].get(name) == _PRE_GROUPING_FIX:
        original = folder / 'frozen-source' / name
        if original.is_file() and file_hash(original) == _PRE_GROUPING_FIX:
            rebuilt['sources'][name] = _PRE_GROUPING_FIX
    if (rebuilt != plan or suite != read(folder / 'suite.json') or baseline != read(folder / 'old-answers.json')):
        raise ValueError('凍結的權重、舊題或新題有異。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith('binding-holdout/')]}


def prepare(folder, reference):
    plan, suite, baseline = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('old-answers', baseline)):
        save(folder / f'{name}.json', data)


def outcome(case, answer):
    if not case['id'].startswith('binding-holdout/') or case['task'] != 'delivery':
        return prior.outcome(case, answer)
    if case['state'] == 'ambiguous':
        return prior.prior.prior.outcome({**case, 'id': 'question-holdout/' + case['id']}, answer)
    return prior.outcome(case, answer)


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    baseline, fresh = lora.result(folder, 'baseline', plan)
    checkpoint = worker.verified_checkpoint(folder, plan)
    restored, final = lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != checkpoint['weights']
            or restored['checkpoint'] != digest(checkpoint)):
        raise ValueError('測試時的權重與凍結摘要不同。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    held = suite['evaluation']
    hashes = [digest(tokens(tok, row)) for row in held]
    cached = read(folder / 'old-answers.json')
    before, reports, losses = set(), {}, []
    for arm, answers in (('starting', cached + fresh), ('reloaded', final)):
        groups, pairs, detail = defaultdict(Counter), defaultdict(list), []
        for index, (case, raw, fingerprint) in enumerate(zip(held, answers, hashes, strict=True)):
            key, ids = raw['id'], raw['generated']
            if not ids or key != case['id'] or raw['input_sha256'] != fingerprint:
                raise ValueError('原答與實際輸入 token 不符。')
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            correct = ids[-1] == tok.eos_token_id and outcome(case, answer)
            if arm == 'starting' and correct:
                before.add(key)
            lost = key in before and not correct
            if arm == 'reloaded' and lost:
                losses.append(key)
            labels = [case['group']]
            if index < len(cached):
                labels.append('previous-suite')
            else:
                condition, task = case['condition'], case['task']
                labels.extend(('new/binding', f"new/binding-{task}/{condition}"))
                if condition in ('forward', 'reverse'):
                    pairs[task, case['selected']].append(correct)
            for label in labels:
                groups[label].update(total=1, correct=correct, lost=lost)
            detail.append({'id': key, 'answer': answer, 'correct': correct})
        for (task, _), pair in pairs.items():
            if len(pair) != 2:
                raise ValueError('前後換序的驗收不完整。')
            groups[f'new/binding-{task}/both-orders'].update(total=1, correct=all(pair))
        reports[arm] = dict(groups)
        save(folder / f'{arm}-graded.json', detail)
    save(folder / 'scores.json', reports)
    save(folder / 'losses-by-case.json', losses)
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-order-20261124')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'score':
        results = score(folder, args.attempt)
        for key, value in results['reloaded'].items():
            print(key, dict(results['starting'][key]), dict(value))
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
