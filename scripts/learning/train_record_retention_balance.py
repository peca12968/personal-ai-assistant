"""Isolate the effects of a smaller update and targeted record replay."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import conflict_retention_cases as replay, train_record_continuation as previous
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_record_resume import holdout
from scripts.learning.protocol import digest, file_hash


read, worker, lora = previous.read, previous.worker, previous.lora
ARMS = ('lower-rate', 'lower-rate-targeted')
RATE = 0.00002


def targeted(rows):
    replaced = set()
    for row in rows:
        family, name = row['id'].split('/')
        workflow = int(name.split('-', 1)[0])
        if ((family == 'two-field-authority-train' and workflow in (1, 4))
                or (family in ('named-approval-train', 'intent-train') and workflow == 2)):
            replaced.add(row['id'])
    restored = [{**row, 'id': f"retention-train/{row['id']}"} for row in replay.cases()
                if row['state'] in ('other', 'draft', 'withdrawn')]
    if len(replaced) != len(restored) or len(restored) != 48:
        raise ValueError('指定重播組應以完整工作為單位替換 48 道教材。')
    substitutes = iter(restored)
    return [next(substitutes) if row['id'] in replaced else row for row in rows]


def build(reference, arm):
    old, suite = previous.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, old)
    fitted, earlier = lora.result(reference, 'reload-1', old)
    control, fresh = lora.result(reference, 'baseline', old)
    probes = holdout()
    probe_folder = reference / 'resume-probe' / 'parent'
    probe_plan = read(probe_folder / 'plan.json')
    probe, probe_answers = lora.result(probe_folder, 'baseline', probe_plan)
    if (fitted['checkpoint'] != digest(checkpoint) or fitted['weights'] != checkpoint['weights']
            or control['weights'] != old['starting_adapter']['weights'] or probe['weights'] != control['weights']
            or probe_plan['study'] != digest(old) or probe_plan['suite'] != digest(probes)
            or read(probe_folder / 'suite.json') != probes):
        raise ValueError('既有起始、較大更新或接續診斷的證據不符。')
    starting = read(reference / 'old-answers.json') + fresh + probe_answers
    held = suite['evaluation'] + probes['evaluation']
    if len(held) != len(starting) or len(earlier) != len(suite['evaluation']):
        raise ValueError('共同驗收題與原答筆數不符。')
    train = suite['train'] if arm == ARMS[0] else targeted(suite['train'])
    expanded = {**suite, 'train': train, 'evaluation': held}
    worker.trainer.approvals.check_split(expanded)
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'trainer', 'starting_adapter')}
    plan.update(reference=reference.name, arm=arm, recipe={**old['recipe'], 'rate': RATE}, suite=digest(expanded),
                previous_plan=digest(old), larger_update=digest(fitted), baseline_sources=[digest(control), digest(probe)],
                baseline_answers=digest(starting), sources={
                    path.name: file_hash(path) for path in (Path(__file__), Path(replay.__file__),
                                                           Path(worker.__file__), Path(worker.trainer.__file__))
                })
    return plan, expanded, starting, earlier


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, starting, _ = build(local_folder(plan['reference']), plan['arm'])
    if plan != rebuilt or suite != read(folder / 'suite.json') or starting != read(folder / 'baseline-answers.json'):
        raise ValueError('凍結規約、重播教材或比較原答已變更。')
    return plan, suite


def prepare(folder, reference, arm):
    plan, suite, starting, _ = build(reference, arm)
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('baseline-answers', starting)):
        save(folder / f'{name}.json', value)
    save(folder / 'baseline.json', {'status': 'complete', 'plan_sha256': digest(plan),
                                    'weights': plan['starting_adapter']['weights'], 'answers_sha256': digest(starting),
                                    'copied_receipts': plan['baseline_sources']})


def fit(folder):
    original_fit = worker.trainer.fit

    def configured_fit(model, tokenizer, suite, output, admitted, plan):
        # Scope the override to optimization. Reconstructing the earlier frozen studies
        # must still see their original recipe, and each CLI invocation owns its process.
        with patch.object(worker.trainer, 'RECIPE', plan['recipe']):
            original_fit(model, tokenizer, suite, output, admitted, plan)

    with patch.object(worker.trainer, 'fit', configured_fit):
        worker.run(folder, 'fit', inputs)


def labels(case):
    key = case['id']
    if key.startswith('resume-holdout/'):
        return 'resume-probe', f"resume-probe/{case['condition']}/{case['stage']}"
    groups = [case['group']]
    if not key.startswith(previous.FRESH):
        groups.append('previous-suite')
    if key in previous.PREVIOUS_DELIVERY:
        groups.append('previous-json-delivery')
    if key in previous.PREVIOUS_ORDER:
        groups.append('previous-index-order')
    return groups


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    _, _, starting, earlier = build(local_folder(plan['reference']), plan['arm'])
    checkpoint = worker.verified_checkpoint(folder, plan)
    restored, current = lora.result(folder, f'reload-{attempt}', plan)
    if restored['weights'] != checkpoint['weights'] or restored['checkpoint'] != digest(checkpoint):
        raise ValueError('獨立重載資料與權重不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    held = suite['evaluation']
    fingerprints = [digest(tokens(tok, row)) for row in held]
    reports, control, differences = {}, {}, {}
    for arm, rows in (('parent', starting), ('larger-update', earlier), (plan['arm'], current)):
        used = len(earlier) if arm == 'larger-update' else len(held)
        counts, changes = defaultdict(Counter), {'gained': [], 'lost': []}
        for case, raw, signature in zip(held[:used], rows, fingerprints[:used], strict=True):
            key, ids = raw['id'], raw['generated']
            if key != case['id'] or raw['input_sha256'] != signature or not ids:
                raise ValueError('原答與指定題目不符。')
            text = tok.decode(ids, skip_special_tokens=True).strip()
            match = text == case['expected'] if key.startswith('resume-holdout/') else previous.outcome(case, text)
            correct = ids[-1] == tok.eos_token_id and match
            if arm == 'parent':
                control[key] = correct
            lost, gained = control[key] and not correct, not control[key] and correct
            if lost or gained:
                changes['lost' if lost else 'gained'].append(key)
            for label in labels(case):
                counts[label].update(total=1, correct=correct, lost=lost, gained=gained)
        reports[arm], differences[arm] = counts, changes
    save(folder / 'scores.json', reports)
    save(folder / 'changes-by-case.json', differences)
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-continuation-20261124')
    cli.add_argument('--arm', choices=ARMS, default=ARMS[0])
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference), args.arm)
    elif args.stage == 'fit':
        fit(folder)
    elif args.stage == 'reload':
        worker.run(folder, 'reload', inputs, attempt=args.attempt)
    else:
        for arm, groups in score(folder, args.attempt).items():
            for group in ('previous-suite', 'new/record-continuation', 'resume-probe', 'previous-json-delivery',
                          'previous-index-order', 'earlier/fresh-retention/personal'):
                if group in groups:
                    print(arm, group, dict(groups[group]))
