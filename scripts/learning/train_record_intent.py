"""Train and measure changing request intent against identical source records."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_intent_cases as cases, train_record_binding as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora


def build(reference):
    old, previous = prior.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, old)
    restored, baseline = lora.result(reference, 'reload-1', old)
    if (restored['checkpoint'] != digest(checkpoint) or restored['weights'] != checkpoint['weights']
            or len(baseline) != len(previous['evaluation'])):
        raise ValueError('起點必須有已驗證的權重與保留題原答。')
    replay_binding = [row for row in previous['train'] if row['id'].startswith('binding-train/')
                      and int(row['id'].split('/', 1)[1].split('-', 1)[0]) % 2 == 0]
    train = [{**row, 'id': 'intent-train/' + row['id']} for row in cases.cases()]
    train += replay_binding + [row for row in previous['train'] if row['id'].startswith('question-train/')]
    held = [{**row, 'id': 'intent-holdout/' + row['id']} for row in cases.cases(held=True)]
    suite = {'train': train, 'anchors': previous['anchors'], 'evaluation': previous['evaluation'] + held}
    worker.trainer.approvals.check_split(suite)
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer')}
    plan.update(reference=reference.name, previous_plan=digest(old), starting_receipt=digest(restored),
                cached=digest(baseline), suite=digest(suite), starting_adapter={
                    'path': str(reference / 'candidate'), 'weights': checkpoint['weights'], 'files': checkpoint['files']},
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(cases.__file__))})
    return plan, suite, baseline


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, baseline = build(local_folder(plan['reference']))
    if (rebuilt != plan or suite != read(folder / 'suite.json') or baseline != read(folder / 'old-answers.json')):
        raise ValueError('訓練來源、保留題或舊原答已變更。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith('intent-holdout/')]}


def prepare(folder, reference):
    plan, suite, baseline = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('old-answers', baseline)):
        save(folder / f'{name}.json', data)


def outcome(case, answer):
    return prior.outcome(case, answer)


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    baseline, fresh = lora.result(folder, 'baseline', plan)
    checkpoint = worker.verified_checkpoint(folder, plan)
    restored, final = lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != checkpoint['weights']
            or restored['checkpoint'] != digest(checkpoint)):
        raise ValueError('測試所用參數與本機核對摘要不同。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    held = suite['evaluation']
    fingerprints = [digest(tokens(tok, case)) for case in held]
    cached = read(folder / 'old-answers.json')
    before, reports, losses = set(), {}, []
    for arm, answers in (('starting', cached + fresh), ('reloaded', final)):
        groups, matched, detail = defaultdict(Counter), defaultdict(dict), []
        for index, (case, raw, fingerprint) in enumerate(zip(held, answers, fingerprints, strict=True)):
            key, ids = raw['id'], raw['generated']
            if not ids or key != case['id'] or raw['input_sha256'] != fingerprint:
                raise ValueError('某筆原答無法核對實際輸入 token。')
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
                task = case['task']
                labels.extend(('new/intent', f"new/intent-{task}/{case['condition']}"))
                matched[case['selected'], case['condition']][task] = (case['messages'][:-1], correct)
            for label in labels:
                groups[label].update(total=1, correct=correct, lost=lost)
            detail.append({'id': key, 'answer': answer, 'correct': correct})
        for tasks in matched.values():
            if (set(tasks) != set(cases.TASKS)
                    or any(context != tasks['both'][0] for context, _ in tasks.values())):
                raise ValueError('各查閱意圖並非取自同一來源。')
            groups['new/intent/all-four'].update(total=1, correct=all(result for _, result in tasks.values()))
        if len(matched) != 12:
            raise ValueError('同來源的查閱及交付保留題組不完整。')
        reports[arm] = dict(groups)
        save(folder / f'{arm}-graded.json', detail)
    save(folder / 'scores.json', reports)
    save(folder / 'losses-by-case.json', losses)
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-binding-20261124')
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
