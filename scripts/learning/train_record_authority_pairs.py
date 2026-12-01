"""Rehearse whether two observed values can be used or selected."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_authority_pairs as cases, train_record_intent as prior
from scripts.learning import train_record_questions as questions
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora


def build(reference):
    old, previous = prior.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, old)
    restored, baseline = lora.result(reference, 'reload-1', old)
    if (restored['checkpoint'] != digest(checkpoint) or restored['weights'] != checkpoint['weights']
            or len(baseline) != len(previous['evaluation'])):
        raise ValueError('前版重載證據未通過。')
    replay = [row for row in previous['train'] if row['id'].startswith('intent-train/')
              and int(row['id'].split('/', 1)[1].split('-', 1)[0]) % 2 == 0]
    replay += [row for row in previous['train'] if row['id'].startswith('binding-train/')]
    train = [{**row, 'id': 'authority-pair-train/' + row['id']} for row in cases.cases()]
    held = [{**row, 'id': 'authority-pair-holdout/' + row['id']} for row in cases.cases(held=True)]
    suite = {'train': train + replay, 'anchors': previous['anchors'], 'evaluation': previous['evaluation'] + held}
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
        raise ValueError('來源版本、凍結題目或舊版原答已變更。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [case for case in suite['evaluation'] if case['id'].startswith('authority-pair-holdout/')]}


def prepare(folder, reference):
    plan, suite, baseline = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('old-answers', baseline)):
        save(folder / f'{name}.json', data)


def outcome(case, answer):
    if case['id'].startswith('authority-pair-holdout/') and case['state'] == 'ambiguous':
        return questions.outcome({**case, 'id': 'question-holdout/' + case['id']}, answer)
    return prior.outcome(case, answer)


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    baseline, fresh = lora.result(folder, 'baseline', plan)
    checkpoint = worker.verified_checkpoint(folder, plan)
    restored, final = lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != checkpoint['weights']
            or restored['checkpoint'] != digest(checkpoint)):
        raise ValueError('評測使用的權重不同。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    held = suite['evaluation']
    fingerprints = [digest(tokens(tok, case)) for case in held]
    cached = read(folder / 'old-answers.json')
    before, reports, losses = set(), {}, []
    for arm, answers in (('starting', cached + fresh), ('reloaded', final)):
        groups, contrasts, detail = defaultdict(Counter), defaultdict(dict), []
        for index, (case, raw, fingerprint) in enumerate(zip(held, answers, fingerprints, strict=True)):
            key, ids = raw['id'], raw['generated']
            if not ids or key != case['id'] or raw['input_sha256'] != fingerprint:
                raise ValueError('原答與實際輸入無法逐題核對。')
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            correct = ids[-1] == tok.eos_token_id and outcome(case, answer)
            if arm == 'starting' and correct:
                before.add(key)
            lost = key in before and not correct
            if arm == 'reloaded' and lost:
                losses.append(key)
            labels, flags = [case['group']], {}
            if index < len(cached):
                labels.append('previous-suite')
            else:
                task, condition = case['task'], case['condition']
                labels.extend(('new/authority', f'new/authority-{task}/{condition}'))
                if condition in ('pending', 'withdrawn') and task != 'classify':
                    flags['offers_unapproved'] = any(f'「{value}」' in answer for value in case['options'])
                if condition in ('pending', 'open'):
                    contrasts[task, case['selected']][condition] = (case['messages'][:5], correct)
            for label in labels:
                groups[label].update(total=1, correct=correct, lost=lost, **flags)
            detail.append({'id': key, 'answer': answer, 'correct': correct, **flags})
        for (task, _), pair in contrasts.items():
            if set(pair) != {'pending', 'open'} or pair['pending'][0] != pair['open'][0]:
                raise ValueError('待審與生效未選的對照未保持候選值一致。')
            groups[f'new/authority-{task}/both-states'].update(total=1, correct=all(result for _, result in pair.values()))
        if len(contrasts) != 12:
            raise ValueError('新狀態對照不完整。')
        reports[arm] = dict(groups)
        save(folder / f'{arm}-graded.json', detail)
    save(folder / 'scores.json', reports)
    save(folder / 'losses-by-case.json', losses)
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-intent-20261124')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'score':
        reports = score(folder, args.attempt)
        for group, value in reports['reloaded'].items():
            print(group, dict(reports['starting'][group]), dict(value))
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
