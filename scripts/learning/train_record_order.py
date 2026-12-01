"""Train and verify two-option order under otherwise unchanged facts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_order_cases as cases, train_record_rehearsal as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora


def build(reference):
    source, previous = prior.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, source)
    restored, cached = lora.result(reference, 'reload-1', source)
    if (restored['checkpoint'] != digest(checkpoint) or restored['weights'] != checkpoint['weights']
            or len(cached) != len(previous['evaluation'])):
        raise ValueError('先前權重或評測證據不符。')
    train = [{**row, 'id': 'order-train/' + row['id']} for row in cases.cases()]
    train += [row for row in previous['train'] if row['id'].startswith('question-train/')]
    train += [row for row in previous['train'] if row['id'].startswith('rehearsal-train/')
              and int(row['id'].split('/')[1].split('-')[0]) % 2 == 0]
    held = [{**row, 'id': 'order-holdout/' + row['id']} for row in cases.cases(held=True)]
    suite = {'train': train, 'anchors': previous['anchors'], 'evaluation': previous['evaluation'] + held}
    worker.trainer.approvals.check_split(suite)
    plan = {key: source[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer')}
    plan.update(reference=reference.name, previous_plan=digest(source), starting_receipt=digest(restored),
                cached=digest(cached), suite=digest(suite), starting_adapter={
                    'path': str(reference / 'candidate'), 'weights': checkpoint['weights'], 'files': checkpoint['files']},
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(cases.__file__))})
    return plan, suite, cached


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']))
    if (rebuilt != plan or suite != read(folder / 'suite.json') or cached != read(folder / 'old-answers.json')):
        raise ValueError('凍結的題目、來源或權重已改變。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith('order-holdout/')]}


def prepare(folder, reference):
    plan, suite, cached = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('old-answers', cached)):
        save(folder / f'{name}.json', data)


def outcome(case, answer):
    if case['id'].startswith('order-holdout/') and case['state'] == 'ambiguous':
        return prior.prior.outcome({**case, 'id': 'question-holdout/' + case['id']}, answer)
    return prior.outcome(case, answer)


def question_checks(case, answer, ended):
    return {
        'asked': ended and answer.endswith(('?', '？')) and answer.count('?') + answer.count('？') == 1,
        'target_present': ended and case['selected'] in answer and case['field'] in answer,
        'in_reverse_order': ended and outcome({**case, 'options': case['options'][::-1]}, answer),
    }


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    baseline, fresh = lora.result(folder, 'baseline', plan)
    checkpoint = worker.verified_checkpoint(folder, plan)
    restored, final = lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != checkpoint['weights']
            or restored['checkpoint'] != digest(checkpoint)):
        raise ValueError('評測所用參數與核對過的存檔不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    held = suite['evaluation']
    fingerprints = [digest(tokens(tok, row)) for row in held]
    cached = read(folder / 'old-answers.json')
    before, reports, losses = set(), {}, []
    for arm, answers in (('starting', cached + fresh), ('reloaded', final)):
        groups, pairs, detail = defaultdict(Counter), defaultdict(list), []
        for index, (case, raw, fingerprint) in enumerate(zip(held, answers, fingerprints, strict=True)):
            key, ids = case['id'], raw['generated']
            if not ids or raw['id'] != key or raw['input_sha256'] != fingerprint:
                raise ValueError('原答無法對應到凍結題目及 token。')
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            ended = ids[-1] == tok.eos_token_id
            correct = ended and outcome(case, answer)
            if arm == 'starting' and correct:
                before.add(key)
            lost = key in before and not correct
            if arm == 'reloaded' and lost:
                losses.append(key)
            flags = {}
            labels = [case['group']]
            if index < len(cached):
                labels.append('previous-suite')
            else:
                state = case['group'].removeprefix('new/order-')
                labels.extend(('new/order', f"new/{case['surface']}/{state}"))
                pairs[(case['group'], key.rsplit('-', 1)[0])].append(correct)
                if case['state'] == 'ambiguous':
                    flags = question_checks(case, answer, ended)
            for label in labels:
                groups[label].update(total=1, correct=correct, lost=lost, **flags)
            detail.append({'id': key, 'answer': answer, 'correct': correct, **flags})
        for (label, _), pair in pairs.items():
            if len(pair) != 2:
                raise ValueError('順序相反的保留題配對不完整。')
            groups[label + '/both-orders'].update(total=1, correct=all(pair))
        reports[arm] = dict(groups)
        save(folder / f'{arm}-graded.json', detail)
    save(folder / 'scores.json', reports)
    save(folder / 'losses-by-case.json', losses)
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-rehearsal-20261124')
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
