"""Rehearse authority transitions without dropping the model's newly learned questions."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_rehearsal_cases as cases, train_record_questions as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read = prior.read
worker = prior.worker
lora = prior.lora


def build(reference):
    earlier, previous = prior.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, earlier)
    restored, starting = lora.result(reference, 'reload-1', earlier)
    ancestor, fresh = lora.result(reference, 'baseline', earlier)
    original = read(reference / 'old-answers.json') + fresh
    if (restored['checkpoint'] != digest(checkpoint) or restored['weights'] != checkpoint['weights']
            or ancestor['weights'] != earlier['starting_adapter']['weights']
            or len(starting) != len(original) or len(starting) != len(previous['evaluation'])):
        raise ValueError('起始權重或上兩版的原答證據不一致。')
    train = [{**row, 'id': 'rehearsal-train/' + row['id']} for row in cases.cases()]
    train += [row for row in previous['train'] if row['id'].startswith('question-train/')]
    # Keep literal and JSON counterparts together, sampling every other workflow.
    replay = [row for row in previous['train'] if row['id'].startswith('retention-train/')]
    train += [row for row in replay if int(row['id'].split('/')[1].split('-')[0]) % 2 == 0]
    held = [{**row, 'id': 'rehearsal-holdout/' + row['id']} for row in cases.cases(held=True)]
    suite = {'train': train, 'anchors': previous['anchors'], 'evaluation': previous['evaluation'] + held}
    worker.trainer.approvals.check_split(suite)
    plan = {key: earlier[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer')}
    plan.update(reference=reference.name, previous_plan=digest(earlier), starting_receipt=digest(restored),
                older_receipt=digest(ancestor), cached=digest(starting), older=digest(original), suite=digest(suite),
                starting_adapter={'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                                  'files': checkpoint['files']},
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(cases.__file__))})
    return plan, suite, starting, original


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, starting, older = build(local_folder(plan['reference']))
    if (rebuilt != plan or suite != read(folder / 'suite.json') or starting != read(folder / 'old-answers.json')
            or older != read(folder / 'older-answers.json')):
        raise ValueError('凍結題目、舊版評分輸入或權重來源已改變。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith('rehearsal-holdout/')]}


def prepare(folder, reference):
    plan, suite, starting, older = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('old-answers', starting), ('older-answers', older)):
        save(folder / f'{name}.json', data)


def outcome(case, answer):
    if case['id'].startswith('rehearsal-holdout/') and case['state'] == 'ambiguous':
        return prior.outcome({**case, 'id': 'question-holdout/' + case['id']}, answer)
    return prior.outcome(case, answer)


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    baseline, fresh = lora.result(folder, 'baseline', plan)
    checkpoint = worker.verified_checkpoint(folder, plan)
    after, final = lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or after['weights'] != checkpoint['weights']
            or after['checkpoint'] != digest(checkpoint)):
        raise ValueError('模型重載或起始權重不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    formatter = worker.trainer.approvals.prior
    older_rows = read(folder / 'older-answers.json')
    held = suite['evaluation']
    fingerprints = [digest(formatter.tokens(tok, case)) for case in held]

    def grade(cases, answers, proofs):
        detail = []
        for case, raw, fingerprint in zip(cases, answers, proofs, strict=True):
            ids = raw['generated']
            if not ids or raw['id'] != case['id'] or raw['input_sha256'] != fingerprint:
                raise ValueError('原始回答無法對應到凍結的題目及 token。')
            text = tok.decode(ids, skip_special_tokens=True).strip()
            detail.append({'id': case['id'], 'answer': text,
                           'correct': ids[-1] == tok.eos_token_id and outcome(case, text)})
        return detail

    n = len(older_rows)
    older = grade(held[:n], older_rows, fingerprints[:n])
    before = grade(held, read(folder / 'old-answers.json') + fresh, fingerprints)
    reloaded = grade(held, final, fingerprints)
    report = defaultdict(Counter)
    rescued, new_losses, original_losses = [], [], []
    for index, (case, b, a) in enumerate(zip(held, before, reloaded, strict=True)):
        labels = [case['group']]
        if index < n:
            labels.append('previous-suite')
            if older[index]['correct'] and not b['correct'] and a['correct']:
                rescued.append(case['id'])
            if older[index]['correct'] and not a['correct']:
                original_losses.append(case['id'])
        else:
            labels.extend(['new/rehearsal', 'new/' + case['form']])
        if b['correct'] and not a['correct']:
            new_losses.append(case['id'])
        for label in labels:
            report[label].update(total=1, starting=b['correct'], reloaded=a['correct'])
    decision = {'rescued': rescued, 'new_losses': new_losses, 'older_correct_now_wrong': original_losses}
    for name, value in (('starting-graded', before), ('reloaded-graded', reloaded), ('scores', report), ('retention', decision)):
        save(folder / f'{name}.json', value)
    return report, decision


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-questions-20261124')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'score':
        report, decision = score(folder, args.attempt)
        for name, result in report.items():
            print(name, dict(result))
        print({key: len(value) for key, value in decision.items()})
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
