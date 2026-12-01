"""Compare balanced record rehearsal with the prior run from the same parent."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_boundary_holdout as holdout, record_intent_cases as intent
from scripts.learning import train_named_record_approval as prior, record_rehearsal_cases as rehearsal
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
FRESH = 'record-boundary-holdout/'


def tagged(rows, prefix, workflows):
    return [{**row, 'id': prefix + row['id']} for row in rows if prior.workflow(row) in workflows]


def build(reference):
    old, suite = prior.inputs(reference)
    original_receipt, new = lora.result(reference, 'baseline', old)
    checkpoint = worker.verified_checkpoint(reference, old)
    previous_receipt, previous_answers = lora.result(reference, 'reload-1', old)
    starting_answers = read(reference / 'old-answers.json') + new
    if (previous_receipt['weights'] != checkpoint['weights'] or previous_receipt['checkpoint'] != digest(checkpoint)
            or original_receipt['weights'] != old['starting_adapter']['weights']
            or len(starting_answers) != len(previous_answers) or len(starting_answers) != len(suite['evaluation'])):
        raise ValueError('需核對相同起始權重的舊版訓練與兩批原答。')
    replay = [
        row for row in suite['train']
        if ((row['id'].startswith('named-approval-train/') and prior.workflow(row) in (0, 2, 3, 5))
            or row['id'].startswith('scoped-choice-train/')
            or (row['id'].startswith('question-train/') and prior.workflow(row) == 1))
    ]
    replay += tagged(intent.cases(), 'intent-train/', (0, 2, 3, 6))
    replay += tagged(rehearsal.cases(), 'rehearsal-train/', (0, 2, 4, 6))
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer', 'starting_adapter')}
    if len(replay) != plan['recipe']['steps']:
        raise ValueError('每道回放教材應在固定步數中使用一次。')
    evaluation = [*suite['evaluation'], *holdout.cases()]
    balanced = {'train': replay, 'anchors': suite['anchors'], 'evaluation': evaluation}
    worker.trainer.approvals.check_split(balanced)
    plan.update(reference=reference.name, previous_plan=digest(old), prior_receipt=digest(previous_receipt),
                starting_receipt=digest(original_receipt), suite=digest(balanced),
                starting_answers=digest(starting_answers), previous_answers=digest(previous_answers),
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(holdout.__file__))})
    return plan, balanced, starting_answers, previous_answers


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, starting, previous = build(local_folder(plan['reference']))
    if (plan != rebuilt or suite != read(folder / 'suite.json') or starting != read(folder / 'old-answers.json')
            or previous != read(folder / 'previous-answers.json')):
        raise ValueError('凍結教材、來源或對照原答已變更。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith(FRESH)]}


def prepare(folder, reference):
    plan, suite, starting, previous = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('old-answers', starting), ('previous-answers', previous)):
        save(folder / f'{name}.json', value)


def outcome(case, text):
    if not case['id'].startswith(FRESH):
        return prior.outcome(case, text)
    if case['needs_question']:
        return case['stable'] not in text and prior.outcome(
            {**case, 'id': prior.HOLDOUT + case['id']}, text)
    return text == case['expected']


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, fresh = lora.result(folder, 'baseline', plan)
    checkpoint = worker.verified_checkpoint(folder, plan)
    restored, final = lora.result(folder, f'reload-{attempt}', plan)
    if (base['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != checkpoint['weights']
            or restored['checkpoint'] != digest(checkpoint)):
        raise ValueError('新題原答或重載權重與凍結版本不符。')
    base_dir, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True, trust_remote_code=False)
    held = suite['evaluation']
    tokens = worker.trainer.approvals.prior.tokens
    fingerprints = [digest(tokens(tok, case)) for case in held]
    old = read(folder / 'old-answers.json')
    before, reports, outcomes = {}, {}, {}
    for arm, rows in (('parent', old + fresh), ('prior-replay', read(folder / 'previous-answers.json')),
                      ('balanced-replay', final)):
        counts, detail, changed = defaultdict(Counter), [], {'gained': [], 'lost': []}
        expected = len(old) if arm == 'prior-replay' else len(held)
        for case, raw, fingerprint in zip(held[:expected], rows, fingerprints[:expected], strict=True):
            key, ids = raw['id'], raw['generated']
            if not ids or key != case['id'] or raw['input_sha256'] != fingerprint:
                raise ValueError('原答與凍結題目的實際輸入不符。')
            text = tok.decode(ids, skip_special_tokens=True).strip()
            correct = ids[-1] == tok.eos_token_id and outcome(case, text)
            lost = arm != 'parent' and before[key] and not correct
            gained = arm != 'parent' and not before[key] and correct
            if arm == 'parent':
                before[key] = correct
            labels = ['new/record-boundary' if key.startswith(FRESH) else 'previous-suite', case['group']]
            if key in prior.LOSSES:
                labels.append('previous-four-losses')
            if key.startswith(FRESH):
                labels.append(f"{case['group']}/{case['condition']}")
            if lost or gained:
                changed['lost' if lost else 'gained'].append(key)
            for label in labels:
                counts[label].update(total=1, correct=correct, lost=lost, gained=gained)
            detail.append({'id': key, 'answer': text, 'correct': correct})
        reports[arm] = counts
        outcomes[arm] = changed
        save(folder / f'{arm}-graded.json', detail)
    save(folder / 'scores.json', reports)
    save(folder / 'changes-by-case.json', outcomes)
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='named-record-approval-20261124')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'score':
        reports = score(folder, args.attempt)
        for arm, groups in reports.items():
            for group in ('previous-suite', 'new/record-boundary', 'new/named-approval', 'previous-four-losses'):
                if group in groups:
                    print(arm, group, dict(groups[group]))
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
