"""Preserve reply format across the same records, selection and correction."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import train_two_field_authority as prior, record_continuation_cases as cases
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
FRESH = 'record-continuation-holdout/'
PREVIOUS_ORDER = {f'binding-holdout/{i}-reverse-lookup' for i in range(4)}
PREVIOUS_DELIVERY = {
    'two-field-authority-holdout/0-1-1-1-delivery',
    'two-field-authority-holdout/2-1-1-1-delivery',
}


def build(reference):
    old, suite = prior.inputs(reference)
    base_receipt, fresh = lora.result(reference, 'baseline', old)
    checkpoint = worker.verified_checkpoint(reference, old)
    parent_receipt, starting_answers = lora.result(reference, 'reload-1', old)
    original_answers = read(reference / 'old-answers.json') + fresh
    if (parent_receipt['weights'] != checkpoint['weights'] or parent_receipt['checkpoint'] != digest(checkpoint)
            or base_receipt['weights'] != old['starting_adapter']['weights']
            or len(starting_answers) != len(original_answers) or len(starting_answers) != len(suite['evaluation'])):
        raise ValueError('需核對兩代權重及其共同題原答。')
    train = [{**row, 'id': 'record-continuation-train/' + row['id']} for row in cases.cases()]
    train += [row for row in suite['train'] if row['id'].startswith('two-field-authority-train/')
              and prior.workflow(row) in (0, 1, 3, 4)]
    train += [row for row in suite['train'] if row['id'].startswith((
        'record-format-train/', 'named-approval-train/', 'scoped-choice-train/', 'intent-train/'))]
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer')}
    if len(train) != plan['recipe']['steps']:
        raise ValueError('凍結更新數量須與教材數一致。')
    held = [{**row, 'id': FRESH + row['id']} for row in cases.cases(held=True)]
    for index in range(0, len(held), 4):
        batch = held[index:index + 4]
        if len(batch) != 4 or any(row['messages'][:9] != batch[0]['messages'][:9] for row in batch):
            raise ValueError('每組四種要求須沿用相同原件、效力及另一欄。')
    expanded = {'train': train, 'anchors': suite['anchors'], 'evaluation': suite['evaluation'] + held}
    worker.trainer.approvals.check_split(expanded)
    plan.update(reference=reference.name, previous_plan=digest(old), parent_receipt=digest(parent_receipt),
                original_receipt=digest(base_receipt), suite=digest(expanded),
                starting_adapter={'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                                  'files': checkpoint['files']},
                starting_answers=digest(starting_answers), previous_answers=digest(original_answers),
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(cases.__file__))})
    return plan, expanded, starting_answers, original_answers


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
        return prior.outcome({**case, 'id': prior.FRESH + case['id']}, text)
    return text == case['expected']


def delivery_metrics(case, text):
    if case['needs_question']:
        return {'offers_drafts': all(f'「{value}」' in text for value in case['values'][::2])}
    form = case['form']
    if form == 'current-literal':
        return {}
    expected = json.loads(case['expected'])
    try:
        decoded = json.loads(text)
    except ValueError:
        decoded = None
    if form == 'current-json':
        selected = expected[case['field']]
        return {'literal_only': text == selected,
                'correct_selected': text == selected or isinstance(decoded, dict) and decoded.get(case['field']) == selected,
                'correct_updated': isinstance(decoded, dict) and decoded.get(case['stable']) == expected[case['stable']]}
    if form == 'lookup-index':
        return {'correct_order': isinstance(decoded, dict) and list(decoded) == list(expected),
                'correct_bindings': decoded == expected}
    return {'correct_order': decoded == expected}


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
    for arm, rows in (('parent', old + fresh), ('earlier-format', read(folder / 'previous-answers.json')),
                      ('continuation-replay', final)):
        counts, detail, changed = defaultdict(Counter), [], {'gained': [], 'lost': []}
        expected = len(old) if arm == 'earlier-format' else len(held)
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
            labels = [case['group']]
            metrics = {}
            if key.startswith(FRESH):
                labels.extend((f"new/record-continuation/{case['form']}",
                               f"new/record-continuation/{case['status']}/{case['form']}"))
                metrics = delivery_metrics(case, text)
            else:
                labels.append('previous-suite')
            if key in PREVIOUS_ORDER:
                labels.append('previous-index-order')
            if key in PREVIOUS_DELIVERY:
                labels.append('previous-json-delivery')
            if lost or gained:
                changed['lost' if lost else 'gained'].append(key)
            for label in labels:
                counts[label].update(total=1, correct=correct, lost=lost, gained=gained, **metrics)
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
    cli.add_argument('--reference', default='two-field-authority-20261124')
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
            for group in ('previous-suite', 'new/record-continuation', 'previous-index-order', 'previous-json-delivery'):
                if group in groups:
                    print(arm, group, dict(groups[group]))
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
