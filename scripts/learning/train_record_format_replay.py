"""Train and verify formats that keep original record labels and values separate."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_format_cases as formats, train_balanced_record_replay as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
FRESH = 'record-format-holdout/'


def build(reference):
    old, suite = prior.inputs(reference)
    base_receipt, prior_fresh = lora.result(reference, 'baseline', old)
    checkpoint = worker.verified_checkpoint(reference, old)
    previous_receipt, previous_answers = lora.result(reference, 'reload-1', old)
    starting_answers = read(reference / 'old-answers.json') + prior_fresh
    if (previous_receipt['weights'] != checkpoint['weights'] or previous_receipt['checkpoint'] != digest(checkpoint)
            or base_receipt['weights'] != old['starting_adapter']['weights']
            or len(starting_answers) != len(previous_answers) or len(starting_answers) != len(suite['evaluation'])):
        raise ValueError('同父權重的參數、原答或保留題不符。')
    training = [{**row, 'id': 'record-format-train/' + row['id']} for row in formats.cases()]
    training += [row for row in suite['train'] if row['id'].startswith(('named-approval-train/', 'scoped-choice-train/'))]
    training += [row for row in suite['train']
                 if row['id'].startswith(('intent-train/', 'rehearsal-train/')) and prior.prior.workflow(row) in (0, 2)]
    training += [row for row in suite['train'] if row['id'].startswith('question-train/')
                 and row['id'].split('-')[-2] in ('unresolved', 'pending')]
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer', 'starting_adapter')}
    if len(training) != plan['recipe']['steps']:
        raise ValueError('每道教材須在凍結步數內使用一次。')
    held = [{**row, 'id': FRESH + row['id']} for row in formats.cases(held=True)]
    for index in range(0, len(held), 8):
        paired = held[index:index + 8]
        if len(paired) != 8 or any(row['messages'][:-1] != paired[0]['messages'][:-1] for row in paired):
            raise ValueError('格式對照的來源敘述須完全一致。')
    expanded = {'train': training, 'anchors': suite['anchors'], 'evaluation': suite['evaluation'] + held}
    worker.trainer.approvals.check_split(expanded)
    plan.update(reference=reference.name, previous_plan=digest(old), prior_receipt=digest(previous_receipt),
                starting_receipt=digest(base_receipt), suite=digest(expanded),
                starting_answers=digest(starting_answers), previous_answers=digest(previous_answers),
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(formats.__file__))})
    return plan, expanded, starting_answers, previous_answers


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


def format_metrics(case, text):
    form = case['form']
    if form not in (*formats.HISTORIC, *formats.ORDERED):
        return {}
    try:
        output = json.loads(text)
    except ValueError:
        output = None
    names = case['names']
    values = case['selected_values']
    if form == 'history-labeled':
        return {'correct_names': isinstance(output, dict) and output.get('舊版') == names[0],
                'correct_values': isinstance(output, dict) and output.get('原值') == values[0]}
    if form.startswith('array'):
        return {'correct_values': output == values}
    return {'correct_names': isinstance(output, dict) and list(output) == names,
            'correct_values': isinstance(output, dict) and list(output.values()) == values}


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
    for arm, rows in (('parent', old + fresh), ('balanced-replay', read(folder / 'previous-answers.json')),
                      ('format-replay', final)):
        counts, detail, changed = defaultdict(Counter), [], {'gained': [], 'lost': []}
        expected = len(old) if arm == 'balanced-replay' else len(held)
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
                labels.append(f"new/record-format/{case['form']}")
                metrics = format_metrics(case, text)
            else:
                labels.append('previous-suite')
            if key in prior.prior.LOSSES:
                labels.append('previous-four-losses')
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
    cli.add_argument('--reference', default='balanced-record-replay-20261124')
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
            for group in ('previous-suite', 'new/record-format', 'new/record-boundary', 'new/named-approval', 'previous-four-losses'):
                if group in groups:
                    print(arm, group, dict(groups[group]))
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
