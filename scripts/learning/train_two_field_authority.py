"""Learn to preserve a pending question when the other field is updated."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import train_record_format_replay as prior, two_field_authority_cases as cases
from scripts.learning import train_record_questions as question_study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
FRESH = 'two-field-authority-holdout/'
PREVIOUS_MISSES = {
    'scoped-choice-holdout/2-0-pending-json-initial',
    'scoped-choice-holdout/2-1-pending-json-initial',
}


def workflow(row):
    return int(row['id'].rsplit('/', 1)[-1].split('-', 1)[0])


def build(reference):
    old, suite = prior.inputs(reference)
    first_receipt, fresh = lora.result(reference, 'baseline', old)
    checkpoint = worker.verified_checkpoint(reference, old)
    parent_receipt, starting_answers = lora.result(reference, 'reload-1', old)
    original_answers = read(reference / 'old-answers.json') + fresh
    if (parent_receipt['weights'] != checkpoint['weights'] or parent_receipt['checkpoint'] != digest(checkpoint)
            or first_receipt['weights'] != old['starting_adapter']['weights']
            or len(starting_answers) != len(original_answers) or len(starting_answers) != len(suite['evaluation'])):
        raise ValueError('需核對本輪起點、父權重及其已有原答。')
    training = [{**row, 'id': 'two-field-authority-train/' + row['id']} for row in cases.cases()]
    replay = {'record-format-train/': (0, 2, 4), 'named-approval-train/': (0, 2), 'scoped-choice-train/': (0,)}
    training += [row for row in suite['train']
                 if any(row['id'].startswith(prefix) and workflow(row) in selected
                        for prefix, selected in replay.items())]
    training += [row for row in suite['train']
                 if row['id'].startswith(('intent-train/', 'rehearsal-train/', 'question-train/'))]
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'recipe', 'trainer')}
    if len(training) != plan['recipe']['steps']:
        raise ValueError('教材須完整對應固定更新步數。')
    held = [{**row, 'id': FRESH + row['id']} for row in cases.cases(held=True)]
    for index in range(0, len(held), 24):
        paired = held[index:index + 24]
        if len(paired) != 24 or any(row['messages'][:7] != paired[0]['messages'][:7] for row in paired):
            raise ValueError('同一工作須固定兩份原件再互換效力。')
    expanded = {'train': training, 'anchors': suite['anchors'], 'evaluation': suite['evaluation'] + held}
    worker.trainer.approvals.check_split(expanded)
    plan.update(reference=reference.name, previous_plan=digest(old), parent_receipt=digest(parent_receipt),
                original_receipt=digest(first_receipt), suite=digest(expanded),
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
    if not case['needs_question']:
        return text == case['expected']
    if case['stable'] in text:
        return False
    if case['condition'] == 'open':
        return question_study.outcome({**case, 'id': 'question-holdout/' + case['id']}, text)
    return prior.outcome({**case, 'id': prior.FRESH + case['id']}, text)


def question_metrics(case, text):
    if not case['needs_question']:
        return {}
    return {
        'wrong_field': case['stable'] in text and case['field'] not in text,
        'both_fields': case['stable'] in text and case['field'] in text,
        'swapped_order': case['condition'] == 'open' and outcome({**case, 'options': case['options'][::-1]}, text),
    }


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
    for arm, rows in (('parent', old + fresh), ('original-parent', read(folder / 'previous-answers.json')),
                      ('two-field-replay', final)):
        counts, detail, changed = defaultdict(Counter), [], {'gained': [], 'lost': []}
        expected = len(old) if arm == 'original-parent' else len(held)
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
                labels.extend((f"new/two-field-authority/{case['form']}",
                               f"new/two-field-authority/{case['condition']}/{case['form']}"))
                metrics = question_metrics(case, text)
            else:
                labels.append('previous-suite')
            if key in PREVIOUS_MISSES:
                labels.append('previous-wrong-field')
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
    cli.add_argument('--reference', default='record-format-replay-20261124')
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
            for group in ('previous-suite', 'new/two-field-authority', 'previous-wrong-field'):
                if group in groups:
                    print(arm, group, dict(groups[group]))
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
