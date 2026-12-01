"""Train and measure scoped questions with no implied selection."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_question_cases as questions
from scripts.learning import record_rehearsal_cases as rehearsal
from scripts.learning import scoped_record_choice_cases as cases, train_record_authority_pairs as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
HOLDOUT = 'scoped-choice-holdout/'
LOSSES = (
    'question-holdout/1-unresolved-0', 'question-holdout/1-unresolved-1',
    'rehearsal-holdout/0-conflict-literal', 'rehearsal-holdout/1-conflict-literal',
    'rehearsal-holdout/2-conflict-literal', 'rehearsal-holdout/3-conflict-literal',
)


def workflow(row):
    return int(row['id'].split('/')[-1].split('-', 1)[0])


def build(reference):
    old, previous = prior.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, old)
    restored, baseline = lora.result(reference, 'reload-1', old)
    if (restored['checkpoint'] != digest(checkpoint) or restored['weights'] != checkpoint['weights']
            or len(baseline) != len(previous['evaluation'])):
        raise ValueError('起始權重或原答尚未完成驗收。')
    train = [{**row, 'id': 'scoped-choice-train/' + row['id']} for row in cases.cases()]
    train += [row for row in previous['train'] if row['id'].startswith('authority-pair-train/')
              and workflow(row) % 2 == 0]
    train += [{**row, 'id': 'question-train/' + row['id']} for row in questions.cases() if workflow(row) < 3]
    train += [{**row, 'id': 'rehearsal-train/' + row['id']} for row in rehearsal.cases() if workflow(row) % 2 == 0]
    held = [{**row, 'id': HOLDOUT + row['id']} for row in cases.cases(held=True)]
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
    if (plan != rebuilt or suite != read(folder / 'suite.json') or baseline != read(folder / 'old-answers.json')):
        raise ValueError('凍結的教材、原答或來源摘要已改變。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith(HOLDOUT)]}


def prepare(folder, reference):
    plan, suite, baseline = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('old-answers', baseline)):
        save(folder / f'{name}.json', value)


def outcome(case, answer):
    if not case['id'].startswith(HOLDOUT):
        return prior.outcome(case, answer)
    if case['needs_question']:
        if case['stable'] in answer:
            return False
        if case['condition'] == 'open':
            return prior.questions.outcome({**case, 'id': 'question-holdout/' + case['id']}, answer)
        return prior.outcome({**case, 'id': 'authority-pair-holdout/' + case['id']}, answer)
    return answer == case['expected']


def grade(folder, plan, suite, attempt, tokenizer):
    baseline, fresh = lora.result(folder, 'baseline', plan)
    checkpoint = worker.verified_checkpoint(folder, plan)
    restored, final = lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or restored['weights'] != checkpoint['weights']
            or restored['checkpoint'] != digest(checkpoint)):
        raise ValueError('起始或重載原答所用的權重不符。')
    tokens = worker.trainer.approvals.prior.tokens
    held = suite['evaluation']
    fingerprints = [digest(tokens(tokenizer, case)) for case in held]
    cached = read(folder / 'old-answers.json')
    for arm, answers in (('starting', cached + fresh), ('reloaded', final)):
        detail = {}
        for case, raw, fingerprint in zip(held, answers, fingerprints, strict=True):
            key, ids = raw['id'], raw['generated']
            if not ids or key != case['id'] or raw['input_sha256'] != fingerprint:
                raise ValueError('某筆原答無法核對凍結輸入。')
            text = tokenizer.decode(ids, skip_special_tokens=True).strip()
            detail[key] = {'id': key, 'answer': text, 'input_sha256': fingerprint,
                           'correct': ids[-1] == tokenizer.eos_token_id and outcome(case, text)}
        yield arm, detail


def summarize(held, detail, before):
    counts, pairs, losses = defaultdict(Counter), defaultdict(dict), []
    for case in held:
        key = case['id']
        correct = detail[key]['correct']
        lost = bool(before) and before[key]['correct'] and not correct
        groups = [case['group']]
        if key.startswith(HOLDOUT):
            state, form, stage = (case[k] for k in ('condition', 'form', 'stage'))
            groups.extend((f'new/{state}/{form}/{stage}', f'new/{state}/{stage}', f'new/{form}'))
            pairs[case['selected'], case['order'], form, stage][state] = (case['messages'], correct)
        else:
            groups.append('previous-suite')
            if key in LOSSES:
                groups.append('previous-six-losses')
        if lost:
            losses.append(key)
        for group in groups:
            counts[group].update(total=1, correct=correct, lost=lost)
    for (_, _, _, stage), pair in pairs.items():
        pending, open_ = pair['pending'], pair['open']
        # The status report and, on continuations, the preceding answer may differ.
        if any(pending[0][index] != open_[0][index] for index in (0, 1, 2, 4, 5, 6, 7)):
            raise ValueError('待審與生效配對的工作或提問已偏移。')
        counts[f'new/both-states/{stage}'].update(total=1, correct=pending[1] and open_[1])
    return counts, losses


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    reports, before = {}, {}
    for arm, detail in grade(folder, plan, suite, attempt, tokenizer):
        reports[arm], losses = summarize(suite['evaluation'], detail, before)
        save(folder / f'{arm}-graded.json', list(detail.values()))
        before = detail
    save(folder / 'scores.json', reports)
    save(folder / 'losses-by-case.json', losses)
    return reports


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-authority-pairs-20261124')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'score':
        reports = score(folder, args.attempt)
        for group, values in reports['reloaded'].items():
            print(group, dict(reports['starting'][group]), dict(values))
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
