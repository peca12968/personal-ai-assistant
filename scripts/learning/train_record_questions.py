"""Teach the model to ask about the unresolved field and respect the displayed order."""
import argparse
from collections import Counter, defaultdict
import re
from pathlib import Path

from assistant import learned_models
from scripts.learning import record_question_cases as cases, train_long_records as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash
from scripts.learning.review_natural_clarifications import alternatives_question


read = prior.read
worker = prior.worker
lora = prior.lora


def build(reference):
    prior_plan, suite = prior.inputs(reference)
    baseline, fresh = lora.result(reference, 'baseline', prior_plan)
    if baseline['weights'] != prior_plan['starting_adapter']['weights']:
        raise ValueError('長對話基線的參數不符。')
    cached = read(reference / 'old-answers.json') + fresh
    trains = [{**row, 'id': 'question-train/' + row['id']} for row in cases.cases()]
    trains += [row for row in suite['train'] if row['id'].startswith('retention-train/')]
    held = [{**row, 'id': 'question-holdout/' + row['id']} for row in cases.cases(held=True)]
    expanded = {'train': trains, 'anchors': suite['anchors'], 'evaluation': suite['evaluation'] + held}
    worker.trainer.approvals.check_split(expanded)
    plan = {key: prior_plan[key] for key in ('model', 'personal_teacher', 'starting_adapter', 'recipe', 'trainer')}
    plan.update(reference=reference.name, prior_plan=digest(prior_plan), prior_baseline=digest(baseline),
                suite=digest(expanded), cached=digest(cached),
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(cases.__file__))})
    return plan, expanded, cached


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']))
    if (plan != rebuilt or suite != read(folder / 'suite.json') or cached != read(folder / 'old-answers.json')):
        raise ValueError('來源、題目或保留基線改變。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith('question-holdout/')]}


def prepare(folder, reference):
    plan, suite, cached = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    save(folder / 'old-answers.json', cached)


def outcome(case, answer):
    if not case['id'].startswith('question-holdout/'):
        return prior.prior.prior.prior.prior.outcome(case, answer)
    if not case['needs_question']:
        return answer == case['expected']
    a, b = case['options']
    quoted = re.findall(r'「([^」]+)」', answer)
    if quoted != [case['selected'], a, b] or case['field'] not in answer:
        return False
    # 上傳檔名 is a field label here, so the action-word filter must skip it.
    field = '待選欄位'
    normalized = answer.replace(case['field'], field)
    return alternatives_question({**case, 'field': field, 'state': 'ambiguous', 'values': [a, None, b]}, normalized)


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    baseline, fresh = lora.result(folder, 'baseline', plan)
    check = worker.verified_checkpoint(folder, plan)
    reloaded, final = lora.result(folder, f'reload-{attempt}', plan)
    if (baseline['weights'] != plan['starting_adapter']['weights'] or reloaded['weights'] != check['weights']
            or reloaded['checkpoint'] != digest(check)):
        raise ValueError('驗收載入不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    results, correct_before = {}, set()
    for arm, answers in (('baseline', read(folder / 'old-answers.json') + fresh), ('reloaded', final)):
        counts, pairs, detail = defaultdict(Counter), defaultdict(list), []
        for case, row in zip(suite['evaluation'], answers, strict=True):
            ids, key = row['generated'], case['id']
            if not ids or row['id'] != key or row['input_sha256'] != digest(worker.trainer.approvals.prior.tokens(tok, case)):
                raise ValueError('回答不能逐題比對凍結輸入。')
            text = tok.decode(ids, skip_special_tokens=True).strip()
            correct = ids[-1] == tok.eos_token_id and outcome(case, text)
            if correct and arm == 'baseline':
                correct_before.add(key)
            group = case['group']
            counts[group].update(total=1, correct=correct, lost=key in correct_before and not correct)
            if key.startswith('question-holdout/'):
                pairs[key.rsplit('-', 1)[0]].append(correct)
            detail.append({'id': key, 'answer': text, 'correct': correct})
        if len(pairs) != 20 or any(len(rows) != 2 for rows in pairs.values()):
            raise ValueError('互換順序的驗收缺少配對。')
        counts['new/both-orders'] = dict(total=len(pairs), correct=sum(map(all, pairs.values())))
        results[arm] = dict(counts)
        save(folder / f'{arm}-graded.json', detail)
    save(folder / 'scores.json', results)
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='long-records-20261124')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'score':
        report = score(folder, args.attempt)
        for group, values in report['reloaded'].items():
            print(group, report['baseline'][group]['correct'], values)
    else:
        worker.run(folder, args.stage, inputs, attempt=args.attempt)
