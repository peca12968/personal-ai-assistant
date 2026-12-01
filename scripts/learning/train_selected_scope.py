"""Train selected-item contrast pairs while checking old decisions on their original prompts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import continue_verified_lora as lora, selected_scope_cases as cases
from scripts.learning import train_approval_corrections as approvals, train_balanced_authority as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def build(reference, attempt):
    old_plan, old_suite, _ = prior.inputs(reference)
    fit = prior.fit_receipt(reference, old_plan)
    loaded, responses = lora.result(reference, f'reload-{attempt}', old_plan)
    if loaded['weights'] != fit['weights']:
        raise ValueError('原候選的重載參數不符。')
    controls = [(row, raw) for row, raw in zip(old_suite['evaluation'], responses, strict=True)
                if row['group'] not in ('authority-holdout/pending-keeps', 'authority-holdout/newly-agreed',
                                        'authority-holdout/withdrawn')]
    if len(controls) != 192 or any(row['id'] != raw['id'] for row, raw in controls):
        raise ValueError('重播的對照問題與原答不符。')
    replay = [row for row in old_suite['train'] if row['id'].startswith('balanced-train/')]
    for state in ('other-agreed', 'unknown', 'withdrawn', 'conflict', 'kept', 'adopted'):
        replay.extend([row for row in old_suite['train']
                       if row['id'].startswith('replay-mixed/') and row['group'] == state][:4])
    train = [{**row, 'id': 'selected-train/' + row['id']} for row in cases.cases()]
    test = [{**row, 'id': 'selected-holdout/' + row['id'], 'group': 'new/selected-' + row['group']}
            for row in cases.cases(fresh=True)]
    suite = {'train': train + replay, 'anchors': old_suite['anchors'],
             'evaluation': [row for row, _ in controls] + test}
    approvals.check_split(suite)
    cached = [raw for _, raw in controls]
    plan = {'reference': reference.name, 'prior_attempt': attempt, 'prior_plan': digest(old_plan),
            'prior_reload': digest(loaded), 'model': old_plan['model'],
            'starting_adapter': {'path': str(reference / 'candidate'), 'weights': fit['weights'], 'files': fit['files']},
            'suite': digest(suite), 'cached': digest(cached), 'trainer': approvals.sources(),
            'files': {p.name: file_hash(p) for p in
                      (Path(__file__), Path(cases.__file__), Path(prior.__file__), Path(lora.__file__))}}
    return plan, suite, cached


def inputs(folder):
    saved = approvals.read(folder / 'plan.json')
    plan, suite, cached = build(local_folder(saved['reference']), saved['prior_attempt'])
    if (saved != plan or suite != approvals.read(folder / 'suite.json')
            or cached != approvals.read(folder / 'old-answers.json')):
        raise ValueError('凍結的題目、來源或權重已變更。')
    return plan, suite


def new_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith('selected-holdout/')]}


def prepare(folder, reference, attempt):
    plan, suite, cached = build(reference, attempt)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    save(folder / 'old-answers.json', cached)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    original, fresh = lora.result(folder, 'baseline', plan)
    in_process, raw_fit = lora.result(folder, 'fit', plan)
    reloaded, raw_reload = lora.result(folder, 'reload', plan)
    if (original['weights'] != plan['starting_adapter']['weights'] or reloaded != in_process or raw_reload != raw_fit
            or reloaded['weights'] == original['weights']):
        raise ValueError('重載與訓練的原答或參數不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    historical = approvals.read(folder / 'old-answers.json')
    before, report = set(), {}
    for name, rows in (('baseline', historical + fresh), ('reloaded', raw_reload)):
        counts, pairs, grades = defaultdict(Counter), defaultdict(list), []
        for case, row in zip(suite['evaluation'], rows, strict=True):
            ids, key = row['generated'], case['id']
            if not ids or row['id'] != key or row['input_sha256'] != digest(approvals.prior.tokens(tok, case)):
                raise ValueError('原答不能對應凍結的實際模型輸入。')
            answer = tok.decode(ids, skip_special_tokens=True).strip()
            passed = ids[-1] == tok.eos_token_id and prior.outcome(case, answer)
            if passed and name == 'baseline':
                before.add(key)
            groups = {case['group']}
            if key.startswith('fresh-mixed/'):
                groups.add('older/' + key.rsplit('-', 1)[-1])
            if key.startswith('selected-holdout/'):
                groups.add('selected/ask' if case['needs_question'] else 'selected/answer')
                pairs[key.rsplit('-', 1)[0]].append(passed)
            for group in groups:
                counts[group].update(total=1, correct=passed, lost=key in before and not passed)
            grades.append({'id': key, 'answer': answer, 'correct': passed})
        if len(pairs) != 24 or any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError('新題兩種問法配對不完整。')
        counts['selected/both'] = dict(total=24, correct=sum(map(all, pairs.values())))
        report[name] = dict(counts)
        save(folder / f'{name}-graded.json', grades)
    save(folder / 'scores.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *lora.STAGES, 'score'))
    parser.add_argument('name')
    parser.add_argument('--reference', default='balanced-authority-20261124')
    parser.add_argument('--previous-attempt', type=int, default=1)
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference), args.previous_attempt)
    elif args.stage == 'score':
        results = score(folder)
        for group, summary in results['reloaded'].items():
            print(group, results['baseline'][group]['correct'], summary)
    else:
        lora.run(folder, args.stage, new_inputs if args.stage == 'baseline' else inputs)
