"""Rehearse prior decisions while learning to distinguish active, pending and conflicting records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import continue_verified_lora as lora, record_authority_cases as cases
from scripts.learning import train_mixed_decisions as mixed, train_paraphrased_decisions as parent
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def build(reference, cross_suite):
    old_plan, old_suite = parent.inputs(reference)
    trained, _ = lora.result(reference, 'fit', old_plan)
    restored, _ = lora.result(reference, 'reload', old_plan)
    if restored != trained:
        raise ValueError('起始候選的訓練與重載證據不同。')
    previous = parent.parent.approvals.read(cross_suite)
    if (Counter(row['group'] for row in previous) != {'general': 16, 'mixed-ask': 48, 'mixed-answer': 48}
            or any(not row['id'].startswith('fresh-mixed/') for row in previous if row['group'] != 'general')):
        raise ValueError('需要上一輪凍結的完整交叉驗收資料。')
    replay = old_suite['train']
    train = [{**row, 'id': 'authority-train/' + row['id']} for row in cases.cases()]
    holdout = [{**row, 'id': 'authority-holdout/' + row['id'],
                'group': 'authority-holdout/' + row['group']} for row in cases.cases(fresh=True)]
    suite = {'train': replay[:48] + replay[48:96:2] + replay[96::2] + train, 'anchors': old_suite['anchors'],
             'evaluation': old_suite['evaluation'] + previous + holdout}
    parent.parent.approvals.check_split(suite)
    adapter = reference / 'candidate'
    files = (Path(__file__), Path(cases.__file__), Path(parent.__file__), Path(mixed.__file__), Path(lora.__file__))
    return suite, {'model': old_plan['model'], 'reference': reference.name, 'reference_sha256': digest(old_plan),
                   'cross_suite': str(cross_suite), 'cross_sha256': file_hash(cross_suite),
                   'starting_adapter': {'path': str(adapter), 'weights': restored['weights'],
                                        'tensor_sha256': file_hash(adapter / 'adapter_model.safetensors'),
                                        'config_sha256': file_hash(adapter / 'adapter_config.json')},
                   'code': {file.name: file_hash(file) for file in files}, 'suite_sha256': digest(suite)}


def inputs(folder):
    read = parent.parent.approvals.read
    stored = read(folder / 'plan.json')
    suite, plan = build(local_folder(stored['reference']), Path(stored['cross_suite']))
    if stored != plan or suite != read(folder / 'suite.json'):
        raise ValueError('驗收資料、起始權重或計畫改變。')
    return plan, suite


def prepare(folder, reference, cross_suite):
    suite, plan = build(reference, cross_suite)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    trained, _ = lora.result(folder, 'fit', plan)
    baseline = set()
    report = {}
    for stage in ('baseline', 'reload'):
        receipt, rows = lora.result(folder, stage, plan)
        same_as_start = receipt['weights'] == plan['starting_adapter']['weights']
        if (stage == 'baseline' and not same_as_start) or (stage == 'reload' and (same_as_start or trained != receipt)):
            raise ValueError('起始、訓練或重載權重不符。')
        counts = defaultdict(Counter)
        graded = []
        for case, row in zip(suite['evaluation'], rows, strict=True):
            ids = row['generated']
            if (not ids or case['id'] != row['id']
                    or row['input_sha256'] != digest(parent.parent.approvals.prior.tokens(tokenizer, case))):
                raise ValueError('原答和評估輸入不符。')
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            key = row['id']
            scope = key.split('/', 1)[0]
            ask = case.get('needs_question', False)
            if ask:
                alternative = parent.review.alternatives_question(case, answer)
                if scope == 'authority-holdout' and case['state'] == 'ambiguous':
                    matched = alternative and case['selected'] in answer
                else:
                    matched = parent.parent.benchmark.question_matches(case, answer) or alternative
            else:
                matched = answer == case['expected']
            ok = ids[-1] == tokenizer.eos_token_id and matched
            if ok and stage == 'baseline':
                baseline.add(key)
            groups = {case.get('group', 'general'), scope + ('/ask' if ask else '/answer')}
            for group in groups:
                counts[group].update(total=1, correct=ok, lost=key in baseline and not ok,
                                     extra_question=not ask and ('?' in answer or '？' in answer))
            graded.append({'id': key, 'answer': answer, 'correct': ok})
        report[stage] = dict(counts)
        save(folder / f'{stage}-graded.json', graded)
    save(folder / 'scores.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score', *lora.STAGES))
    parser.add_argument('name')
    parser.add_argument('--reference', default='paraphrased-decisions-20261124')
    parser.add_argument('--cross-suite', type=Path)
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.cross_suite:
            parser.error('prepare requires --cross-suite.')
        prepare(folder, local_folder(args.reference), args.cross_suite.resolve())
    elif args.stage == 'score':
        scores = score(folder)
        print(json.dumps(scores, ensure_ascii=False))
    else:
        lora.run(folder, args.stage, inputs)
