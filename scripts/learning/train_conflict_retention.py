"""Repair conflicting-record replies while protecting confirmed personal preferences."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models, learning_batches
from scripts.learning import conflict_retention_cases as cases, continue_verified_lora as lora
from scripts.learning import preference_teacher_fit as trainer, train_revision_delivery as prior
from scripts.learning import train_approval_corrections as approvals
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def adapter(folder, weights):
    path = folder / 'candidate'
    return {'path': str(path), 'weights': weights, 'files': {
        name: file_hash(path / name) for name in ('adapter_model.safetensors', 'adapter_config.json')}}


def build(reference):
    old_plan, old_suite = prior.inputs(reference)
    saved, rows = lora.result(reference, 'reload', old_plan)
    fit, before = lora.result(reference, 'fit', old_plan)
    if fit != saved or before != rows:
        raise ValueError('待修復權重未通過獨立重載。')
    teacher = local_folder(old_plan['reference'])
    teacher_plan, _ = prior.prior.inputs(teacher)
    teacher_result, _ = lora.result(teacher, 'reload', teacher_plan)
    teacher_scores = approvals.read(teacher / 'scores.json')['reloaded']['earlier/fresh-retention/personal']
    if teacher_plan['model'] != old_plan['model'] or (teacher_scores['correct'], teacher_scores['total']) != (8, 8):
        raise ValueError('教師未保有已驗收的個人偏好。')

    model = old_plan['model']
    learned_models.validate(model)
    batch = learning_batches.read_manifest(learning_batches.folder(model['data_dir'], model['batch']['id']), live=True)
    confirmed = [row for row in old_suite['anchors'] if row['id'].startswith('personal/')]
    original = [{'id': f'personal/{i}', 'messages': approvals.prior.messages(item['prompt']), 'expected': item['answer']}
                for i, item in enumerate(batch['items'])]
    if not confirmed or confirmed != original:
        raise ValueError('個人偏好保留題與目前已確認的原始範例不符。')
    keep = [(case, reply) for case, reply in zip(old_suite['evaluation'], rows, strict=True)
            if case['group'] in ('general', 'earlier/fresh-retention/personal', 'mixed-ask', 'mixed-answer')
            or case['id'].startswith('delivery-holdout/')]
    if len(keep) != 168 or any(case['id'] != reply['id'] for case, reply in keep):
        raise ValueError('既有保留題和原始回答無法核對。')
    replay = [row for row in old_suite['train'] if row['id'].startswith('revision-train/')][:60]
    replay.extend([row for row in old_suite['train'] if row['id'].startswith('selected-train/')][:24])
    train = [{**row, 'id': 'retention-train/' + row['id']} for row in cases.cases()]
    test = [{**row, 'id': 'retention-holdout/' + row['id'], 'group': 'new/retention-' + row['group']}
            for row in cases.cases(fresh=True)]
    suite = {'train': train + replay, 'anchors': old_suite['anchors'],
             'evaluation': [case for case, _ in keep] + test}
    approvals.check_split(suite)
    cached = [row for _, row in keep]
    plan = {'reference': reference.name, 'prior_plan': digest(old_plan), 'prior_reload': digest(saved),
            'teacher_plan': digest(teacher_plan), 'teacher_reload': digest(teacher_result),
            'model': model, 'starting_adapter': adapter(reference, saved['weights']),
            'personal_teacher': adapter(teacher, teacher_result['weights']),
            'suite': digest(suite), 'cached': digest(cached), 'trainer': approvals.sources(),
            'recipe': trainer.RECIPE, 'files': {p.name: file_hash(p) for p in
                (Path(__file__), Path(cases.__file__), Path(trainer.__file__), Path(prior.__file__), Path(lora.__file__))}}
    return plan, suite, cached


def inputs(folder):
    saved = approvals.read(folder / 'plan.json')
    plan, suite, cached = build(local_folder(saved['reference']))
    if (saved != plan or suite != approvals.read(folder / 'suite.json')
            or cached != approvals.read(folder / 'old-answers.json')):
        raise ValueError('模型、教材或驗收輸入變動。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [r for r in suite['evaluation'] if r['id'].startswith('retention-holdout/')]}


def prepare(folder, reference):
    plan, suite, cached = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    save(folder / 'old-answers.json', cached)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    original, fresh = lora.result(folder, 'baseline', plan)
    fitted, raw_fit = lora.result(folder, 'fit', plan)
    loaded, raw_loaded = lora.result(folder, 'reload', plan)
    if (original['weights'] != plan['starting_adapter']['weights'] or loaded != fitted or raw_loaded != raw_fit
            or loaded['weights'] == original['weights']):
        raise ValueError('訓練及重載的數據無法驗證。')
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    cached = approvals.read(folder / 'old-answers.json')
    prior_correct, results = set(), {}
    for phase, answers in (('baseline', cached + fresh), ('reloaded', raw_loaded)):
        counts, groups, grades = defaultdict(Counter), defaultdict(list), []
        for case, row in zip(suite['evaluation'], answers, strict=True):
            key, generated = case['id'], row['generated']
            if (row['id'] != key or not generated
                    or digest(approvals.prior.tokens(tokenizer, case)) != row['input_sha256']):
                raise ValueError('回答不能逐題對照凍結輸入。')
            text = tokenizer.decode(generated, skip_special_tokens=True).strip()
            correct = generated[-1] == tokenizer.eos_token_id and prior.prior.prior.outcome(case, text)
            if correct and phase == 'baseline':
                prior_correct.add(key)
            labels = {case['group']}
            if key.startswith('retention-holdout/'):
                labels.add('new/' + case['form'])
                groups[key.rsplit('-', 1)[0]].append(correct)
            for label in labels:
                counts[label].update(total=1, correct=correct, lost=key in prior_correct and not correct)
            grades.append({'id': key, 'answer': text, 'correct': correct})
        if len(groups) != 24 or any(len(values) != 2 for values in groups.values()):
            raise ValueError('兩種交付格式的配對不完整。')
        counts['new/both'] = dict(total=24, correct=sum(map(all, groups.values())))
        results[phase] = dict(counts)
        save(folder / f'{phase}-graded.json', grades)
    save(folder / 'scores.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *lora.STAGES, 'score'))
    parser.add_argument('name')
    parser.add_argument('--reference', default='revision-delivery-20261124')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'fit':
        trainer.run(folder, inputs)
    elif args.stage == 'score':
        report = score(folder)
        for name, value in report['reloaded'].items():
            print(name, report['baseline'][name]['correct'], value)
    else:
        lora.run(folder, args.stage, fresh_inputs if args.stage == 'baseline' else inputs)
