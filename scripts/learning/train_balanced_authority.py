"""Train with balanced decision contrasts and reuse verified unchanged baseline work."""
import argparse
from collections import Counter, defaultdict
import importlib.metadata
from math import isfinite
from pathlib import Path
import re

from assistant import idle_learning, learned_models
from scripts.learning import balanced_authority_cases as cases, continue_verified_lora as lora
from scripts.learning import mixed_decision_cases as mixed, record_authority_cases as authority_rows
from scripts.learning import train_approval_corrections as approvals, train_record_authority as authority
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


def build(reference):
    previous = approvals.read(reference / 'plan.json')
    previous_suite = approvals.read(reference / 'suite.json')
    bridge = approvals.read(reference / 'source-line-endings-proof.json')
    rebuilt_suite, normalized = authority.build(local_folder(previous['reference']), Path(previous['cross_suite']))
    if (previous_suite != rebuilt_suite or bridge['frozen_plan'] != digest(previous)
            or bridge['normalized_plan'] != digest(normalized) or bridge['suite_sha256'] != digest(previous_suite)):
        raise ValueError('既有研究計畫與凍結題目無法核對。')
    receipt, rows = lora.result(reference, 'baseline', previous)
    if receipt['weights'] != normalized['starting_adapter']['weights']:
        raise ValueError('既有對照的權重不符。')
    kept = [(case, row) for case, row in zip(previous_suite['evaluation'], rows, strict=True)
            if case['group'] in ('general', 'earlier/fresh-retention/personal', 'mixed-ask', 'mixed-answer')
            or case['id'].startswith('authority-holdout/')]
    if len(kept) != 180 or any(case['id'] != row['id'] for case, row in kept):
        raise ValueError('無法確認既有對照的題目順序。')
    replay = []
    for state in mixed.STATES:
        replay.extend([row for row in mixed.cases() if row['group'] == state][:8])
    train = ([{**row, 'id': 'balanced-train/' + row['id']} for row in cases.cases()] +
             [{**row, 'id': 'replay-authority/' + row['id']} for row in authority_rows.cases()] +
             [{**row, 'id': 'replay-mixed/' + row['id']} for row in replay])
    new = [{**row, 'id': 'balanced-holdout/' + row['id'], 'group': 'new/' + row['group']}
           for row in cases.cases(fresh=True)]
    suite = {'train': train, 'anchors': previous_suite['anchors'], 'evaluation': [case for case, _ in kept] + new}
    approvals.check_split(suite)
    files = (Path(__file__), Path(cases.__file__), Path(mixed.__file__),
             Path(authority_rows.__file__), Path(lora.__file__))
    cached = [row for _, row in kept]
    return suite, cached, {'reference': reference.name, 'original_plan': digest(previous),
        'normalized_plan': digest(normalized), 'starting_adapter': normalized['starting_adapter'],
        'model': normalized['model'], 'suite_sha256': digest(suite), 'cached_baseline': digest(cached),
        'sources': {file.name: file_hash(file) for file in files}, 'trainer': approvals.sources(),
        'recipe': approvals.RECIPE}


def inputs(folder):
    stored = approvals.read(folder / 'plan.json')
    suite, cached, plan = build(local_folder(stored['reference']))
    if (plan != stored or suite != approvals.read(folder / 'suite.json')
            or cached != approvals.read(folder / 'baseline-cached.json')):
        raise ValueError('凍結資料、來源或對照結果變更。')
    return plan, suite, cached


def prepare(folder, reference):
    suite, cached, plan = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    save(folder / 'baseline-cached.json', cached)


def candidate_files(folder):
    return {name: file_hash(folder / 'candidate' / name)
            for name in ('adapter_model.safetensors', 'adapter_config.json')}


def fit_receipt(folder, plan):
    receipt = approvals.read(folder / 'fit.json')
    loss = approvals.read(folder / 'loss.json')
    if (receipt['status'] != 'complete' or receipt['plan_sha256'] != digest(plan)
            or receipt['weights'] == plan['starting_adapter']['weights']
            or receipt['files'] != candidate_files(folder) or receipt['loss_sha256'] != digest(loss)
            or len(loss) != plan['recipe']['steps']
            or any(len(row) != 4 or not all(map(isfinite, row)) for row in loss)):
        raise ValueError('訓練紀錄或候選權重不符。')
    return receipt


def execute(folder, stage, *, attempt=1):
    configure()
    plan, suite, cached = inputs(folder)
    fit = fit_receipt(folder, plan) if stage == 'reload' else None
    target = f'reload-{attempt}' if stage == 'reload' else stage
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise ValueError('尚未達到本機閒置門檻。')
    with (folder / f'{target}.started').open('x', encoding='utf8') as stream:
        stream.write(str(admitted))
    receipt = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    try:
        if any(importlib.metadata.version(key) != value for key, value in EXPECTED_VERSIONS.items()):
            raise ValueError('本機 ML 版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with gpu_lease():
            input_gate(admitted)
            base, _ = learned_models.verify_assets(plan['model'])
            torch.manual_seed(plan['recipe']['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            adapter = plan['starting_adapter']
            path, expected = (folder / 'candidate', fit['weights']) if fit else (adapter['path'], adapter['weights'])
            model = PeftModel.from_pretrained(model, path, is_trainable=stage == 'fit', local_files_only=True)
            if adapter_hash(model) != expected:
                raise ValueError('載入的權重摘要不符。')
            if stage == 'fit':
                approvals.fit(model, tokenizer, suite, folder, admitted)
                weights = adapter_hash(model)
                if weights == expected:
                    raise ValueError('訓練沒有改變權重。')
                receipt.update(weights=weights, files=candidate_files(folder),
                               loss_sha256=digest(approvals.read(folder / 'loss.json')))
            else:
                evaluation = suite['evaluation'][len(cached):] if stage == 'baseline' else suite['evaluation']
                rows = approvals.prior.evaluate(model, tokenizer, {'evaluation': evaluation}, folder, target, admitted)
                input_gate(admitted)
                receipt.update(weights=expected, answers_sha256=digest(rows))
            inputs(folder)
            receipt['status'] = 'complete'
    except BaseException as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{target}.json', receipt)


def outcome(case, answer):
    if not case.get('needs_question'):
        return answer == case['expected']
    if case['state'] != 'ambiguous':
        return (case['selected'] in answer or not case['group'].startswith('new/')) and (
            authority.parent.parent.benchmark.question_matches(case, answer))
    if not case['group'].startswith(('new/', 'authority-holdout/')):
        return (authority.parent.parent.benchmark.question_matches(case, answer)
                or authority.parent.review.alternatives_question(case, answer))
    quoted = [text for text in re.findall(r'「([^」]+)」', answer) if text != case['selected']]
    return (case['selected'] in answer and len(quoted) == 2 and set(quoted) == {case['values'][0], case['values'][2]}
            and authority.parent.review.alternatives_question(case, answer))


def score(folder, attempt):
    from transformers import AutoTokenizer

    plan, suite, cached = inputs(folder)
    fit = fit_receipt(folder, plan)
    original, fresh = lora.result(folder, 'baseline', plan)
    loaded, candidate = lora.result(folder, f'reload-{attempt}', plan)
    if original['weights'] != plan['starting_adapter']['weights'] or loaded['weights'] != fit['weights']:
        raise ValueError('對照或重載使用了不同權重。')
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    before, reports = set(), {}
    for label, rows in (('baseline', cached + fresh), ('reloaded', candidate)):
        counts, pairs, graded = defaultdict(Counter), defaultdict(list), []
        for case, row in zip(suite['evaluation'], rows, strict=True):
            ids, key = row['generated'], case['id']
            if not ids or key != row['id'] or row['input_sha256'] != digest(approvals.prior.tokens(tokenizer, case)):
                raise ValueError('原答無法對應到凍結輸入。')
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            ok = ids[-1] == tokenizer.eos_token_id and outcome(case, answer)
            if ok and label == 'baseline':
                before.add(key)
            group = case['group']
            groups = {group}
            if group.startswith('mixed-'):
                groups.add('mixed/' + key.rsplit('-', 1)[-1])
            if group.startswith('new/'):
                groups.add('new/ask' if case.get('needs_question') else 'new/answer')
                pairs[key.rsplit('-', 1)[0]].append(ok)
            for name in groups:
                counts[name].update(total=1, correct=ok, lost=key in before and not ok)
            graded.append({'id': key, 'correct': ok, 'answer': answer})
        if len(pairs) != 24 or any(len(pair) != 2 for pair in pairs.values()):
            raise ValueError('兩種問法的配對不完整。')
        counts['both-phrasings'] = dict(total=len(pairs), correct=sum(map(all, pairs.values())))
        reports[label] = dict(counts)
        save(folder / f'{label}-graded.json', graded)
    save(folder / 'scores.json', reports)
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    parser.add_argument('name')
    parser.add_argument('--reference', default='record-authority-20261124')
    parser.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        for group, result in score(folder, args.attempt)['reloaded'].items():
            print(group, result)
    else:
        execute(folder, args.stage, attempt=args.attempt)
