"""Continue the stronger value adapter and test whether it learns when to ask."""
import argparse
from collections import Counter, defaultdict
import importlib.metadata
import json
from pathlib import Path

from assistant import idle_learning, learned_models
from scripts.learning import evaluate_natural_decisions as benchmark, withdrawal_replay_cases as cases
from scripts.learning import train_approval_corrections as approvals
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


STAGES = ('baseline', 'fit', 'reload')


def suite_from(reference):
    reference_plan, probes = benchmark.inputs(reference)
    prior_path = local_folder(reference_plan['reference'])
    value = reference_plan['adapters']['value']
    _, prior = approvals.inputs(prior_path / 'value')
    earlier = []
    for row in probes:
        if row['mode'] != 'answer':
            continue
        expected = (f'請確認「{row["selected"]}」這次的{row["field"]}要填什麼？' if row['needs_question'] else row['answer'])
        earlier.append({**row, 'id': 'earlier/' + row['id'], 'group': 'earlier/' + row['state'], 'expected': expected})
    validation = earlier + [{**row, 'id': 'fresh/' + row['id'], 'group': 'fresh/' + row['group']}
                            for row in cases.cases(fresh=True)]
    # Rehearse the same previously trained legal-value cases, alongside new paired contrasts.
    training = prior['train'][:80] + [{**row, 'id': 'withdrawal-train/' + row['id']} for row in cases.cases()]
    suite = {'train': training, 'anchors': prior['anchors'], 'evaluation': validation}
    approvals.check_split(suite)
    fingerprints = {path.name: file_hash(path) for path in
                    (Path(__file__), Path(cases.__file__), Path(benchmark.__file__))}
    return suite, {'reference': reference.name, 'reference_sha256': digest(reference_plan),
                   'model': reference_plan['base'], 'starting_adapter': value, 'recipe': approvals.RECIPE,
                   'suite_sha256': digest(suite), 'runner': fingerprints, 'trainer': approvals.sources()}


def prepare(folder, reference):
    suite, plan = suite_from(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'suite.json', suite)
    save(folder / 'plan.json', plan)


def inputs(folder):
    stored_plan = approvals.read(folder / 'plan.json')
    stored_suite = approvals.read(folder / 'suite.json')
    suite, plan = suite_from(local_folder(stored_plan['reference']))
    if plan != stored_plan or suite != stored_suite:
        raise ValueError('計畫、既有權重、來源或題目不符。')
    return plan, suite


def run(folder, stage):
    configure()
    plan, suite = inputs(folder)
    completed = {}
    for phase in STAGES[:STAGES.index(stage)]:
        receipt = approvals.read(folder / f'{phase}.json')
        rows = approvals.read(folder / f'{phase}-answers.json')
        if (receipt['status'] != 'complete' or receipt['plan_sha256'] != digest(plan)
                or receipt['answers_sha256'] != digest(rows)):
            raise ValueError('前一階段結果尚未完成或已變更。')
        completed[phase] = receipt
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未到本機閒置條件。')
    with (folder / f'{stage}.started').open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    receipt = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    try:
        if any(importlib.metadata.version(pkg) != ver for pkg, ver in EXPECTED_VERSIONS.items()):
            raise ValueError('本機訓練套件版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with gpu_lease():
            base, _ = learned_models.verify_assets(plan['model'])
            torch.manual_seed(plan['recipe']['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            start = plan['starting_adapter']
            path = folder / 'candidate' if stage == 'reload' else start['path']
            model = PeftModel.from_pretrained(model, path, is_trainable=stage == 'fit', local_files_only=True)
            initial = adapter_hash(model)
            expected = completed['fit']['weights'] if stage == 'reload' else start['weights']
            if initial != expected:
                raise ValueError('已載入權重與已驗證來源摘要不符。')
            if stage == 'fit':
                approvals.fit(model, tokenizer, suite, folder, admitted)
            verified = adapter_hash(model)
            if stage == 'fit' and verified == initial:
                raise ValueError('訓練未變更權重。')
            rows = approvals.prior.evaluate(model, tokenizer, suite, folder, stage, admitted)
            input_gate(admitted)
            inputs(folder)
            receipt.update(weights=verified, answers_sha256=digest(rows))
            if stage == 'reload' and any(receipt[k] != completed['fit'][k] for k in ('weights', 'answers_sha256')):
                raise ValueError('新程序的生成 token 或權重不符。')
            receipt['status'] = 'complete'
    except BaseException as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{stage}.json', receipt)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    reports, receipts, correct_before = {}, {}, set()
    for stage in STAGES:
        receipt = approvals.read(folder / f'{stage}.json')
        rows = approvals.read(folder / f'{stage}-answers.json')
        if (receipt['status'] != 'complete' or receipt['plan_sha256'] != digest(plan)
                or receipt['answers_sha256'] != digest(rows)):
            raise ValueError('驗收原答不完整。')
        receipts[stage] = receipt
        counts = defaultdict(Counter)
        graded = []
        for item, raw in zip(suite['evaluation'], rows, strict=True):
            ids = raw['generated']
            if (item['id'] != raw['id'] or not ids
                    or raw['input_sha256'] != digest(approvals.prior.tokens(tokenizer, item))):
                raise ValueError('推論輸入或輸出與封存資料不符。')
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            asks = '?' in answer or '？' in answer
            expected = benchmark.question_matches(item, answer) if item['needs_question'] else answer == item['expected']
            correct = ids[-1] == tokenizer.eos_token_id and expected
            if correct and stage == 'baseline':
                correct_before.add(item['id'])
            lost = item['id'] in correct_before and not correct
            split = item['id'].split('/', 1)[0]
            aggregate = split + ('/needs-question' if item['needs_question'] else '/can-answer')
            keys = [item['group'], aggregate]
            if not item['needs_question'] and split == 'fresh' and item['state'] in ('agreed', 'reinstated'):
                keys += ['fresh/confirmed-after-withdrawal']
            for key in keys:
                counts[key].update(total=1, correct=correct, lost=lost, unnecessary_question=asks and not item['needs_question'])
            graded.append({'id': item['id'], 'raw': answer, 'correct': correct, 'asks': asks})
        reports[stage] = counts
        save(folder / f'{stage}-graded.json', graded)
    if (receipts['baseline']['weights'] != plan['starting_adapter']['weights']
            or receipts['fit']['weights'] == receipts['baseline']['weights'] or receipts['fit'] != receipts['reload']):
        raise ValueError('訓練與獨立程序重載沒有通過。')
    save(folder / 'scores.json', reports)
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score', *STAGES))
    parser.add_argument('name')
    parser.add_argument('--reference')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.reference:
            parser.error('prepare requires --reference.')
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        print(json.dumps(score(folder), ensure_ascii=False))
    else:
        run(folder, args.stage)
