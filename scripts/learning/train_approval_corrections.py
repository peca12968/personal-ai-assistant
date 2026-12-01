"""Train scoped approval decisions on an isolated copy of a verified personal adapter."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
import math
from pathlib import Path
from random import Random
import time

from assistant import idle_learning, learned_models, learning_batches
from scripts.learning import approval_correction_cases as contrasts
from scripts.learning import synthetic_preference_preservation, train_form_corrections as prior
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


STAGES = ('baseline', 'fit', 'reload')
RECIPE = {'steps': 224, 'rate': 0.00009, 'kl': 3.0, 'personal_ce': 0.65, 'seed': 20261125}


def sources():
    return {p.name: file_hash(p) for p in (Path(__file__), Path(contrasts.__file__), *prior.source_files())}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_split(suite):
    fingerprints = set()
    ids = set()
    for rows in suite.values():
        for row in rows:
            text = tuple((m['role'], ' '.join(m['content'].split())) for m in row['messages'] if m['role'] != 'system')
            if text in fingerprints or row['id'] in ids or not row['expected']:
                raise ValueError('訓練與驗收應使用獨立的完整對話與識別碼。')
            fingerprints.add(text)
            ids.add(row['id'])


def prepare(folder, previous, retention):
    old_plan, old_suite = prior.inputs(previous)
    selection = old_plan['source']
    learned_models.validate(selection)
    manifest = learning_batches.read_manifest(
        learning_batches.folder(selection['data_dir'], selection['batch']['id']), live=True)
    confirmed = [{'id': f'personal/{i}', 'messages': prior.messages(item['prompt']), 'expected': item['answer']}
                 for i, item in enumerate(manifest['items'])]
    anchors = confirmed + [row for row in old_suite['anchors'] if row['id'].startswith('ordinary-')]
    training = prior.tagged(contrasts.cases(), 'train')
    old_cases = [row for row in old_suite['evaluation'] if row['group'] != 'retention']
    # Reuse the earlier holdouts in addition to freezing an unheard set of full conversations.
    new_cases = [{**row, 'id': 'fresh-status/' + row['id'], 'group': 'fresh-status/' + row['group']}
                 for row in contrasts.cases(withheld=True)]
    old_cases = [{**row, 'group': row['group'] + '/' + row['id'].rsplit('-', 2)[-2]} for row in old_cases]
    old_retention = [row for row in old_suite['evaluation'] if row['group'] == 'retention']
    new_retention = prior.compare_fixed_inputs.read_cases(retention)
    new_retention = [{**row, 'id': 'fresh-retention/' + row['id'],
                      'group': 'fresh-retention/' + row['id'].split('/', 1)[0]} for row in new_retention]
    old_retention = [{**row, 'group': 'retention/' + row['id'].split('/')[1]} for row in old_retention]
    suite = {'train': training, 'anchors': anchors,
             'evaluation': old_cases + new_cases + old_retention + new_retention}
    check_split(suite)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'suite.json', suite)
    save(folder / 'plan.json', {'model': selection, 'suite_sha256': digest(suite), 'previous_sha256': digest(old_plan),
                               'source_files': sources(), 'recipe': RECIPE})


def inputs(folder):
    plan, suite = (read(folder / f'{name}.json') for name in ('plan', 'suite'))
    if (plan['suite_sha256'] != digest(suite) or plan['source_files'] != sources() or plan['recipe'] != RECIPE):
        raise ValueError('研究來源或凍結設定有變更。')
    check_split(suite)
    return plan, suite


def fit(model, tokenizer, suite, folder, admitted):
    import torch
    import torch.nn.functional as functional

    training = [prior.supervised(tokenizer, row) for row in suite['train']]
    anchors = [prior.supervised(tokenizer, row) for row in suite['anchors']]
    personal = [i for i, row in enumerate(suite['anchors']) if row['id'].startswith('personal/')]
    generic = [i for i in range(len(anchors)) if i not in personal]
    if not personal or not generic:
        raise ValueError('需要已確認偏好與一般能力的保留提示。')
    # One anchor each step, with every third update revisiting an exact confirmed prompt.
    model.eval()
    teacher = []
    with torch.inference_mode():
        for anchor in anchors:
            input_gate(admitted)
            teacher.append(synthetic_preference_preservation.answer_logits(model, anchor).softmax(-1).cpu())
    params = [param for name, param in model.named_parameters() if param.requires_grad and 'lora_' in name]
    if not params or len(params) != sum(int(p.requires_grad) for p in model.parameters()):
        raise ValueError('隔離訓練只允許更新 LoRA。')
    optimizer = torch.optim.AdamW(params, lr=RECIPE['rate'], weight_decay=0)
    order = list(range(len(training)))
    sampler = Random(RECIPE['seed'])
    losses = []
    deadline = time.monotonic() + 900
    model.train()
    for step in range(RECIPE['steps']):
        input_gate(admitted)
        if time.monotonic() > deadline:
            raise TimeoutError('已達 15 分鐘訓練上限。')
        if step % len(order) == 0:
            sampler.shuffle(order)
        row = training[order[step % len(order)]]
        replay = step % 3 == 0
        index = personal[(step // 3) % len(personal)] if replay else generic[(step - step // 3 - 1) % len(generic)]
        anchor = anchors[index]
        optimizer.zero_grad(set_to_none=True)
        task_loss = functional.cross_entropy(synthetic_preference_preservation.answer_logits(model, row), row[1])
        task_loss.backward()
        logits = synthetic_preference_preservation.answer_logits(model, anchor)
        penalty = functional.kl_div(logits.log_softmax(-1), teacher[index].to(logits.device), reduction='batchmean')
        recovery = functional.cross_entropy(logits, anchor[1]) if replay else penalty.new_zeros(())
        (RECIPE['kl'] * penalty + RECIPE['personal_ce'] * recovery).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        recorded = [task_loss.item(), penalty.item(), recovery.item(), norm.item()]
        if not all(math.isfinite(value) for value in recorded):
            raise ValueError('研究學習損失必須有限。')
        input_gate(admitted)
        optimizer.step()
        losses.append(recorded)
        save(folder / 'loss.json', losses)
    input_gate(admitted)
    model.save_pretrained(folder / 'candidate', safe_serialization=True)


def run(folder, stage):
    configure()
    plan, suite = inputs(folder)
    previous = {name: read(folder / f'{name}.json') for name in STAGES[:STAGES.index(stage)]}
    if any(record['status'] != 'complete' or record['plan_sha256'] != digest(plan) for record in previous.values()):
        raise ValueError('前一階段未完成或設定不符。')
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未達本機閒置門檻。')
    with (folder / f'{stage}.started').open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    result = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    try:
        if any(importlib.metadata.version(package) != version for package, version in EXPECTED_VERSIONS.items()):
            raise ValueError('本機訓練套件版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with gpu_lease():
            base, adapter = learned_models.verify_assets(plan['model'])
            torch.manual_seed(RECIPE['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            adapter_path = folder / 'candidate' if stage == 'reload' else adapter
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=stage == 'fit', local_files_only=True)
            initial = adapter_hash(model)
            if stage == 'fit':
                if initial != previous['baseline']['weights']:
                    raise ValueError('起始權重與基線不一致。')
                fit(model, tokenizer, suite, folder, admitted)
            weights = adapter_hash(model)
            if stage == 'fit' and weights == initial:
                raise ValueError('訓練未改動權重。')
            rows = prior.evaluate(model, tokenizer, suite, folder, stage, admitted)
            input_gate(admitted)
            learned_models.validate(plan['model'])
            inputs(folder)
            result.update(weights=weights, answers_sha256=digest(rows))
            if stage == 'reload' and any(previous['fit'][key] != result[key] for key in ('weights', 'answers_sha256')):
                raise ValueError('獨立重載後權重或原始生成結果不同。')
            result['status'] = 'complete'
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{stage}.json', result)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    records, exact = {}, {}
    for stage in STAGES:
        result = read(folder / f'{stage}.json')
        rows = read(folder / f'{stage}-answers.json')
        if (result['status'] != 'complete' or result['plan_sha256'] != digest(plan)
                or result['answers_sha256'] != digest(rows)):
            raise ValueError('原答報告缺漏或有變更。')
        values = []
        for case, row in zip(suite['evaluation'], rows, strict=True):
            ids = row['generated']
            if (case['id'] != row['id'] or row['input_sha256'] != digest(prior.tokens(tokenizer, case))
                    or not 1 <= len(ids) <= prior.RECIPE['max_new_tokens']):
                raise ValueError('模型輸入或輸出證據不同。')
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            values.append(ids[-1] == tokenizer.eos_token_id and answer == case['expected'])
        records[stage], exact[stage] = result, values
    if records['fit'] != records['reload'] or records['baseline']['weights'] == records['reload']['weights']:
        raise ValueError('無法驗證已訓練並獨立重載的權重。')
    counts = defaultdict(lambda: dict(total=0, before=0, after=0, gains=0, losses=0))
    for case, before, after in zip(suite['evaluation'], exact['baseline'], exact['reload'], strict=True):
        group = counts[case['group']]
        for key, value in dict(total=1,before=before,after=after,gains=after and not before,losses=before and not after).items():
            group[key] += value
    return dict(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score', *STAGES))
    parser.add_argument('name')
    parser.add_argument('--previous')
    parser.add_argument('--retention', type=Path)
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.previous or args.retention is None:
            parser.error('prepare requires --previous and --retention.')
        prepare(folder, local_folder(args.previous), args.retention)
    elif args.stage == 'score':
        print(json.dumps(score(folder), ensure_ascii=False, indent=2))
    else:
        run(folder, args.stage)
