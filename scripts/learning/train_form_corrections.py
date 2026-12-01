"""Continue a verified personal LoRA in isolation and measure exact raw-answer transfer."""
import argparse
import importlib.metadata
from pathlib import Path
from random import Random
import time

from assistant import idle_learning, learned_models, learning_batches
from scripts.learning import compare_fixed_inputs, form_correction_cases, synthetic_preference_preservation as prior
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


ROOT = learned_models.local_models.ROOT
STAGES = ('baseline', 'fit', 'reload')
RECIPE = {'steps': 144, 'rate': 0.00015, 'anchor_weight': 1.0, 'seed': 20261124, 'max_new_tokens': 48}


def tagged(rows, group):
    return [{**row, 'id': f'{group}/{row["id"]}', 'group': group} for row in rows]


def source_files():
    return (Path(__file__), Path(form_correction_cases.__file__), Path(prior.__file__),
            Path(learned_models.__file__), Path(compare_fixed_inputs.__file__))


def prepared(folder, batch, retention_path):
    selection = learned_models.select(ROOT / 'data', batch=batch)
    examples = learning_batches.read_manifest(learning_batches.folder(selection['data_dir'], batch), live=True)['items']
    previous = compare_fixed_inputs.read_cases(ROOT / 'evals/preference_code_history_pairs.json')
    retention = compare_fixed_inputs.read_cases(retention_path)
    if any(row['expected'] is None for row in retention):
        raise ValueError('保留題每題都需要一個可核對的預期答案。')
    anchors = [{'id': f'personal-{i}', 'messages': messages(item['prompt']), 'expected': item['answer']}
               for i, item in enumerate(examples)]
    anchors += [{'id': f'ordinary-{i}', 'messages': messages(row['question']), 'expected': row['answer']}
                for i, row in enumerate(prior.read(prior.SUITE)['anchors'])]
    suite = {'train': tagged(form_correction_cases.cases(), 'train'), 'anchors': anchors,
             'evaluation': tagged(previous, 'known') + tagged(form_correction_cases.cases(transfer=True), 'fresh')
             + tagged(retention, 'retention')}
    check_split(suite)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'suite.json', suite)
    save(folder / 'plan.json', {'source': selection, 'recipe': RECIPE, 'suite_sha256': digest(suite),
                               'files': {p.name: file_hash(p) for p in source_files()}})


def messages(question):
    return [{'role': 'system', 'content': form_correction_cases.SYSTEM}, {'role': 'user', 'content': question}]


def check_split(suite):
    rows = suite['train'] + suite['anchors'] + suite['evaluation']
    prompts = {row['messages'][1]['content'] for row in rows}
    if len(prompts) != len(rows) or any(not row['expected'] for row in rows):
        raise ValueError('訓練、保留和驗收題不可重疊，且必須有預期原答。')


def tokens(tokenizer, row):
    return tokenizer.apply_chat_template(row['messages'], tokenize=True, add_generation_prompt=True, enable_thinking=False)


def supervised(tokenizer, row):
    import torch

    prefix = tokens(tokenizer, row)
    target = tokenizer.encode(row['expected'], add_special_tokens=False) + [tokenizer.eos_token_id]
    if len(prefix) + len(target) > 512 or not prefix:
        raise ValueError('研究訓練或保留提示超過上限。')
    return (torch.tensor([prefix + target[:-1]], device='cuda'), torch.tensor(target, device='cuda'))


def fit(model, tokenizer, suite, folder, admitted):
    import math
    import torch
    import torch.nn.functional as functional

    training = [supervised(tokenizer, row) for row in suite['train']]
    anchors = [supervised(tokenizer, row) for row in suite['anchors']]
    model.eval()
    teacher = []
    with torch.inference_mode():
        for anchor in anchors:
            input_gate(admitted)
            teacher.append(prior.answer_logits(model, anchor).softmax(-1).cpu())
    trainable = [param for param in model.parameters() if param.requires_grad]
    if not trainable or any('lora_' not in name for name, param in model.named_parameters() if param.requires_grad):
        raise ValueError('只允許更新隔離的 LoRA 權重。')
    optimizer = torch.optim.AdamW(trainable, lr=RECIPE['rate'], weight_decay=0)
    sampler = Random(RECIPE['seed'])
    order = list(range(len(training)))
    losses = []
    deadline = time.monotonic() + 900
    model.train()
    for step in range(RECIPE['steps']):
        input_gate(admitted)
        if time.monotonic() > deadline:
            raise TimeoutError('表單更正的隔離訓練超過 15 分鐘。')
        if step % len(order) == 0:
            sampler.shuffle(order)
        row = training[order[step % len(order)]]
        anchor_index = step % len(anchors)
        anchor = anchors[anchor_index]
        optimizer.zero_grad(set_to_none=True)
        ce = functional.cross_entropy(prior.answer_logits(model, row), row[1])
        ce.backward()
        predicted = prior.answer_logits(model, anchor).log_softmax(-1)
        penalty = functional.kl_div(predicted, teacher[anchor_index].to(predicted.device), reduction='batchmean')
        (penalty * RECIPE['anchor_weight']).backward()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        if not all(math.isfinite(value) for value in (ce.item(), penalty.item(), norm.item())):
            raise ValueError('訓練更新必須有限。')
        input_gate(admitted)
        optimizer.step()
        losses.append([ce.item(), penalty.item()])
        save(folder / 'loss.json', losses)
    input_gate(admitted)
    model.save_pretrained(folder / 'candidate', safe_serialization=True)


def evaluate(model, tokenizer, suite, folder, stage, admitted):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Guard(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            input_gate(admitted)
            return False

    model.eval()
    results = []
    for row in suite['evaluation']:
        input_gate(admitted)
        ids = tokens(tokenizer, row)
        prefix = torch.tensor([ids], device='cuda')
        with torch.inference_mode():
            output = model.generate(input_ids=prefix, attention_mask=torch.ones_like(prefix), do_sample=False,
                                    max_new_tokens=RECIPE['max_new_tokens'], use_cache=True,
                                    pad_token_id=tokenizer.eos_token_id, stopping_criteria=StoppingCriteriaList([Guard()]))
        generated = output[0, len(ids):].tolist()
        results.append({'id': row['id'], 'input_sha256': digest(ids), 'generated': generated})
        save(folder / f'{stage}-answers.json', results)
    return results


def inputs(folder):
    plan, suite = (prior.read(folder / f'{name}.json') for name in ('plan', 'suite'))
    if (plan['suite_sha256'] != digest(suite) or plan['recipe'] != RECIPE
            or plan['files'] != {p.name: file_hash(p) for p in source_files()}):
        raise ValueError('研究設定、來源或題目有變更。')
    check_split(suite)
    return plan, suite


def run(folder, stage):
    configure()
    plan, suite = inputs(folder)
    preceding = STAGES[:STAGES.index(stage)]
    records = {name: prior.read(folder / f'{name}.json') for name in preceding}
    if any(record['status'] != 'complete' for record in records.values()):
        raise ValueError('請先完成前一階段。')
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('本輪尚未達到十分鐘閒置。')
    with (folder / f'{stage}.started').open('x', encoding='utf8') as stream:
        stream.write(str(admitted))
    summary = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    try:
        if any(importlib.metadata.version(package) != version for package, version in EXPECTED_VERSIONS.items()):
            raise ValueError('本機訓練套件版本與專案不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with gpu_lease():
            base, adapter = learned_models.verify_assets(plan['source'])
            torch.manual_seed(RECIPE['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            adapter_path = folder / 'candidate' if stage == 'reload' else adapter
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=stage == 'fit', local_files_only=True)
            start = adapter_hash(model)
            if stage == 'fit':
                if start != records['baseline']['weights']:
                    raise ValueError('訓練起始權重與基線不同。')
                fit(model, tokenizer, suite, folder, admitted)
                if adapter_hash(model) == start:
                    raise ValueError('訓練後 LoRA 權重未變動。')
            summary['weights'] = adapter_hash(model)
            summary['answers_sha256'] = digest(evaluate(model, tokenizer, suite, folder, stage, admitted))
            if stage == 'reload' and any(summary[k] != records['fit'][k] for k in ('weights', 'answers_sha256')):
                raise ValueError('獨立重載後的權重或模型原答不同。')
            input_gate(admitted)
            learned_models.validate(plan['source'])
            summary['status'] = 'complete'
    except BaseException as error:
        summary.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{stage}.json', summary)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    base, _ = learned_models.verify_assets(plan['source'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    reports, records = {}, {}
    for stage in STAGES:
        summary = prior.read(folder / f'{stage}.json')
        rows = prior.read(folder / f'{stage}-answers.json')
        if (summary['status'] != 'complete' or summary['plan_sha256'] != digest(plan)
                or summary['answers_sha256'] != digest(rows)):
            raise ValueError('報告或原答證據不完整。')
        counts = {}
        for row, case in zip(rows, suite['evaluation'], strict=True):
            generated = row['generated']
            if (row['id'] != case['id'] or row['input_sha256'] != digest(tokens(tokenizer, case))
                    or not 1 <= len(generated) <= RECIPE['max_new_tokens']):
                raise ValueError('模型輸入或輸出證據不符。')
            answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
            group = case['group']
            if group in ('known', 'fresh'):
                group += '/' + case['id'].rsplit('-', 2)[-2]
            values = counts.setdefault(group, [0, 0])
            values[1] += 1
            values[0] += generated[-1] == tokenizer.eos_token_id and answer == case['expected']
        records[stage], reports[stage] = summary, counts
    if (records['baseline']['weights'] == records['fit']['weights'] or records['fit'] != records['reload']):
        raise ValueError('沒有可重載且確實改變的權重。')
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score', *STAGES))
    parser.add_argument('name')
    parser.add_argument('--batch')
    parser.add_argument('--retention', type=Path)
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.batch or args.retention is None:
            parser.error('prepare requires --batch and --retention.')
        prepared(folder, args.batch, args.retention)
    elif args.stage == 'score':
        import json
        print(json.dumps(score(folder), ensure_ascii=False))
    else:
        run(folder, args.stage)
