"""Run a derived LoRA study without modifying or activating either parent adapter."""
import importlib.metadata
import json

from assistant import idle_learning, learned_models
from scripts.learning import train_approval_corrections as approvals
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest
from scripts.learning.runtime import gpu_lease


STAGES = ('baseline', 'fit', 'reload')


def result(folder, phase, plan):
    receipt = approvals.read(folder / f'{phase}.json')
    rows = approvals.read(folder / f'{phase}-answers.json')
    if (receipt['status'] != 'complete' or receipt['plan_sha256'] != digest(plan)
            or receipt['answers_sha256'] != digest(rows)):
        raise ValueError('階段內容不完整或已變更。')
    return receipt, rows


def run(folder, stage, inputs):
    configure()
    plan, suite = inputs(folder)
    previous = {phase: result(folder, phase, plan)[0] for phase in STAGES[:STAGES.index(stage)]}
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未達到本機閒置門檻。')
    with (folder / f'{stage}.started').open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    receipt = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    try:
        if any(importlib.metadata.version(package) != version for package, version in EXPECTED_VERSIONS.items()):
            raise ValueError('本機 ML 套件版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with gpu_lease():
            base, _ = learned_models.verify_assets(plan['model'])
            init = plan['starting_adapter']
            torch.manual_seed(approvals.RECIPE['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            path, expected = ((folder / 'candidate', previous['fit']['weights']) if stage == 'reload'
                              else (init['path'], init['weights']))
            model = PeftModel.from_pretrained(model, path, is_trainable=stage == 'fit', local_files_only=True)
            if adapter_hash(model) != expected:
                raise ValueError('已載入權重和指定摘要不符。')
            if stage == 'fit':
                approvals.fit(model, tokenizer, suite, folder, admitted)
            weights = adapter_hash(model)
            if stage == 'fit' and weights == expected:
                raise ValueError('訓練未改動適配器。')
            rows = approvals.prior.evaluate(model, tokenizer, suite, folder, stage, admitted)
            input_gate(admitted)
            inputs(folder)
            receipt.update(weights=weights, answers_sha256=digest(rows))
            if stage == 'reload' and any(receipt[key] != previous['fit'][key] for key in ('weights', 'answers_sha256')):
                raise ValueError('獨立重載後的權重或原始生成結果不同。')
            receipt['status'] = 'complete'
    except BaseException as error:
        receipt.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{stage}.json', receipt)
