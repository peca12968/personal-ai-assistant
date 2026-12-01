"""Separate durable training from idle-only checkpoint evaluation."""
import importlib.metadata
import math
from pathlib import Path

from assistant import idle_learning, learned_models
from scripts.learning import continue_verified_lora as lora, preference_teacher_fit as trainer
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


read = trainer.approvals.read


def files(path):
    return {name:file_hash(Path(path) / name) for name in ('adapter_config.json','adapter_model.safetensors')}


def verified_checkpoint(folder, plan):
    marker = read(folder / 'checkpoint.json')
    loss = read(folder / 'loss.json')
    if (marker['status'] != 'complete' or marker['plan_sha256'] != digest(plan)
            or marker['weights'] == plan['starting_adapter']['weights']
            or marker['files'] != files(folder / 'candidate') or marker['loss'] != digest(loss)
            or len(loss) != plan['recipe']['steps'] or any(len(row)!=4 or not all(map(math.isfinite,row)) for row in loss)):
        raise ValueError('訓練後保存的權重或更新證據不符。')
    return marker


def run(folder, phase, inputs, *, attempt=1):
    configure()
    plan, suite = inputs(folder)
    lora.result(folder, 'baseline', plan)
    after_training = phase == 'reload'
    checkpoint = verified_checkpoint(folder, plan) if after_training else None
    stage = f'reload-{attempt}' if after_training else 'checkpoint'
    now = idle_learning.idle_sample()
    if now['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未符合本機閒置門檻。')
    with (folder / f'{stage}.started').open('x',encoding='utf8') as file:
        file.write(str(now))
    receipt = {'status':'interrupted', 'plan_sha256':digest(plan)}
    try:
        if any(importlib.metadata.version(k)!=v for k,v in EXPECTED_VERSIONS.items()):
            raise ValueError('本機學習環境版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM,AutoTokenizer

        with gpu_lease():
            input_gate(now)
            base,_ = learned_models.verify_assets(plan['model'])
            torch.manual_seed(plan['recipe']['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tok = AutoTokenizer.from_pretrained(base,local_files_only=True,trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base,local_files_only=True,trust_remote_code=False,
                use_safetensors=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa')
            origin = plan['starting_adapter']
            path, expected = (folder / 'candidate',checkpoint['weights']) if after_training else (origin['path'],origin['weights'])
            model=PeftModel.from_pretrained(model,path,is_trainable=not after_training,local_files_only=True)
            if adapter_hash(model)!=expected:
                raise ValueError('載入的權重摘要不符。')
            if after_training:
                rows=trainer.approvals.prior.evaluate(model,tok,suite,folder,stage,now)
                input_gate(now)
                receipt.update(weights=expected,answers_sha256=digest(rows),checkpoint=digest(checkpoint))
            else:
                trainer.fit(model,tok,suite,folder,now,plan)
                weights=adapter_hash(model)
                if weights==expected:
                    raise ValueError('訓練沒有更新適配器。')
                receipt.update(weights=weights,files=files(folder/'candidate'),loss=digest(read(folder/'loss.json')))
            inputs(folder)
            receipt['status']='complete'
    except BaseException as error:
        receipt.update(error_type=type(error).__name__,error=str(error))
        raise
    finally:
        save(folder/f'{stage}.json',receipt)
