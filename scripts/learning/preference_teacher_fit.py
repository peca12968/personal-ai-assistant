"""Use a frozen earlier adapter as a teacher for confirmed personal answers."""
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
from random import Random
from time import monotonic

from assistant import idle_learning, learned_models
from scripts.learning import continue_verified_lora as lora, train_approval_corrections as approvals
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease


RECIPE = {'steps': 192, 'rate': 0.00005, 'personal_kl': 1.4, 'personal_ce': 1.25,
          'generic_kl': 2.5, 'seed': 20261125}


def restore_teacher(model, path, expected):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    model.load_adapter(str(path), adapter_name='personal_teacher', is_trainable=False, local_files_only=True)
    saved = load_file(str(Path(path) / 'adapter_model.safetensors'), device='cpu')
    set_peft_model_state_dict(model, saved, adapter_name='personal_teacher')
    restored = get_peft_model_state_dict(model, adapter_name='personal_teacher')
    if restored.keys() != saved.keys() or any(not saved[key].equal(restored[key].detach().cpu()) for key in saved):
        raise ValueError('個人偏好教師參數和存檔不符。')
    model.base_model.set_adapter(['personal_teacher'], inference_mode=True)
    checksum = hashlib.sha256()
    for name, tensor in sorted(saved.items()):
        checksum.update(name.encode('utf8'))
        checksum.update(str(tuple(tensor.shape)).encode('ascii'))
        checksum.update(tensor.float().contiguous().numpy().tobytes())
    if checksum.hexdigest() != expected:
        raise ValueError('個人偏好教師摘要不符。')


def fit(model, tokenizer, suite, folder, admitted, plan):
    import torch
    import torch.nn.functional as loss

    training = [approvals.prior.supervised(tokenizer, row) for row in suite['train']]
    reply_logits = approvals.synthetic_preference_preservation.answer_logits
    groups = ([row for row in suite['anchors'] if row['id'].startswith('personal/')],
              [row for row in suite['anchors'] if not row['id'].startswith('personal/')])
    encoded = [[approvals.prior.supervised(tokenizer, row) for row in group] for group in groups]
    if not all(encoded):
        raise ValueError('需要已確認的個人偏好和一般保留題。')

    def predictions(rows):
        result = []
        model.eval()
        with torch.inference_mode():
            for row in rows:
                input_gate(admitted)
                result.append(reply_logits(model, row).softmax(-1).cpu())
        return result

    generic = predictions(encoded[1])
    source = plan['personal_teacher']
    restore_teacher(model, source['path'], source['weights'])
    personal = predictions(encoded[0])
    model.set_adapter('default')
    model.delete_adapter('personal_teacher')
    model.set_adapter('default')
    if adapter_hash(model) != plan['starting_adapter']['weights']:
        raise ValueError('教師預計算改變了起始模型。')

    params = [param for _, param in model.named_parameters() if param.requires_grad]
    if not params or any('lora_' not in name or '.default.' not in name
                         for name, param in model.named_parameters() if param.requires_grad):
        raise ValueError('只允許更新隔離的適配器。')
    opt = torch.optim.AdamW(params, lr=RECIPE['rate'], weight_decay=0)
    order = list(range(len(training)))
    random = Random(RECIPE['seed'])
    traces = []
    deadline = monotonic() + 900
    model.train()
    for index in range(RECIPE['steps']):
        input_gate(admitted)
        if monotonic() >= deadline:
            raise TimeoutError('研究訓練超過十五分鐘。')
        if index % len(order) == 0:
            random.shuffle(order)
        row = training[order[index % len(order)]]
        use_personal = index % 2 == 0
        rows, teacher = (encoded[0], personal) if use_personal else (encoded[1], generic)
        pos = (index // 2) % len(rows)
        opt.zero_grad(set_to_none=True)
        current = loss.cross_entropy(reply_logits(model, row), row[1])
        current.backward()
        logits = reply_logits(model, rows[pos])
        kl = loss.kl_div(logits.log_softmax(-1), teacher[pos].to(logits.device), reduction='batchmean')
        ce = loss.cross_entropy(logits, rows[pos][1]) if use_personal else kl.new_zeros(())
        weight = RECIPE['personal_kl'] if use_personal else RECIPE['generic_kl']
        (weight * kl + RECIPE['personal_ce'] * ce).backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        record = [current.item(), kl.item(), ce.item(), norm.item()]
        if not all(math.isfinite(value) for value in record):
            raise ValueError('訓練更新須為有限值。')
        input_gate(admitted)
        opt.step()
        traces.append(record)
        save(folder / 'loss.json', traces)
    input_gate(admitted)
    model.save_pretrained(folder / 'candidate', safe_serialization=True, selected_adapters=['default'])


def run(folder, inputs):
    configure()
    plan, suite = inputs(folder)
    lora.result(folder, 'baseline', plan)
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未達到本機閒置門檻。')
    with (folder / 'fit.started').open('x', encoding='utf8') as marker:
        json.dump(admitted, marker)
    receipt = {'status': 'interrupted', 'plan_sha256': digest(plan)}
    try:
        if any(importlib.metadata.version(p) != v for p, v in EXPECTED_VERSIONS.items()):
            raise ValueError('本機 ML 套件版本不符。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with gpu_lease():
            base, _ = learned_models.verify_assets(plan['model'])
            torch.manual_seed(approvals.RECIPE['seed'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            source = plan['starting_adapter']
            model = PeftModel.from_pretrained(model, source['path'], is_trainable=True, local_files_only=True)
            if adapter_hash(model) != source['weights']:
                raise ValueError('起始模型與已保存摘要不符。')
            fit(model, tokenizer, suite, folder, admitted, plan)
            weights = adapter_hash(model)
            if weights == source['weights']:
                raise ValueError('訓練未改變權重。')
            results = approvals.prior.evaluate(model, tokenizer, suite, folder, 'fit', admitted)
            input_gate(admitted)
            inputs(folder)
            receipt.update(status='complete', weights=weights, answers_sha256=digest(results))
    except BaseException as err:
        receipt.update(error_type=type(err).__name__, error=str(err))
        raise
    finally:
        save(folder / 'fit.json', receipt)
