"""Offline BF16 training for the last four Qwen3.8-27B text layers."""
import argparse
import hashlib
import os
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assistant.learning_batches import save
from assistant.local_models import read_json
from assistant.qwen27_engine import ASSETS
from scripts.learning.qwen27_inputs import MAX_SEQUENCE, TrainingTokenizer
from scripts.learning.runtime import consume_fit_ticket, ModelPowerRequired, require_web_model, web_model_task


TAIL_LAYERS = 4
SEED = 20261126


def parameters_digest(parameters):
    import torch

    digest = hashlib.sha256()
    for name, param in sorted(parameters):
        data = param.detach().cpu().contiguous()
        digest.update(str((name, data.dtype, data.shape)).encode())
        digest.update(data.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def fit(folder):
    require_web_model('training')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      CUDA_CACHE_PATH=str(ASSETS / 'cuda-cache'), HF_HOME=str(ASSETS / 'cache'),
                      TORCH_HOME=str(ASSETS / 'cache'), TORCHINDUCTOR_CACHE_DIR=str(ASSETS / 'torch-cache'))
    manifest = read_json(folder / 'manifest.json', 1024 * 1024)
    source = ASSETS / 'train'
    tokenizer = TrainingTokenizer(source)
    examples = []
    for index, row in enumerate(manifest['items'], 1):
        sequence, target = tokenizer.example(row)
        if len(sequence) > MAX_SEQUENCE:
            raise ValueError(f'第 {index} 筆確認更正需要 {len(sequence):,} tokens，微調上限為 {MAX_SEQUENCE:,} tokens。')
        examples.append((sequence, target))
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from torch import nn
    from torch.func import functional_call
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    class FrozenCPUBlock(nn.Module):
        def __init__(self, block, device):
            super().__init__()
            self.block, self.device = block, device
            if any(p.requires_grad or p.device.type != 'cpu' for p in block.parameters()):
                raise ValueError('offload prefix must be frozen on the CPU')

        def forward(self, *args, **kwargs):
            with torch.no_grad():
                state = {name: p.to(self.device) for name, p in self.block.named_parameters()}
                state.update({name: p.to(self.device) for name, p in self.block.named_buffers()})
                return functional_call(self.block, state, args, kwargs, strict=True)

    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('CUDA 裝置不支援原生 BF16。')
    device = torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(0.88, device)
    save(folder / 'progress.json', {'phase': 'loading', 'step': 0})
    base = Qwen3_5ForConditionalGeneration.from_pretrained(source, dtype='auto', device_map={'': 'cpu'},
             local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation='sdpa')
    base.requires_grad_(False)
    language = base.model.language_model
    count = len(language.layers)
    split = count - TAIL_LAYERS
    if count != 64 or language.embed_tokens.weight.dtype != torch.bfloat16:
        raise ValueError('底座不是預期的 64 層 BF16 Qwen3.8-27B。')
    model = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0,
        layers_to_transform=list(range(split, count)), layers_pattern='layers',
        target_modules=['q_proj', 'v_proj', 'gate_proj', 'up_proj', 'down_proj']))
    for module in (language.embed_tokens, language.rotary_emb, language.norm, base.lm_head):
        module.to(device)
    for pos in range(count):
        if pos < split:
            language.layers[pos] = FrozenCPUBlock(language.layers[pos], device)
        else:
            language.layers[pos].to(device)
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not parameters or any('lora_' not in name or p.device.type != 'cuda' for name, p in parameters):
        raise ValueError('適配器的可訓練參數無法核對。')
    initial = parameters_digest(parameters)
    trainable = [p for _, p in parameters]
    optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0)
    model.train()
    steps = []
    epochs = max(2, (8 + len(examples) - 1) // len(examples))
    for step, (ids, target) in enumerate(examples * epochs, 1):
        inputs = torch.tensor([ids], device=device)
        labels = torch.tensor(target, device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            output = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False,
                           logits_to_keep=len(target) + 1).logits[0, :-1]
            loss = nn.functional.cross_entropy(output.float(), labels)
        if not torch.isfinite(loss):
            raise ValueError('訓練損失不為有限值。')
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
        if float(gradient) <= 0:
            raise ValueError('適配器沒有有效梯度。')
        optimizer.step()
        steps.append({'loss': float(loss.detach()), 'gradient': float(gradient)})
        save(folder / 'progress.json', {'phase': 'training', 'step': step, 'total': len(examples) * epochs})
    final = parameters_digest(parameters)
    if initial == final:
        raise ValueError('適配器參數未更新。')
    model.save_pretrained(folder / 'adapter', safe_serialization=True, save_embedding_layers=False)
    from assistant.qwen27_learning import save_fit_result
    save_fit_result(folder, manifest, {'initial': initial, 'weights': final, 'steps': steps,
                                      'cuda_peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024 ** 2})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    try:
        consume_fit_ticket(folder, sys.stdin.readline(66).strip())
    except ModelPowerRequired as exc:
        parser.exit(2, str(exc) + '\n')
    with web_model_task('training'):
        fit(folder)
