"""Offline BF16 training for the last four Qwen3.8-27B text layers."""
import argparse
from contextlib import closing, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from assistant.learning_batches import save, Stale
from assistant.learning_queue import digest
from assistant.local_models import read_json
from assistant.qwen27_engine import ASSETS
from scripts.learning import qwen27_checkpoints
from scripts.learning.qwen27_inputs import MAX_SEQUENCE, TrainingTokenizer, training_input_evidence
from scripts.learning.runtime import consume_fit_ticket, ModelPowerRequired, require_web_model, web_model_task


TAIL_LAYERS = 4
SEED = 20261126


class FitSourceReader:
    def __init__(self, database):
        self.path = Path(database).resolve()

    def connect(self):
        from assistant.backup import readonly
        db = readonly(self.path)
        db.row_factory = sqlite3.Row
        return closing(db)


def parameters_digest(parameters):
    import torch

    digest = hashlib.sha256()
    for name, param in sorted(parameters):
        data = param.detach().cpu().contiguous()
        digest.update(str((name, data.dtype, data.shape)).encode())
        digest.update(data.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def fit(folder, *, checkpoints=None, manifest_sha256=None, source_database=None, reuse_frozen_activations=False,
        checkpoint_fit=False, resume_checkpoint=None):
    from assistant.qwen27_learning import continuation_adapter, examples_current, prepared_training_assets, save_fit_result

    require_web_model('training')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      CUDA_CACHE_PATH=str(ASSETS / 'cuda-cache'), HF_HOME=str(ASSETS / 'cache'),
                      TORCH_HOME=str(ASSETS / 'cache'), TORCHINDUCTOR_CACHE_DIR=str(ASSETS / 'torch-cache'))
    manifest = read_json(folder / 'manifest.json', 1024 * 1024)
    if manifest_sha256 is not None and digest(manifest) != manifest_sha256:
        raise ValueError('微調批次檔案已變更，請重新核對學習來源。')
    source_store = FitSourceReader(source_database) if source_database is not None else None
    parent = manifest.get('parent_adapter')
    if 'parent_adapter' in manifest and source_store is None:
        raise Stale('接續微調需核對原適配器與確認更正的本機資料庫。')
    parent_file = continuation_adapter(source_store, manifest)

    def check_sources():
        if source_store is not None:
            examples_current(source_store, manifest)

    def check_prepared_inputs():
        check_sources()
        if 'train_revision' in manifest or 'weights' in manifest:
            prepared_training_assets(manifest)

    check_prepared_inputs()
    if checkpoint_fit:
        if checkpoints is not None or source_store is None or manifest_sha256 is None or reuse_frozen_activations:
            raise ValueError('正式微調檢查點需有獨立批次、確認來源及固定訓練配方。')
        checkpoints = qwen27_checkpoints.FitCheckpoints(folder, resume_checkpoint, check_sources)
    if checkpoints is not None:
        checkpoints.verify_manifest(manifest)
    source = ASSETS / 'train'
    tokenizer = TrainingTokenizer(source)
    examples = []
    for index, row in enumerate(manifest['items'], 1):
        sequence, target = tokenizer.example(row)
        if len(sequence) > MAX_SEQUENCE:
            raise ValueError(f'第 {index} 筆確認更正需要 {len(sequence):,} tokens，微調上限為 {MAX_SEQUENCE:,} tokens。')
        examples.append((sequence, target))
    training_inputs = [training_input_evidence(*example) for example in examples]
    check_prepared_inputs()
    if 'training_inputs' in manifest and training_inputs != manifest['training_inputs']:
        raise Stale('確認更正的訓練分詞與批次準備時不同，請重新核對並準備批次。')
    epochs = max(2, (8 + len(examples) - 1) // len(examples))
    updates = examples * epochs

    def save_progress(phase, step):
        with qwen27_checkpoints.fit_output('微調進度') if checkpoint_fit else nullcontext():
            save(folder / 'progress.json', {'phase': phase, 'step': step, 'total': len(updates)})

    if checkpoint_fit:
        if len(updates) != qwen27_checkpoints.total_steps(len(examples)):
            raise ValueError('微調步數與檢查點配方不符。')
        checkpoints.verify_examples(examples, len(updates))
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from torch import nn
    from torch.func import functional_call
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

    activations = {}
    checked_sequences = set()
    cached_steps = 0
    activation_key = replay = None

    class FrozenCPUBlock(nn.Module):
        def __init__(self, block, device, boundary):
            super().__init__()
            self.block, self.device = block, device
            self.boundary = boundary
            if any(p.requires_grad or p.device.type != 'cpu' for p in block.parameters()):
                raise ValueError('offload prefix must be frozen on the CPU')

        def forward(self, *args, **kwargs):
            if activation_key is not None and (len(args) != 1 or kwargs.get('past_key_values') is not None
                                               or kwargs.get('use_cache') is not False):
                raise ValueError('重用凍結層輸出只支援無解碼狀態的完整序列。')
            with torch.no_grad():
                if replay is not None:
                    return replay.clone() if self.boundary else args[0]
                state = {name: p.to(self.device) for name, p in self.block.named_parameters()}
                state.update({name: p.to(self.device) for name, p in self.block.named_buffers()})
                output = functional_call(self.block, state, args, kwargs, strict=True)
                if self.boundary and activation_key is not None and activation_key not in activations:
                    hidden = args[0]
                    if output.requires_grad or (output.shape, output.device, output.dtype) != (hidden.shape, hidden.device, hidden.dtype):
                        raise ValueError('無法核對凍結層的輸出形狀與型別。')
                    activations[activation_key] = output.detach().clone()
                return output

    check_sources()
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError('CUDA 裝置不支援原生 BF16。')
    if checkpoint_fit:
        checkpoints.verify_device()
    device = torch.device('cuda:0')
    torch.cuda.set_per_process_memory_fraction(0.88, device)
    check_prepared_inputs()
    save_progress('loading', 0)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(source, dtype='auto', device_map={'': 'cpu'},
             local_files_only=True, trust_remote_code=False, use_safetensors=True, attn_implementation='sdpa')
    check_prepared_inputs()
    base.requires_grad_(False)
    language = base.model.language_model
    count = len(language.layers)
    split = count - TAIL_LAYERS
    if count != 64 or language.embed_tokens.weight.dtype != torch.bfloat16:
        raise ValueError('底座不是預期的 64 層 BF16 Qwen3.8-27B。')
    if reuse_frozen_activations and (not 1 <= len(examples) <= 8 or language.config.attention_dropout != 0):
        raise ValueError('凍結層輸出重用需要單批一至八筆、無注意力 dropout 的 BF16 訓練。')
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0,
        layers_to_transform=list(range(split, count)), layers_pattern='layers',
        target_modules=['q_proj', 'v_proj', 'gate_proj', 'up_proj', 'down_proj'])
    model = get_peft_model(base, config)
    if parent_file is not None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load

        training_files = parent['training_files']
        config_name, weights_name = 'adapter/adapter_config.json', 'adapter/adapter_model.safetensors'
        config_bytes = (parent_file.parent / config_name).read_bytes()
        weights_bytes = (parent_file.parent / weights_name).read_bytes()
        if (hashlib.sha256(config_bytes).hexdigest() != training_files[config_name]
                or hashlib.sha256(weights_bytes).hexdigest() != training_files[weights_name]):
            raise Stale('原適配器訓練檔案已變更。')
        saved_config = json.loads(config_bytes)
        config_fields = ('r', 'lora_alpha', 'lora_dropout', 'layers_to_transform', 'layers_pattern', 'bias',
                         'fan_in_fan_out', 'use_rslora', 'use_dora', 'rank_pattern', 'alpha_pattern', 'modules_to_save')
        if (any(saved_config.get(key) != getattr(config, key) for key in config_fields)
                or set(saved_config.get('target_modules', ())) != set(config.target_modules)):
            raise Stale('原適配器的 LoRA 設定與目前接續微調設定不相容。')
        set_peft_model_state_dict(model, load(weights_bytes), adapter_name='default')
        del weights_bytes
    for module in (language.embed_tokens, language.rotary_emb, language.norm, base.lm_head):
        module.to(device)
    for pos in range(count):
        if pos < split:
            language.layers[pos] = FrozenCPUBlock(language.layers[pos], device, pos == split - 1)
        else:
            language.layers[pos].to(device)
    parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not parameters or any('lora_' not in name or p.device.type != 'cuda' for name, p in parameters):
        raise ValueError('適配器的可訓練參數無法核對。')
    initial = parameters_digest(parameters)
    if parent is not None and initial != parent['trained_weights_sha256']:
        raise Stale('接續微調載入的初始參數與原適配器保存指紋不同。')
    trainable = [p for _, p in parameters]
    optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0)
    model.train()
    if checkpoint_fit:
        steps = checkpoints.restore(model, optimizer, initial)
    elif checkpoints is not None:
        steps = checkpoints.restore(model, optimizer, examples, initial, len(updates))
    else:
        steps = []
    check_sources()
    save_progress('training', len(steps))
    for step, (ids, target) in enumerate(updates[len(steps):], len(steps) + 1):
        check_sources()
        activation_key = tuple(ids) if reuse_frozen_activations else None
        replay = activations.get(activation_key)
        verify_replay = replay is not None and activation_key not in checked_sequences
        if verify_replay:
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
        inputs = torch.tensor([ids], device=device)
        labels = torch.tensor(target, device=device)
        mask = torch.ones_like(inputs)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            output = model(input_ids=inputs, attention_mask=mask, use_cache=False,
                           logits_to_keep=len(target) + 1).logits[0, :-1]
            loss = nn.functional.cross_entropy(output.float(), labels)
        if replay is not None:
            cached_steps += 1
        if verify_replay:
            replay = None
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                uncached = model(input_ids=inputs, attention_mask=mask, use_cache=False,
                                 logits_to_keep=len(target) + 1).logits[0, :-1]
            if (not torch.equal(output, uncached) or not torch.equal(cpu_rng, torch.get_rng_state())
                    or not torch.equal(cuda_rng, torch.cuda.get_rng_state(device))):
                raise ValueError('重用凍結層的作答分數或隨機狀態與完整計算不同，已停止微調。')
            del uncached
            checked_sequences.add(activation_key)
        if not torch.isfinite(loss):
            raise ValueError('訓練損失不為有限值。')
        loss.backward()
        gradient = nn.utils.clip_grad_norm_(trainable, 1, error_if_nonfinite=True)
        if float(gradient) <= 0:
            raise ValueError('適配器沒有有效梯度。')
        check_sources()
        optimizer.step()
        # A concurrent source edit invalidates this update before a checkpoint records it.
        check_sources()
        steps.append({'loss': float(loss.detach()), 'gradient': float(gradient)})
        if checkpoints is not None:
            checkpoints.commit(steps)
        save_progress('training', step)
    final = parameters_digest(parameters)
    if initial == final:
        raise ValueError('適配器參數未更新。')
    check_prepared_inputs()
    with qwen27_checkpoints.fit_output('微調權重') if checkpoint_fit else nullcontext():
        model.save_pretrained(folder / 'adapter', safe_serialization=True, save_embedding_layers=False)
    report = {'initial': initial, 'weights': final, 'steps': steps, 'training_inputs': training_inputs,
              'cuda_peak_reserved_mib': torch.cuda.max_memory_reserved() / 1024 ** 2}
    if parent is not None:
        continuation_adapter(source_store, manifest)
        report['parent_adapter'] = parent
    if reuse_frozen_activations:
        report['frozen_activation_reuse'] = {'cached_steps': cached_steps, 'parity_checks': len(checked_sequences),
                                             'cache_bytes': sum(value.nbytes for value in activations.values())}
    if checkpoint_fit:
        report['checkpoint'] = {'resumed_after': checkpoints.resumed_after, 'final_sha256': checkpoints.head['sha256']}
    with qwen27_checkpoints.fit_output('微調完成紀錄') if checkpoint_fit else nullcontext():
        save_fit_result(folder, manifest, report, check_sources=check_prepared_inputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--source-database', required=True, type=Path)
    parser.add_argument('--reuse-frozen-activations', action='store_true')
    parser.add_argument('--checkpoint-fit', action='store_true')
    parser.add_argument('--resume-checkpoint')
    options = parser.parse_args()
    if options.resume_checkpoint and not options.checkpoint_fit:
        parser.error('--resume-checkpoint requires --checkpoint-fit')
    folder = options.folder
    try:
        consume_fit_ticket(folder, sys.stdin.readline(66).strip())
        with web_model_task('training'):
            fit(folder, manifest_sha256=options.manifest_sha256, source_database=options.source_database,
                reuse_frozen_activations=options.reuse_frozen_activations, checkpoint_fit=options.checkpoint_fit,
                resume_checkpoint=options.resume_checkpoint)
    except (ModelPowerRequired, Stale) as exc:
        parser.exit(2, str(exc) + '\n')
    except qwen27_checkpoints.Unverified as exc:
        parser.exit(qwen27_checkpoints.UNVERIFIED_EXIT, str(exc) + '\n')
    except qwen27_checkpoints.WriteInterrupted as exc:
        parser.exit(qwen27_checkpoints.WRITE_INTERRUPTED_EXIT, str(exc) + '\n')
