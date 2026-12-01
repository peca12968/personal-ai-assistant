"""Compare local base and successive personal adapters on identical tokenized messages."""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from uuid import uuid4

from assistant import learned_models, learning_batches, local_worker
from scripts.learning.compare_thinking import generate_tokens
from scripts.learning.experiment import adapter_hash
from scripts.learning.protocol import EXPECTED_VERSIONS
from scripts.learning.runtime import gpu_lease


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf8')).hexdigest()


def read_cases(path):
    cases = json.loads(path.read_text(encoding='utf8'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('題組需要至少一題。')
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or set(case) != {'id', 'messages', 'expected'}:
            raise ValueError('題目格式錯誤。')
        messages = case['messages']
        if (not isinstance(case['id'], str) or not case['id'] or case['id'] in seen
                or not isinstance(messages, list) or len(messages) != 2
                or any(not isinstance(m, dict) or set(m) != {'role', 'content'}
                       or not isinstance(m['content'], str) or not m['content'].strip() for m in messages)
                or [m['role'] for m in messages] != ['system', 'user']
                or case['expected'] is not None and not isinstance(case['expected'], str)):
            raise ValueError('需要獨立題號、固定的系統與使用者訊息，以及可選的逐字答案。')
        seen.add(case['id'])
    return cases


def set_half_strength(model, adapter_names):
    from peft.tuners.lora.layer import LoraLayer

    layers = [layer for layer in model.modules() if isinstance(layer, LoraLayer)]
    if not layers or any(list(layer.active_adapters) != adapter_names
                         or any(name not in layer.lora_A for name in adapter_names) for layer in layers):
        raise ValueError('每一層都必須套用所有指定的 LoRA。')
    for layer in layers:
        original = {name: layer.scaling[name] for name in adapter_names}
        layer.scale_layer(0.5)
        if any(layer.scaling[name] != original[name] * 0.5 for name in adapter_names):
            raise ValueError('個人參數影響比例未生效。')
    return len(layers)


def load_parent_blend(model, selection):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    _, adapter = learned_models.verify_assets(selection)
    model.load_adapter(str(adapter), adapter_name='earlier', is_trainable=False, local_files_only=True)
    saved = load_file(str(adapter / 'adapter_model.safetensors'), device='cpu')
    # Adding a second adapter to a BF16 base may round its values before PEFT upcasts
    # the new layers. Restore the verified file after those layers reach FP32.
    set_peft_model_state_dict(model, saved, adapter_name='earlier')
    loaded = get_peft_model_state_dict(model, adapter_name='earlier')
    if loaded.keys() != saved.keys() or any(not loaded[k].detach().cpu().equal(saved[k]) for k in saved):
        raise ValueError('載入的上一版個人參數與檔案不符。')
    model.base_model.set_adapter(['default', 'earlier'], inference_mode=True)
    return set_half_strength(model, ['default', 'earlier'])


def run(data, batch, suite, include_half_strength=False, include_parent_blend=False):
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    if any(importlib.metadata.version(k) != v for k, v in EXPECTED_VERSIONS.items()):
        raise ValueError('請使用已驗證的本機學習環境。')
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cases = read_cases(suite)
    current = learned_models.select(data, batch=batch)
    manifest = learning_batches.read_manifest(learning_batches.folder(data, batch), live=True)
    if not manifest.get('parent'):
        raise ValueError('需要具有上一代權重的批次。')
    selections = {'base': learned_models.select(data),
                  'parent': learned_models.select(data, batch=manifest['parent']['id']), 'candidate': current}
    if include_half_strength:
        selections['candidate_half'] = current
    if include_parent_blend:
        selections['parent_blend'] = current
    out = data / 'learning-batches' / '_fixed_inputs' / uuid4().hex
    out.mkdir(parents=True)
    learning_batches.save(out / 'suite.json', cases)
    report = {'status': 'running', 'suite_sha256': digest(cases), 'selections': selections,
              'runner_sha256': learned_models.file_hash(Path(__file__)),
              'generation_sha256': learned_models.file_hash(Path(__file__).with_name('compare_thinking.py')),
              'scaled_layers': {}, 'rows': []}
    destination = out / 'report.json'
    learning_batches.save(destination, report)
    print(out, flush=True)
    common = {}
    try:
        with gpu_lease():
            torch.manual_seed(20261104)
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            for name, selection in selections.items():
                base, adapter = learned_models.verify_assets(selection)
                tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
                delimiters = tuple(tokenizer.convert_tokens_to_ids(s) for s in ('<think>', '</think>'))
                model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                    use_safetensors=True, torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
                if adapter:
                    model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
                    if adapter_hash(model) != selection['batch']['weights_sha256']:
                        raise ValueError('載入的權重摘要不符。')
                if name == 'candidate_half':
                    report['scaled_layers'][name] = set_half_strength(model, ['default'])
                if name == 'parent_blend':
                    report['scaled_layers'][name] = load_parent_blend(model, selections['parent'])
                    if adapter_hash(model) != current['batch']['weights_sha256']:
                        raise ValueError('載入前一版時改變了本代參數。')
                model.eval()
                for case in cases:
                    messages = case['messages']
                    local_worker._check_role_content(tokenizer, messages)
                    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                        enable_thinking=False)
                    fingerprint = digest(ids)
                    if common.setdefault(case['id'], fingerprint) != fingerprint:
                        raise ValueError('同一題的完整輸入 token 不相符。')
                    result = generate_tokens(model, tokenizer, ids, False, delimiters)
                    if result['input_tokens'] != len(ids):
                        raise ValueError('推論輸入長度不符。')
                    report['rows'].append({**result, 'selection': name, 'id': case['id'],
                        'input_sha256': fingerprint, 'exact': (result['answer'] == case['expected']
                                                              if case['expected'] is not None else None)})
                    learning_batches.save(destination, report)
                learned_models.validate(selection)
                del model, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
                print(name, flush=True)
            report['status'] = 'complete'
    finally:
        if report['status'] != 'complete':
            report['status'] = 'interrupted'
        learning_batches.save(destination, report)
    return out


def verify(folder):
    from transformers import AutoTokenizer

    cases = read_cases(folder / 'suite.json')
    report = json.loads((folder / 'report.json').read_text(encoding='utf8'))
    selections = report['selections']
    names = ['base', 'parent', 'candidate']
    scaled = [name for name in ('candidate_half', 'parent_blend') if name in selections]
    names.extend(scaled)
    if (report['status'] != 'complete' or digest(cases) != report['suite_sha256']
            or set(selections) != set(names)
            or any(selections[name] != selections['candidate']
                   or report['scaled_layers'].get(name, 0) <= 0 for name in scaled)):
        raise ValueError('比較紀錄不完整或與題組不符。')
    current = selections['candidate']
    manifest = learning_batches.read_manifest(
        learning_batches.folder(current['data_dir'], current['batch']['id']), live=True)
    if (selections['base'] != learned_models.select(current['data_dir'])
            or selections['parent'] != learned_models.select(current['data_dir'], batch=manifest['parent']['id'])):
        raise ValueError('底座或上一代權重不符。')
    for name in names[:3]:
        learned_models.validate(selections[name])
    base, _ = learned_models.verify_assets(selections['base'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = {}
    for case in cases:
        ids = tokenizer.apply_chat_template(case['messages'], tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False)
        tokens[case['id']] = (len(ids), digest(ids))
    expected_order = [(name, c) for name in names for c in cases]
    for row, (name, case) in zip(report['rows'], expected_order, strict=True):
        completed = row['status'] == 'answered'
        if (row['selection'] != name or row['id'] != case['id']
                or tokens[case['id']] != (row['input_tokens'], row['input_sha256'])
                or row['thinking'] is not False or not 1 <= row['output_tokens'] <= learned_models.local_models.MAX_OUTPUT_TOKENS
                or completed != (isinstance(row['answer'], str) and bool(row['answer'].strip()))
                or not completed and (row['answer'] is not None
                                      or row['status'] not in ('invalid_boundary', 'generation_limit', 'empty_answer'))
                or row['exact'] is not (row['answer'] == case['expected'] if case['expected'] is not None else None)):
            raise ValueError('逐題輸入、模型、作答狀態或評分與紀錄不符。')
    return {'cases': len(cases), 'selections': names, 'rows': len(report['rows']),
            'answered': sum(r['status'] == 'answered' for r in report['rows'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=learned_models.local_models.ROOT / 'data')
    parser.add_argument('--batch')
    parser.add_argument('--suite', type=Path)
    parser.add_argument('--verify-run', type=Path, help='從保存的題組重新核對完整輸入和評分')
    parser.add_argument('--include-half-strength', action='store_true', help='額外測試只在記憶體調低的第二版參數')
    parser.add_argument('--include-parent-blend', action='store_true', help='額外測試兩代 LoRA 各占一半')
    args = parser.parse_args()
    if args.verify_run:
        if args.batch or args.suite or args.include_half_strength or args.include_parent_blend:
            parser.error('--verify-run 只接受既有紀錄。')
        print(json.dumps(verify(args.verify_run), ensure_ascii=False))
    elif args.batch and args.suite:
        run(args.data_dir.resolve(), args.batch, args.suite, args.include_half_strength, args.include_parent_blend)
    else:
        parser.error('請提供 --batch 和 --suite，或 --verify-run。')
