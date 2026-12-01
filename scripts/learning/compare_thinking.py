"""Compare Qwen's two native chat templates on a frozen local assistant selection."""
import argparse
import importlib.metadata
import json
import os
import statistics
import time
from pathlib import Path
from uuid import uuid4

from assistant import local_worker, parameter_acceptance as checks
from scripts.learning.experiment import adapter_hash
from scripts.learning.protocol import EXPECTED_VERSIONS
from scripts.learning.runtime import gpu_lease


def final_answer(tokenizer, ids, thinking, open_id, close_id):
    if not ids or ids[-1] != tokenizer.eos_token_id:
        return 'generation_limit', None
    body = ids[:-1]
    if thinking:
        if body[:1] != [open_id] or body.count(open_id) != 1 or body.count(close_id) != 1:
            return 'invalid_boundary', None
        end = body.index(close_id)
        body = body[end + 1:]
    if any(t in tokenizer.all_special_ids for t in body) or open_id in body or close_id in body:
        return 'invalid_boundary', None
    answer = tokenizer.decode(body, skip_special_tokens=False).strip()
    return ('answered', answer) if answer else ('empty_answer', None)


def summarize(manifest, report):
    cases = manifest['suite']['cases']
    expected = {case['id']: case['answer'] for case in cases}
    phase = report['phase']
    if (report['status'] != 'complete' or report['check_id'] != manifest['id']
            or report['manifest_sha256'] != checks.queue.digest(manifest)
            or report['selection_fingerprint'] != manifest['selections'][phase]['fingerprint']):
        raise ValueError('思考模式報告與驗收或模型選擇不符。')
    order = [(case['id'], mode) for i, case in enumerate(cases)
             for mode in ((True, False) if i % 2 else (False, True))]
    if [(row['id'], row['thinking']) for row in report['rows']] != order:
        raise ValueError('思考模式報告缺少完整的成對回答。')
    for row in report['rows']:
        answered = row['status'] == 'answered'
        if (type(row['thinking']) is not bool or type(row['exact']) is not bool
                or (answered and (not isinstance(row['answer'], str) or not row['answer'].strip()))
                or (not answered and (row['status'] not in ('generation_limit', 'invalid_boundary', 'empty_answer')
                                      or row['answer'] is not None))
                or row['exact'] != (row['answer'] == expected[row['id']])):
            raise ValueError('思考模式報告中的最終答案或評分不符。')
    summary = {}
    for mode in (False, True):
        rows = [row for row in report['rows'] if row['thinking'] == mode]
        summary['thinking' if mode else 'direct'] = {
            'exact': sum(row['exact'] for row in rows), 'total': len(rows),
            'median_seconds': round(statistics.median(row['seconds'] for row in rows), 2),
            'missed': [row['id'] for row in rows if not row['exact']]}
    return summary


def generate(model, tokenizer, messages, thinking, delimiters):
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=thinking)
    return generate_tokens(model, tokenizer, ids, thinking, delimiters)


def generate_tokens(model, tokenizer, ids, thinking, delimiters):
    import torch
    from transformers import StaticCache

    limit = checks.models.local_models.MAX_OUTPUT_TOKENS
    if not 0 < len(ids) <= checks.models.local_models.MAX_INPUT_TOKENS:
        raise ValueError('本題超過本機輸入上限。')
    tokens = torch.tensor([ids], device='cuda')
    start = time.monotonic()
    with torch.inference_mode():
        cache = StaticCache(config=model.config, max_cache_len=len(ids) + limit)
        for begin in range(0, len(ids) - 1, 256):
            end = min(begin + 256, len(ids) - 1)
            cache = model(input_ids=tokens[:, begin:end], past_key_values=cache, use_cache=True, logits_to_keep=1,
                          attention_mask=torch.ones((1, end), device='cuda', dtype=torch.long)).past_key_values
            if cache.get_seq_length() != end:
                raise RuntimeError('本機分段輸入不完整。')
        output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), past_key_values=cache,
                                use_cache=True, disable_compile=True, logits_to_keep=1, do_sample=False,
                                max_new_tokens=limit, pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id)
        generated = output[0, len(ids):].tolist()
    status, answer = final_answer(tokenizer, generated, thinking, *delimiters)
    return {'thinking': thinking, 'status': status, 'answer': answer, 'input_tokens': len(ids),
            'output_tokens': len(generated), 'seconds': time.monotonic() - start}


def run(data_dir, check_id, phase):
    os.environ.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    if any(importlib.metadata.version(k) != v for k, v in EXPECTED_VERSIONS.items()):
        raise ValueError('請使用專案既有的本機訓練環境。')
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = checks.folder(data_dir, check_id)
    manifest = checks.read_manifest(path, live=True)
    digest = checks.queue.digest(manifest)
    if checks.models.local_models.read_json(path / 'receipt.json')['manifest_sha256'] != digest:
        raise ValueError('驗收規約摘要不符。')
    selection = manifest['selections'][phase]
    out = path.parents[1] / '_thinking-checks' / uuid4().hex
    report = {'schema': 'native_thinking_comparison_v1', 'status': 'running', 'check_id': check_id, 'phase': phase,
              'manifest_sha256': digest, 'selection_fingerprint': selection['fingerprint'],
              'runner_sha256': checks.models.file_hash(Path(__file__)), 'output_limit': checks.models.local_models.MAX_OUTPUT_TOKENS,
              'rows': []}
    with gpu_lease():
        base, adapter = checks.models.verify_assets(selection)
        torch.manual_seed(20261104)
        torch.set_num_threads(8)
        torch.cuda.set_per_process_memory_fraction(0.85)
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        delimiters = tuple(tokenizer.convert_tokens_to_ids(s) for s in ('<think>', '</think>'))
        if any(tokenizer.encode(s, add_special_tokens=False) != [t]
               for s, t in zip(('<think>', '</think>'), delimiters)) or len(set(delimiters)) != 2:
            raise ValueError('分詞器缺少預期的思考邊界。')
        model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
        if adapter is not None:
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
            if selection.get('schema') == checks.models.SCHEMA and adapter_hash(model) != selection['batch']['weights_sha256']:
                raise ValueError('實際載入的個人參數與選用批次不同。')
        model.eval()
        out.mkdir(parents=True)
        dest = out / 'report.json'
        checks.batches.save(dest, report)
        print(out.name, flush=True)
        try:
            for i, case in enumerate(manifest['suite']['cases']):
                request = {'schema': 'local_inference_request_v1', 'selection': selection,
                           'prompt': checks.model_prompt(manifest, phase, case['id'])}
                messages = local_worker.request_messages(request)
                local_worker._check_role_content(tokenizer, messages)
                for thinking in ((True, False) if i % 2 else (False, True)):
                    result = generate(model, tokenizer, messages, thinking, delimiters)
                    report['rows'].append({**result, 'id': case['id'], 'exact': result['answer'] == case['answer']})
                    checks.batches.save(dest, report)
            checks.models.validate(selection)
            if checks.read_manifest(path, live=True) != manifest:
                raise ValueError('執行期間驗收規約已變更。')
            summary = summarize(manifest, {**report, 'status': 'complete'})
            report['status'] = 'complete'
        finally:
            if report['status'] != 'complete':
                report['status'] = 'interrupted'
            checks.batches.save(dest, report)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=checks.ROOT / 'data')
    parser.add_argument('--id', required=True)
    parser.add_argument('--phase', choices=checks.PHASES, default='candidate')
    parser.add_argument('--report', help='讀回並重新評分既有的本機比較，填入執行編號')
    args = parser.parse_args()
    if args.report:
        path = checks.folder(args.data_dir, args.id)
        report_path = path.parents[1] / '_thinking-checks' / checks.batches.identifier(args.report) / 'report.json'
        report = checks.models.local_models.read_json(report_path, 4 * 1024 * 1024)
        print(json.dumps(summarize(checks.read_manifest(path), report), ensure_ascii=False, indent=2))
    else:
        run(args.data_dir, args.id, args.phase)
