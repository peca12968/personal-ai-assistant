"""Paired idle-only LoRA study with a fixed synthetic suite and a frozen base teacher."""
import argparse
import importlib.metadata
import json
import math
import time
from pathlib import Path

from assistant import local_models
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from assistant.idle_learning import idle_sample
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease

ROOT = local_models.ROOT
SUITE = ROOT / 'evals/synthetic_preference_preservation.json'
STAGES = ('base', 'plain', 'preserve', 'reload-plain', 'reload-preserve')
SYSTEM = '請用繁體中文，依本次要求直接作答。'
STEPS = 48
RATE = 0.0003
SEED = 20261124


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_split(suite):
    train, anchors, evaluation = (suite[k] for k in ('train', 'anchors', 'evaluation'))
    questions = [row['question'].strip() for row in train + anchors + evaluation]
    if (not all((train, anchors, evaluation)) or len(set(questions)) != len(questions)
            or not all(questions) or not all(row['answer'] for row in train + anchors)
            or len({row['id'] for row in evaluation}) != len(evaluation)):
        raise ValueError('訓練、保留用例及評估題的問題必須獨立。')


def make_suite(protocol):
    suite = read(SUITE)
    if protocol in ('application-tests', 'application-examples'):
        extra = read(ROOT / 'evals/synthetic_preference_application.json')
        suite['evaluation'].extend(extra['new_evaluation'])
        if protocol == 'application-examples':
            suite['train'].extend(extra['additional_train'])
    elif protocol != 'recall':
        raise ValueError('未知的訓練規約。')
    return suite


def recipe():
    return {'model': local_models.select(), 'steps': STEPS, 'rate': RATE, 'seed': SEED, 'kl_weight': 1.0,
            'rank': 8, 'alpha': 16, 'target_modules': ['q_proj', 'v_proj'], 'system': SYSTEM}


def reference_evidence(name, suite):
    from scripts.learning.score_preference_preservation import score

    folder = local_folder(name)
    score(folder)
    source_suite, source_plan = read(folder / 'suite.json'), read(folder / 'plan.json')
    if (source_suite['train'] != suite['train'] or source_suite['anchors'] != suite['anchors']
            or any(source_plan.get(key) != value for key, value in recipe().items())):
        raise ValueError('來源實驗的訓練內容或設定與對照組不同。')
    phases = {stage: read(folder / (stage + '.json')) for stage in ('plain', 'preserve')}
    if source_plan.get('reference') or any('reused' in r for r in phases.values()):
        raise ValueError('請選擇實際執行訓練且完成獨立重載的來源。')
    return {'name': name, 'plan_sha256': digest(source_plan), 'phases': phases}


def prepare(folder, protocol, reference=None):
    suite = make_suite(protocol)
    check_split(suite)
    if reference and protocol != 'application-tests':
        raise ValueError('只有相同回憶範例的對照組可以重用來源。')
    evidence = reference_evidence(reference, suite) if reference else None
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'suite.json', suite)
    save(folder / 'plan.json', {'protocol': protocol, 'suite_sha256': digest(suite), 'reference': evidence,
         'source_sha256': file_hash(Path(__file__)), **recipe()})


def prompt(tokenizer, question):
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=False)


def example(tokenizer, row):
    import torch
    prefix = prompt(tokenizer, row['question'])
    target = tokenizer.encode(row['answer'] + tokenizer.eos_token, add_special_tokens=False)
    if not target or len(prefix) + len(target) > 192:
        raise ValueError('訓練題超過已設定的長度。')
    return (torch.tensor([prefix + target[:-1]], device='cuda'),
            torch.tensor(target, device='cuda'))


def answer_logits(model, row):
    ids, target = row
    return model(input_ids=ids, use_cache=False, logits_to_keep=target.numel()).logits[0].float()


def fit(model, tokenizer, suite, stage, admitted, folder, plan):
    import torch
    import torch.nn.functional as f
    from peft import LoraConfig, get_peft_model

    train = [example(tokenizer, row) for row in suite['train']]
    anchors = [example(tokenizer, row) for row in suite['anchors']]
    teacher = []
    if stage == 'preserve':
        model.eval()
        with torch.inference_mode():
            for row in anchors:
                input_gate(admitted)
                teacher.append(answer_logits(model, row).softmax(-1).cpu())
    torch.manual_seed(SEED)
    model = get_peft_model(model, LoraConfig(r=plan['rank'], lora_alpha=plan['alpha'], lora_dropout=0,
                            target_modules=plan['target_modules'], bias='none', task_type='CAUSAL_LM'))
    initial = adapter_hash(model)
    if stage == 'preserve' and initial != read(folder / 'plain.json')['initial']:
        raise ValueError('兩組起始參數不同。')
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=RATE, weight_decay=0)
    model.train()
    history = []
    deadline = time.monotonic() + 900
    for step in range(STEPS):
        input_gate(admitted)
        if time.monotonic() > deadline:
            raise TimeoutError('研究訓練超過時限。')
        row = train[step % len(train)]
        optimizer.zero_grad(set_to_none=True)
        ce = f.cross_entropy(answer_logits(model, row), row[1])
        ce.backward()
        penalty = 0.0
        if stage == 'preserve':
            idx = step % len(anchors)
            predicted = answer_logits(model, anchors[idx]).log_softmax(-1)
            kl = f.kl_div(predicted, teacher[idx].to(predicted.device), reduction='batchmean')
            (kl * plan['kl_weight']).backward()
            penalty = kl.item()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        if not all(math.isfinite(x) for x in (ce.item(), penalty, norm.item())):
            raise ValueError('非有限更新。')
        input_gate(admitted)
        optimizer.step()
        history.append([ce.item(), penalty])
        save(folder / (stage + '-loss.json'), history)
    input_gate(admitted)
    model.save_pretrained(str(folder / (stage + '-adapter')), safe_serialization=True)
    return model, initial


def evaluate(model, tokenizer, suite, folder, stage, admitted):
    import torch
    from transformers import StoppingCriteriaList, StoppingCriteria

    class Guard(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            input_gate(admitted)
            return False

    rows = []
    model.eval()
    cases = [dict(c, id=f'train-{i+1}', group='train') for i, c in enumerate(suite['train'])] + suite['evaluation']
    for case in cases:
        input_gate(admitted)
        ids = prompt(tokenizer, case['question'])
        tokens = torch.tensor([ids], device='cuda')
        with torch.inference_mode():
            result = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=48,
                 do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id,
                 stopping_criteria=StoppingCriteriaList([Guard()]))
        generated = result[0, len(ids):].tolist()
        answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
        ended = generated[-1] == tokenizer.eos_token_id
        rows.append({'id': case['id'], 'input_sha256': digest(ids), 'answer': answer, 'eos': ended,
                     'exact': (ended and answer == case['answer']) if case['answer'] is not None else None})
        save(folder / (stage + '-answers.json'), rows)
    return rows


def run(folder, stage):
    configure()
    plan, suite = read(folder / 'plan.json'), read(folder / 'suite.json')
    if (digest(suite) != plan['suite_sha256'] or suite != make_suite(plan.get('protocol', 'recall'))
            or plan['source_sha256'] != file_hash(Path(__file__))
            or any(plan.get(k) != v for k, v in recipe().items())):
        raise ValueError('實驗來源或題組已變動。')
    previous = STAGES.index(stage)
    if previous and read(folder / (STAGES[previous-1] + '.json'))['status'] != 'complete':
        raise ValueError('前一階段尚未完成。')
    reference = plan.get('reference')
    if reference and reference_evidence(reference['name'], suite) != reference:
        raise ValueError('來源訓練證據已變更。')
    origin = local_folder(reference['name']) if reference else folder
    admitted = idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未達到十分鐘閒置。')
    with (folder / (stage + '.started')).open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    summary = {'status': 'interrupted', 'stage': stage}
    try:
        if any(importlib.metadata.version(k) != v for k,v in EXPECTED_VERSIONS.items()):
            raise ValueError('需要專案的固定學習環境。')
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        with gpu_lease():
            base, _ = local_models.verify_assets(plan['model'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            torch.manual_seed(SEED)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                torch_dtype=torch.bfloat16, use_safetensors=True, device_map={'': 0}, attn_implementation='sdpa')
            input_gate(admitted)
            if stage in ('plain', 'preserve') and not reference:
                model, summary['initial'] = fit(model, tokenizer, suite, stage, admitted, folder, plan)
            elif stage != 'base':
                arm = stage.removeprefix('reload-')
                model = PeftModel.from_pretrained(model, origin / (arm + '-adapter'),
                                                   is_trainable=False, local_files_only=True)
                if reference:
                    source = reference['phases'][arm]
                    if adapter_hash(model) != source['weights']:
                        raise ValueError('來源權重與已驗證的訓練結果不符。')
                    summary.update(reused=reference['name'], initial=source['initial'])
            summary['weights'] = None if stage == 'base' else adapter_hash(model)
            rows = evaluate(model, tokenizer, suite, folder, stage, admitted)
            if stage.startswith('reload-'):
                original = stage[7:]
                if (rows != read(folder / (original + '-answers.json'))
                        or summary['weights'] != read(folder / (original + '.json'))['weights']):
                    raise ValueError('新程序重新載入的參數或原答不符。')
            input_gate(admitted)
            summary.update(status='complete', answers_sha256=digest(rows))
    except BaseException as error:
        summary.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / (stage + '.json'), summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *STAGES))
    parser.add_argument('name')
    parser.add_argument('--protocol', choices=('recall', 'application-tests', 'application-examples'),
                        help='準備時可指定偏好應用題及訓練範例')
    parser.add_argument('--reference-trained', help='在新題上重新執行已訓練且完成驗證的回憶對照權重')
    args = parser.parse_args()
    if (args.protocol or args.reference_trained) and args.stage != 'prepare':
        parser.error('--protocol 僅用於準備一個新的實驗。')
    workspace = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(workspace, args.protocol or 'recall', args.reference_trained)
    else:
        run(workspace, args.stage)
