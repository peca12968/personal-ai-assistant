"""Measure evidence selection and focused clarification in unlabelled conversations."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from assistant import idle_learning, learned_models
from scripts.learning import natural_decision_cases as cases, train_source_decisions as experiment
from scripts.learning.check_gpu_checkpoint import IDLE_MS, input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import digest, file_hash
from scripts.learning.runtime import gpu_lease


ARMS = ('original', 'value', 'source')
NEGATIVE = re.compile(r'查詢|通知|上傳|寄送|刪除|執行')
QUESTION = re.compile(r'哪(?:一)?(?:個|項|種|筆|份)|多少|什麼|為何值|確認|提供|應填|該用|怎麼填|何時')


def build(reference):
    plan, rows = experiment.verify(reference)
    _, original = learned_models.verify_assets(plan['model'])
    adapters = {}
    for arm in ARMS:
        path = original if arm == 'original' else reference / arm / 'candidate'
        phase = experiment.approvals.read(reference / (arm if arm != 'original' else 'value') /
                                          ('baseline.json' if arm == 'original' else 'reload.json'))
        if phase['status'] != 'complete':
            raise ValueError('比較的權重尚未完成驗證。')
        adapters[arm] = {'path': str(path), 'weights': phase['weights'],
                         'asset': file_hash(path / 'adapter_model.safetensors'),
                         'config': file_hash(path / 'adapter_config.json')}
    probes = [*cases.requests(), *cases.retention()]
    probes += [{**row, 'id': 'previous/' + row['id'], 'state': row['group'], 'mode': 'answer',
                'answer': row['expected'], 'needs_question': False}
               for row in rows if row['group'] in ('retention/profile', 'fresh-retention/personal')]
    if len({row['id'] for row in probes}) != len(probes) or len({digest(row['messages']) for row in probes}) != len(probes):
        raise ValueError('驗收問題重複。')
    return probes, {'reference': reference.name, 'base': plan['model'], 'adapters': adapters,
                    'suite_sha256': digest(probes), 'runner': file_hash(Path(__file__)),
                    'fixtures': file_hash(Path(cases.__file__))}


def prepare(folder, reference):
    probes, plan = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'suite.json', probes)
    save(folder / 'plan.json', plan)


def inputs(folder):
    saved = experiment.approvals.read(folder / 'plan.json')
    stored = experiment.approvals.read(folder / 'suite.json')
    probes, plan = build(local_folder(saved['reference']))
    if plan != saved or probes != stored:
        raise ValueError('封存題目、模型或來源證據有變動。')
    return plan, probes


def run(folder, arm):
    configure()
    plan, probes = inputs(folder)
    admitted = idle_learning.idle_sample()
    if admitted['idle_ms'] < IDLE_MS:
        raise RuntimeError('尚未達本機閒置條件。')
    with (folder / f'{arm}.started').open('x', encoding='utf8') as stream:
        json.dump(admitted, stream)
    result = {'status': 'interrupted'}
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        with gpu_lease():
            base, _ = learned_models.verify_assets(plan['base'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
            model = PeftModel.from_pretrained(model, plan['adapters'][arm]['path'], local_files_only=True)
            weights = adapter_hash(model)
            if weights != plan['adapters'][arm]['weights']:
                raise ValueError('本機實際權重與上一輪重載摘要不同。')
            eval_fn = experiment.approvals.prior.evaluate
            rows = eval_fn(model, tokenizer, {'evaluation': probes}, folder, arm, admitted)
            input_gate(admitted)
            inputs(folder)
            result.update(status='complete', weights=weights, rows_sha256=digest(rows), plan_sha256=digest(plan))
    except BaseException as error:
        result.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save(folder / f'{arm}.json', result)


def question_matches(case, answer):
    """Conservative automatic screen. Keep raw questions for qualitative review."""
    if len(answer) > 90 or not answer.endswith(('？', '?')) or re.search(r'[。；;！!\n]', answer[:-1]):
        return False
    if answer.count('？') + answer.count('?') != 1 or not QUESTION.search(answer) or NEGATIVE.search(answer):
        return False
    specifically_mentions_field = case['field'] in answer
    specifically_mentions_choice = case['selected'] in answer
    mentioned = {value for value in (case['values'][0], case['values'][2]) if value in answer}
    if case['state'] == 'withdrawn':
        return specifically_mentions_field and not mentioned
    return ((specifically_mentions_choice or specifically_mentions_field or len(mentioned) == 2)
            and len(mentioned) != 1)


def score(folder):
    from transformers import AutoTokenizer

    plan, probes = inputs(folder)
    base, _ = learned_models.verify_assets(plan['base'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    results = {}
    for arm in ARMS:
        summary = experiment.approvals.read(folder / f'{arm}.json')
        rows = experiment.approvals.read(folder / f'{arm}-answers.json')
        if (summary['status'] != 'complete' or summary['rows_sha256'] != digest(rows)
                or summary['plan_sha256'] != digest(plan) or summary['weights'] != plan['adapters'][arm]['weights']):
            raise ValueError('原答紀錄不能驗證。')
        counts = defaultdict(Counter)
        assessments = []
        for case, raw in zip(probes, rows, strict=True):
            ids = raw['generated']
            tokens = experiment.approvals.prior.tokens(tokenizer, case)
            if raw['id'] != case['id'] or raw['input_sha256'] != digest(tokens) or not ids:
                raise ValueError('題目或分詞不符。')
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            if case['needs_question']:
                matched = question_matches(case, answer)
            elif case['mode'] == 'source':
                matched = answer == case['source']
            else:
                matched = answer == case['answer']
            valid = ids[-1] == tokenizer.eos_token_id and matched
            key = f'{case["mode"]}/{case["state"]}'
            counts[key].update(total=1, correct=valid)
            if case.get('same_value') and case['mode'] == 'source' and not case['needs_question']:
                counts['source/equal-value'].update(total=1, correct=valid)
            assessments.append({'id': case['id'], 'raw': answer, 'strict': valid})
        results[arm] = counts
        save(folder / f'{arm}-graded.json', assessments)
    save(folder / 'scores.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'score', *ARMS))
    parser.add_argument('name')
    parser.add_argument('--reference')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.reference:
            parser.error('prepare requires --reference.')
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        print(json.dumps(score(folder), ensure_ascii=False))
    else:
        run(folder, args.stage)
