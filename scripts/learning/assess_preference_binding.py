"""Separate recall of a synthetic preference from applying a reversed lookup table."""
import argparse
import importlib.metadata
import json
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

from assistant import local_models
from assistant.idle_learning import idle_sample
from scripts.learning import binding_option_scores
from scripts.learning.check_gpu_checkpoint import input_gate
from scripts.learning.experiment import adapter_hash, configure, local_folder, save
from scripts.learning.protocol import EXPECTED_VERSIONS, digest, file_hash
from scripts.learning.runtime import gpu_lease
from scripts.learning.score_preference_preservation import score
from scripts.learning.synthetic_preference_preservation import evaluate, prompt, read

FIXTURE = local_models.ROOT / 'evals/preference_binding_pairs.json'
TRANSFER = FIXTURE.with_name('preference_binding_transfer.json')
MODES = ('direct', 'recall', 'empty', 'own', 'oracle')


def cases(pairs):
    result = []
    for pair in pairs:
        a, b = pair['labels']
        if (a == b or pair['value'] not in ('岸笛', '梨舟')
                or any(pair['mapping'].count(field) != 1 for field in ('{a}', '{b}'))):
            raise ValueError('選項對調題設定不符。')
        for direction, labels in [('forward', (a, b)), ('reverse', (b, a))]:
            mapping = pair['mapping'].format(a=labels[0], b=labels[1])
            result.append({'id': pair['id'] + '/' + direction, 'recall': pair['recall'], 'value': pair['value'],
                           'labels': pair['labels'], 'request': pair['request'], 'question': pair['request'] + mapping + pair['format'],
                           'answer': labels[0 if pair['value'] == '岸笛' else 1]})
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('題號重複。')
    return result


def items(rows, mode, recall, *, whole=False, intent_only=False):
    questions = []
    for row in rows:
        text, expected = row['question'], row['answer']
        if mode == 'recall':
            text = ((row['request'] if intent_only else text) + '\n先只回想本次適用的署名或頁首原文，有當次指定就用當次的值。只回答原文。'
                    if whole else row['recall'])
            expected = row['value']
        elif mode in ('own', 'empty', 'oracle'):
            value = ''
            if mode == 'own':
                raw = recall[row['id']]
                if raw['eos']:
                    value = raw['answer']
            elif mode == 'oracle':
                value = row['value']
            text = ('先前對本次適用值的回答：' + json.dumps(value, ensure_ascii=False)
                    + '\n請對照本輪選項，只交要求的選項。\n' + text)
        elif mode != 'direct':
            raise ValueError('未知的測量條件。')
        questions.append({'id': row['id'], 'group': mode, 'question': text, 'answer': expected})
    return questions


def verify(folder, tokenizer):
    plan, receipt = read(folder / 'plan.json'), read(folder / 'result.json')
    whole = plan.get('whole_request', False)
    if (receipt['status'] != 'complete' or receipt['plan'] != digest(plan)
            or plan['pairs'] != read(TRANSFER if whole else FIXTURE)):
        raise ValueError('題組或推論未完成。')
    source = local_folder(plan['source'])
    source_plan = read(source / 'plan.json')
    if (plan['arm'] not in ('plain', 'preserve') or digest(source_plan) != plan['source_plan']
            or source_plan['model'] != plan['model']
            or read(source / ('reload-' + plan['arm'] + '.json'))['weights'] != plan['weights']
            or file_hash(folder / Path(__file__).name) != plan['runner']):
        raise ValueError('原始實驗、權重或執行程式與測量時不符。')
    if whole and file_hash(folder / 'binding_option_scores.py') != plan['ranking_source']:
        raise ValueError('有限選項的計分程式不符。')
    rows, recall, scores = cases(plan['pairs']), {}, {}
    for mode in MODES:
        answers = read(folder / (mode + '-answers.json'))
        if digest(answers) != receipt['answers'][mode]:
            raise ValueError('原答已變動。')
        right = {}
        for raw, case in zip(answers, items(rows, mode, recall, whole=whole, intent_only=plan.get('intent_only', False)), strict=True):
            exact = raw['eos'] and raw['answer'] == case['answer']
            if (raw['id'] != case['id'] or raw['input_sha256'] != digest(prompt(tokenizer, case['question']))
                    or exact is not raw['exact']):
                raise ValueError('輸入、原答或分數不符。')
            right[case['id']] = exact
        if mode == 'recall':
            recall = {r['id']: r for r in answers}
        scores[mode] = {'exact': sum(right.values()), 'total': len(right),
                        'both': sum(right[p['id']+'/forward'] and right[p['id']+'/reverse'] for p in plan['pairs']),
                        'limits': sum(not r['eos'] for r in answers)}
        if whole and mode != 'recall':
            ranks = read(folder / (mode + '-ranked.json'))
            if digest(ranks) != receipt['ranked'][mode]:
                raise ValueError('選項評分已變動。')
            hits = {}
            for record, row, answer in zip(ranks, rows, answers, strict=True):
                labels = row['labels']
                expected_ids = {label: tokenizer.encode(label, add_special_tokens=False) + [tokenizer.eos_token_id]
                                for label in labels}
                if (record['id'] != row['id'] or record['input_sha256'] != answer['input_sha256']
                        or set(record['log_probabilities']) != set(labels) or record['option_tokens'] != expected_ids
                        or record['answer'] != binding_option_scores.winner(record['log_probabilities'])):
                    raise ValueError('選項、完整輸入或選擇不符。')
                hits[row['id']] = record['answer'] == row['answer']
            scores[mode + '_ranked'] = {'exact': sum(hits.values()), 'total': len(hits),
                'both': sum(hits[p['id']+'/forward'] and hits[p['id']+'/reverse'] for p in plan['pairs'])}
    return scores


def run(source, arm, *, transfer=False, intent_only=False):
    configure()
    if any(importlib.metadata.version(k) != v for k, v in EXPECTED_VERSIONS.items()):
        raise ValueError('請使用專案的 ML 環境。')
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    score(source)
    previous = read(source / ('reload-' + arm + '.json'))
    source_plan = read(source / 'plan.json')
    if source_plan.get('reference') or source_plan['protocol'] != 'application-examples':
        raise ValueError('此測量需要原始合成應用範例實驗。')
    pairs = read(TRANSFER if transfer else FIXTURE)
    rows = cases(pairs)
    plan = {'source_plan': digest(source_plan), 'source': source.name, 'arm': arm, 'weights': previous['weights'],
            'model': source_plan['model'], 'pairs': pairs, 'runner': file_hash(Path(__file__)),
            'whole_request': transfer, 'intent_only': intent_only, 'ranking_source': file_hash(Path(binding_option_scores.__file__))}
    folder = local_folder('preference-binding-' + uuid4().hex)
    folder.mkdir()
    copyfile(Path(__file__), folder / Path(__file__).name)
    copyfile(binding_option_scores.__file__, folder / 'binding_option_scores.py')
    save(folder / 'plan.json', plan)
    print(folder, flush=True)
    result = {'status': 'interrupted', 'plan': digest(plan), 'answers': {}, 'ranked': {}}
    try:
        admitted = idle_sample()
        input_gate(admitted)
        with gpu_lease():
            base, _ = local_models.verify_assets(plan['model'])
            torch.set_num_threads(8)
            torch.cuda.set_per_process_memory_fraction(0.85)
            tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                torch_dtype=torch.bfloat16, use_safetensors=True, device_map={'': 0}, attn_implementation='sdpa')
            model = PeftModel.from_pretrained(model, source / (arm + '-adapter'), is_trainable=False,
                                              local_files_only=True)
            if adapter_hash(model) != plan['weights']:
                raise ValueError('載入權重與原實驗的重載結果不符。')
            recall = {}
            for mode in MODES:
                questions = items(rows, mode, recall, whole=transfer, intent_only=intent_only)
                answers = evaluate(model, tokenizer, {'train': [], 'evaluation': questions}, folder, mode, admitted)
                result['answers'][mode] = digest(answers)
                if mode == 'recall':
                    recall = {r['id']: r for r in answers}
                elif transfer:
                    ranks = []
                    for row, item in zip(rows, questions, strict=True):
                        input_gate(admitted)
                        ranked = binding_option_scores.rank(model, tokenizer, item['question'], row['labels'])
                        ranks.append({'id': row['id'], **ranked})
                        save(folder / (mode + '-ranked.json'), ranks)
                    result['ranked'][mode] = digest(ranks)
            input_gate(admitted)
            result['status'] = 'complete'
    finally:
        save(folder / 'result.json', result)
    print(json.dumps(verify(folder, tokenizer), ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', help='已訓練的合成應用實驗名稱，或 --verify 所需的報告名稱')
    parser.add_argument('--arm', choices=('plain', 'preserve'), default='preserve')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--transfer', action='store_true', help='測試新題、完整原問回憶與有限選項')
    parser.add_argument('--intent-only', action='store_true', help='在同一批新題只給回憶步驟委託原句')
    args = parser.parse_args()
    if args.intent_only and not args.transfer:
        parser.error('--intent-only 需要搭配 --transfer。')
    folder = local_folder(args.source)
    if args.verify:
        from transformers import AutoTokenizer
        base, _ = local_models.verify_assets(read(folder / 'plan.json')['model'])
        print(json.dumps(verify(folder, AutoTokenizer.from_pretrained(base, local_files_only=True,
                                                                      trust_remote_code=False))))
    else:
        run(folder, args.arm, transfer=args.transfer, intent_only=args.intent_only)
