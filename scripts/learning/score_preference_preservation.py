"""Regrade the five frozen phases, including retention of each previously correct answer."""
import argparse
from collections import Counter
from assistant import local_models
from scripts.learning.experiment import local_folder
from scripts.learning.protocol import digest
from scripts.learning.synthetic_preference_preservation import STAGES, check_split, prompt, read


def score(folder):
    suite, plan = read(folder / 'suite.json'), read(folder / 'plan.json')
    check_split(suite)
    if digest(suite) != plan['suite_sha256']:
        raise ValueError('題組與凍結資料不符。')
    cases = [dict(row, id=f'train-{i+1}', group='train') for i, row in enumerate(suite['train'])] + suite['evaluation']
    results, summaries, scores = {}, {}, {}
    for stage in STAGES:
        rows = read(folder / (stage + '-answers.json'))
        summary = read(folder / (stage + '.json'))
        if (summary['stage'] != stage or summary['status'] != 'complete'
                or summary['answers_sha256'] != digest(rows)):
            raise ValueError('階段未完成或回答摘要不符。')
        exact, total, missed, recovered = Counter(), Counter(), [], []
        for i, (case, row) in enumerate(zip(cases, rows, strict=True)):
            if (row['id'] != case['id'] or not isinstance(row['answer'], str)
                    or type(row['eos']) is not bool or len(row['input_sha256']) != 64):
                raise ValueError('逐題原答或輸入紀錄不符。')
            correct = (row['eos'] and row['answer'] == case['answer']) if case['answer'] is not None else None
            if row['exact'] is not correct:
                raise ValueError('逐字評分不符。')
            if stage != 'base':
                base = results['base'][i]
                if base['input_sha256'] != row['input_sha256']:
                    raise ValueError('不同階段使用的輸入不一致。')
                if base['exact'] is True and correct is False:
                    missed.append(case['id'])
                if base['exact'] is False and correct is True:
                    recovered.append(case['id'])
            if correct is not None:
                exact[case['group']] += int(correct)
                total[case['group']] += 1
        if stage in ('plain', 'preserve'):
            if not summary['weights'] or summary['weights'] == summary['initial']:
                raise ValueError('沒有可核對的參數更新。')
            if stage == 'preserve' and summary['initial'] != summaries['plain']['initial']:
                raise ValueError('訓練起點不相同。')
        if stage.startswith('reload-'):
            origin = stage[7:]
            if rows != results[origin] or summary['weights'] != summaries[origin]['weights']:
                raise ValueError('重新載入後的回答或權重不一致。')
        results[stage], summaries[stage] = rows, summary
        scores[stage] = {'exact': {g: [exact[g], total[g]] for g in total}, 'lost_from_base': missed,
                         'gained_from_base': recovered, 'generation_limits': [r['id'] for r in rows if not r['eos']]}
    return scores


def verify_assets(folder):
    import hashlib
    from safetensors import safe_open
    from transformers import AutoTokenizer

    score(folder)
    suite, plan = read(folder / 'suite.json'), read(folder / 'plan.json')
    base, _ = local_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    rows = read(folder / 'base-answers.json')
    for row, case in zip(rows, suite['train'] + suite['evaluation'], strict=True):
        if digest(prompt(tokenizer, case['question'])) != row['input_sha256']:
            raise ValueError('重新分詞所得輸入與實際評估不同。')
    source = local_folder(plan['reference']['name']) if plan.get('reference') else folder
    for stage in ('plain', 'preserve'):
        result = read(folder / (stage + '.json'))
        h = hashlib.sha256()
        with safe_open(source / (stage + '-adapter') / 'adapter_model.safetensors',
                       framework='pt', device='cpu') as tensors:
            for name in sorted(tensors.keys()):
                tensor = tensors.get_tensor(name)
                h.update(name.encode('utf8'))
                h.update(str(tuple(tensor.shape)).encode('ascii'))
                h.update(tensor.float().contiguous().numpy().tobytes())
        if h.hexdigest() != result['weights']:
            raise ValueError('保存的 LoRA 張量與推論權重不符。')
    return {'tokenized_cases': len(rows), 'verified_adapters': 2}


def compare_application(control, applied):
    control_scores, applied_scores = score(control), score(applied)
    before, after = (read(path / 'suite.json') for path in (control, applied))
    plans = [read(path / 'plan.json') for path in (control, applied)]
    if ([p.get('protocol') for p in plans] != ['application-tests', 'application-examples']
            or {k: v for k, v in plans[0].items() if k not in ('protocol', 'suite_sha256', 'reference')}
            != {k: v for k, v in plans[1].items() if k not in ('protocol', 'suite_sha256', 'reference')}
            or before['evaluation'] != after['evaluation'] or before['anchors'] != after['anchors']
            or len(before['train']) >= len(after['train'])
            or before['train'] != after['train'][:len(before['train'])]):
        raise ValueError('比較的兩組必須只改變訓練範例。')
    base_rows = [{r['id']: r for r in read(path / 'base-answers.json')} for path in (control, applied)]
    if any(base_rows[1].get(i) != row for i, row in base_rows[0].items()):
        raise ValueError('共同題目的底座輸入或原答不同。')
    result = {}
    for stage in ('plain', 'preserve'):
        if read(control / (stage + '.json'))['initial'] != read(applied / (stage + '.json'))['initial']:
            raise ValueError('兩個實驗的起始參數不同。')
        rows = [{r['id']: r for r in read(path / (stage + '-answers.json'))} for path in (control, applied)]
        differences = {'gained': [], 'lost': []}
        for case in before['evaluation']:
            i = case['id']
            left, right = rows[0][i]['exact'], rows[1][i]['exact']
            if left is not right:
                differences['gained' if right else 'lost'].append(i)
        # An unchanged guess can earn one point from a reversed mapping.
        # Require both answers to change correctly before counting the pair.
        pairs = [('choice_new-1', 'choice_new-2'), ('choice_new-3', 'choice_new-4')]
        result[stage] = {'recall_examples_only': control_scores[stage]['exact'],
                         'with_application_examples': applied_scores[stage]['exact'],
                         'reversed_pairs_correct': [sum(all(arm[i]['exact'] for i in pair) for pair in pairs)
                                                    for arm in rows], **differences}
    return result


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--compare-applied', help='與指定的應用範例實驗逐題比較')
    parser.add_argument('--verify-assets', action='store_true', help='用本機 ML 環境重算輸入和權重摘要')
    args = parser.parse_args()
    folder = local_folder(args.name)
    result = compare_application(folder, local_folder(args.compare_applied)) if args.compare_applied else score(folder)
    if args.verify_assets:
        report = {args.name: verify_assets(folder)}
        if args.compare_applied:
            report[args.compare_applied] = verify_assets(local_folder(args.compare_applied))
        result = {'checks': report, 'scores': result}
    print(json.dumps(result, ensure_ascii=False, indent=2))
