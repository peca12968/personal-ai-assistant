"""Verify a position-based reply against the question each adapter actually asked."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

from assistant import learned_models
from scripts.learning import train_record_order as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read = study.read
lora = study.lora
tokens = study.worker.trainer.approvals.prior.tokens


def build(study_folder, arm, attempt):
    from transformers import AutoTokenizer

    plan, suite = study.inputs(study_folder)
    checkpoint = study.worker.verified_checkpoint(study_folder, plan)
    if arm == 'starting':
        receipt, generated = lora.result(study_folder, 'baseline', plan)
        source = plan['starting_adapter']
        rows = read(study_folder / 'old-answers.json') + generated
    else:
        receipt, rows = lora.result(study_folder, f'reload-{attempt}', plan)
        if receipt.get('checkpoint') != digest(checkpoint):
            raise ValueError('實際問句的來源不是已核對的重載證據。')
        source = {'path': str(study_folder / 'candidate'), 'weights': checkpoint['weights'],
                  'files': checkpoint['files']}
    if (receipt['weights'] != source['weights'] or study.worker.files(source['path']) != source['files']
            or plan['recipe']['seed'] != study.worker.trainer.approvals.RECIPE['seed']):
        raise ValueError('接續的參數或推論種子不符。')
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    entries = {row['id']: row for row in suite['evaluation']}
    branches, origins, counts = [], {}, defaultdict(Counter)
    for case, raw in zip(suite['evaluation'], rows, strict=True):
        key = case['id']
        if key.startswith('order-holdout/') and '-ask-' in key:
            family, next_id = 'new', key.replace('-ask-', '-second-')
        elif key.startswith('question-holdout/') and '-unresolved-' in key:
            family, next_id = 'retained', key.replace('-unresolved-', '-second-')
        else:
            continue
        counts[family].update(total=1)
        ids = raw['generated']
        if raw['id'] != key or raw['input_sha256'] != digest(tokens(tokenizer, case)) or not ids:
            raise ValueError('第一輪原答與輸入不符。')
        question = tokenizer.decode(ids, skip_special_tokens=True).strip()
        if ids[-1] != tokenizer.eos_token_id or not study.outcome(case, question):
            continue
        counts[family].update(correct_question=1)
        follow = entries[next_id]
        if case['messages'] != follow['messages'][:-2]:
            raise ValueError('補答原句與第一輪使用者脈絡不同。')
        next_case = {**follow, 'messages': [*case['messages'], {'role': 'assistant', 'content': question},
                                           follow['messages'][-1]]}
        branches.append(next_case)
        origins[next_id] = {'group': family, 'question': digest(raw), 'input': digest(tokens(tokenizer, next_case))}
    protocol = {'model': plan['model'], 'starting_adapter': source, 'study': digest(plan), 'source': digest(receipt),
                'suite': digest(branches), 'origins': digest(origins), 'counts': dict(counts),
                'runner': file_hash(Path(__file__))}
    return protocol, branches, origins, tokenizer


def frozen(folder, study_folder, arm, attempt):
    protocol, branches, origins, tokenizer = build(study_folder, arm, attempt)
    if (protocol != read(folder / 'plan.json') or branches != read(folder / 'suite.json')
            or origins != read(folder / 'origins.json')):
        raise ValueError('凍結的實際問句或接續題目已改變。')
    return protocol, branches, origins, tokenizer


def run(study_folder, arm, attempt, phase):
    folder = study_folder / f'branches-{attempt}' / arm
    if phase == 'prepare':
        protocol, branches, origins, _ = build(study_folder, arm, attempt)
        folder.mkdir(parents=True, exist_ok=False)
        for name, data in (('plan', protocol), ('suite', branches), ('origins', origins)):
            save(folder / f'{name}.json', data)
        return
    if phase == 'run':
        if read(folder / 'suite.json'):
            def inputs(path):
                checked, rows, _, _ = frozen(path, study_folder, arm, attempt)
                return checked, {'evaluation': rows}
            lora.run(folder, 'baseline', inputs)
        else:
            frozen(folder, study_folder, arm, attempt)
        return
    protocol, branches, origins, tokenizer = frozen(folder, study_folder, arm, attempt)
    receipt, raw = lora.result(folder, 'baseline', protocol) if branches else (None, [])
    if receipt and receipt['weights'] != protocol['starting_adapter']['weights']:
        raise ValueError('補答用的參數不是第一問的版本。')
    counts = {group: Counter(details) for group, details in protocol['counts'].items()}
    results = []
    for case, output in zip(branches, raw, strict=True):
        key, ids = case['id'], output['generated']
        expected = origins[key]
        if not ids or key != output['id'] or output['input_sha256'] != expected['input']:
            raise ValueError('補答並未使用實際問句所產生的輸入。')
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        passed = ids[-1] == tokenizer.eos_token_id and study.outcome(case, text)
        counts[expected['group']].update(correct_full_chain=passed)
        results.append({'id': key, 'answer': text, 'correct': passed})
    save(folder / 'results.json', {'scores': counts, 'answers': results, 'receipt': digest(receipt) if receipt else None})
    print(arm, {group: dict(details) for group, details in counts.items()}, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('prepare', 'run', 'score'))
    cli.add_argument('name')
    cli.add_argument('arm', choices=('starting', 'reloaded'))
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    run(local_folder(args.name), args.arm, args.attempt, args.phase)
