"""Measure an equal LoRA delta blend and an explicit read-only reminder."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import train_handoff_intent as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, lora = study.read, study.lora
verified = study.previous.previous.previous.verified_rows
grade = study.previous.previous.previous.wording.grade
STAGES = ('blend', 'read-only')
READ_ONLY = '只查原文。'


def sources(reference):
    parent, suite = study.inputs(reference)
    _, fresh = study.inputs(reference, 'fresh')
    checkpoint = study.worker.verified_checkpoint(reference, parent)
    latest, latest_rows = verified(reference, 'reload-1', parent, suite['evaluation'], checkpoint['weights'])
    earlier, fresh_rows = verified(reference, 'baseline', parent, fresh['evaluation'], parent['starting_adapter']['weights'])
    old = read(reference / 'cached-answers.json') + fresh_rows
    if (latest['checkpoint'] != digest(checkpoint) or len(old) != 475 or
            {row['id'] for row in old} != {row['id'] for row in suite['evaluation']}):
        raise ValueError('兩個來源權重的逐題原答不符。')
    before = parent['starting_adapter']
    after = {'path': str(reference / 'candidate'), 'weights': checkpoint['weights'], 'files': checkpoint['files']}
    common = {'model': parent['model'], 'reference': reference.name, 'parent': digest(parent),
              'sources': [before, after], 'receipts': [digest(earlier), digest(latest)],
              'checkpoint': digest(checkpoint), 'script': file_hash(Path(__file__))}
    return common, suite['evaluation'], old, latest_rows


def blend_tensors(before, after, rank):
    import torch

    if not before or before.keys() != after.keys():
        raise ValueError('兩份權重必須套用相同的 LoRA 層。')
    result = {}
    for key, left in before.items():
        right = after[key]
        if (left.ndim != 2 or left.shape != right.shape or left.dtype != right.dtype
                or left.dtype != torch.float32 or not left.isfinite().all() or not right.isfinite().all()):
            raise ValueError(f'LoRA 張量不相容：{key}')
        if key.endswith('.lora_A.weight') and key.replace('.lora_A.weight', '.lora_B.weight') in before:
            axis = 0
        elif key.endswith('.lora_B.weight') and key.replace('.lora_B.weight', '.lora_A.weight') in before:
            axis = 1
        else:
            raise ValueError(f'LoRA 權重缺少對應矩陣：{key}')
        if left.shape[axis] != rank:
            raise ValueError(f'LoRA 實際秩與規約不符：{key}')
        result[key] = torch.cat((left, right), dim=axis).contiguous()
    return result


def build_adapter(destination, parents):
    from safetensors.torch import load_file, save_file

    configs, weights = [], []
    for adapter in parents:
        path = Path(adapter['path'])
        if study.worker.files(path) != adapter['files']:
            raise ValueError('已驗證的來源適配器檔案已變動。')
        config = read(path / 'adapter_config.json')
        configs.append({**config, 'target_modules': sorted(config['target_modules'])})
        weights.append(load_file(str(path / 'adapter_model.safetensors'), device='cpu'))
    config, other = configs
    if (config != other or config['peft_type'] != 'LORA' or config.get('rank_pattern') or config.get('alpha_pattern')
            or config.get('use_rslora') or config.get('use_dora') or config.get('bias') != 'none'
            or config.get('modules_to_save') or type(config.get('r')) is not int or config['r'] < 1):
        raise ValueError('此對照需使用相同規約且使用標準 alpha/r 的 LoRA。')
    mixed = blend_tensors(*weights, config['r'])
    destination.mkdir(exist_ok=False)
    save(destination / 'adapter_config.json', {**config, 'r': config['r'] * 2})
    save_file(mixed, str(destination / 'adapter_model.safetensors'), metadata={'format': 'pt'})
    checksum = sha256()
    for name, tensor in sorted(mixed.items()):
        checksum.update(name.encode('utf8'))
        checksum.update(str(tuple(tensor.shape)).encode('ascii'))
        checksum.update(tensor.numpy().tobytes())
    return {'path': str(destination), 'files': study.worker.files(destination), 'weights': checksum.hexdigest()}


def readonly_cases(cases):
    chosen = [row for row in cases if (row['id'].startswith('format-choice-holdout/approval-wording-transfer/')
                                      and row['intent'] == 'lookup-order') or (
        row['id'].startswith(study.fixtures.FRESH) and row['state'] == 'pending' and row['mode'] == 'read-short')]
    if len(chosen) != 18:
        raise ValueError('需有 12 道舊查閱與六道新待核准查閱可配對。')
    return [{**row, 'id': row['id'] + '/read-only', 'parent_id': row['id'],
             'messages': [*row['messages'][:-1], {'role': 'user', 'content': READ_ONLY + row['messages'][-1]['content']}]}
            for row in chosen]


def prepare(folder, reference):
    common, cases, _, _ = sources(reference)
    read_only = readonly_cases(cases)
    folder.mkdir(parents=True, exist_ok=False)
    adapter = build_adapter(folder / 'half-delta', common['sources'])
    for name, selected, rows in (('blend', adapter, cases), ('read-only', common['sources'][1], read_only)):
        path = folder / name
        path.mkdir()
        suite = {'evaluation': rows}
        save(path / 'plan.json', {**common, 'starting_adapter': selected, 'suite': digest(suite)})
        save(path / 'suite.json', suite)
        print(f'{name}: frozen {len(rows)} cases', flush=True)


def inputs(folder):
    plan = read(folder / 'plan.json')
    common, cases, _, _ = sources(local_folder(plan['reference']))
    rows = cases if folder.name == 'blend' else readonly_cases(cases)
    suite = {'evaluation': rows}
    adapter = plan['starting_adapter']
    path = folder.parent / 'half-delta' if folder.name == 'blend' else Path(common['sources'][1]['path'])
    if (adapter['path'] != str(path) or study.worker.files(path) != adapter['files']
            or (folder.name == 'read-only' and adapter != common['sources'][1])
            or plan != {**common, 'starting_adapter': adapter, 'suite': digest(suite)}
            or read(folder / 'suite.json') != suite):
        raise ValueError('凍結的輸入、權重或證據已變動。')
    return plan, suite


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder / 'blend')
    read_plan, read_suite = inputs(folder / 'read-only')
    common, cases, previous, latest = sources(local_folder(plan['reference']))
    if common['parent'] != read_plan['parent']:
        raise ValueError('應使用同一個含查閱對照的模型規約。')
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    previous_by_id = {row['id']: row for row in previous}
    old = list(grade(cases, [previous_by_id[row['id']] for row in cases], tokenizer))
    recent = list(grade(cases, latest, tokenizer))
    merge_receipt, answers = verified(folder / 'blend', 'baseline', plan, cases, plan['starting_adapter']['weights'])
    mixed = grade(cases, answers, tokenizer)
    affected, groups = [], defaultdict(Counter)
    for case, before, after, blended in zip(suite['evaluation'], old, recent, mixed, strict=True):
        best = before[1] or after[1]
        category = 'fresh' if case['id'].startswith(study.fixtures.FRESH) else 'legacy'
        for group in ('overall', category):
            groups[group].update(total=1, first=before[1], second=after[1], blended=blended[1],
                                 union=best, union_lost=best and not blended[1], rescued=blended[1] and not best)
        affected.append({'id': case['id'], 'before': before, 'after': after, 'mixed': blended})

    keyed = dict(zip((row['id'] for row in cases), recent, strict=True))
    changed = read_suite['evaluation']
    read_receipt, raw = verified(folder / 'read-only', 'baseline', read_plan, changed, read_plan['starting_adapter']['weights'])
    only_read, read_groups = [], defaultdict(Counter)
    for row, (answer, correct) in zip(changed, grade(changed, raw, tokenizer), strict=True):
        earlier, was_right = keyed[row['parent_id']]
        for group in ('overall', row['state'] if 'state' in row else 'legacy',
                      'fresh' if row['parent_id'].startswith(study.fixtures.FRESH) else 'legacy-lookup'):
            read_groups[group].update(total=1, original=was_right, explicit=correct,
                                      gained=correct and not was_right, lost=was_right and not correct)
        only_read.append({'id': row['id'], 'original': earlier, 'explicit': answer, 'correct': correct})
    save(folder / 'graded-blend.json', affected)
    save(folder / 'graded-read.json', only_read)
    save(folder / 'scores.json', {'blend': groups, 'read-only': read_groups, 'graded': [digest(affected), digest(only_read)],
                                  'receipts': [digest(merge_receipt), digest(read_receipt)]})
    for name, group in (('blend', groups), ('read-only', read_groups)):
        for tag, values in group.items():
            print(name, tag, dict(values), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', *STAGES, 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='handoff-intent-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        score(folder)
    else:
        raw = study.worker.trainer.approvals.prior
        with patch.object(raw, 'save', study.evaluator.parent.recovery.save_with_retry):
            lora.run(folder / args.stage, 'baseline', inputs)
