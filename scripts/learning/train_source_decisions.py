"""Compare matched LoRA training with and without explicit source supervision."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import source_decision_cases as cases
from scripts.learning import train_approval_corrections as approvals
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


ARMS = ('value', 'source')


def freeze(folder, reference, late_path):
    reference_plan, original = approvals.inputs(reference)
    learned_models.validate(reference_plan['model'])
    late = approvals.read(late_path)
    old_tasks = [row for row in original['evaluation'] if 'retention' in row['group']]
    old_tasks += [row for row in original['evaluation'] if row['group'].startswith('known/')]
    old_tasks += [{**row, 'group': 'long-dialogue/' + row['group']} for row in late]
    validation = [cases.case(row, arm, 'unseen') for row in cases.fixtures(fresh=True) for arm in ARMS]
    # Keep both arms equally exposed to the previous real-role, answer-only task.
    common = []
    by_group = defaultdict(list)
    # The approval fixture's detailed group is stored in the last portion of its ID.
    for row in original['train']:
        _, _, choice, target, _, state = row['id'].split('/')[-1].split('-')
        by_group[state, choice == target].append(row)
    for key in sorted(by_group):
        common.extend(by_group[key][:20])
    if len(common) != 120:
        raise ValueError('控制與實驗組需有相同的 120 道回放題。')
    folder.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        suite = {'train': common + [cases.case(row, arm, 'new-train') for row in cases.fixtures()],
                 'anchors': original['anchors'], 'evaluation': validation + old_tasks}
        approvals.check_split(suite)
        arm_path = folder / arm
        arm_path.mkdir()
        save(arm_path / 'suite.json', suite)
        save(arm_path / 'plan.json', {'model': reference_plan['model'], 'suite_sha256': digest(suite),
                                     'previous_sha256': digest(reference_plan),
                                     'source_files': approvals.sources(), 'recipe': approvals.RECIPE})
    save(folder / 'comparison.json', {'reference': reference.name, 'reference_sha256': digest(reference_plan),
                                      'fixture_sha256': file_hash(Path(cases.__file__)),
                                      'collector_sha256': file_hash(Path(__file__)),
                                      'late_sha256': digest(late),
                                      'plans': {arm: digest(approvals.inputs(folder / arm)[0]) for arm in ARMS}})


def verify(folder):
    comparison = approvals.read(folder / 'comparison.json')
    if (comparison['fixture_sha256'] != file_hash(Path(cases.__file__))
            or comparison['collector_sha256'] != file_hash(Path(__file__))):
        raise ValueError('比較程式或來源題組變更。')
    existing, previous = approvals.inputs(local_folder(comparison['reference']))
    if comparison['reference_sha256'] != digest(existing):
        raise ValueError('原實驗的起始選擇變更。')
    data = {}
    for arm in ARMS:
        plan, suite = approvals.inputs(folder / arm)
        if digest(plan) != comparison['plans'][arm] or plan['model'] != existing['model']:
            raise ValueError('比較組的輸入、訓練設定或起始模型不符。')
        data[arm] = suite
    value, source = (data[arm] for arm in ARMS)
    if (value['evaluation'] != source['evaluation'] or value['anchors'] != source['anchors']
            or value['train'][:120] != source['train'][:120] or value['anchors'] != previous['anchors']):
        raise ValueError('共同訓練範例與驗收內容必須相同。')
    for row, value_case, source_case in zip(cases.fixtures(), value['train'][120:], source['train'][120:], strict=True):
        if (value_case != cases.case(row, 'value', 'new-train')
                or source_case != cases.case(row, 'source', 'new-train')
                or value_case['messages'][:-1] != source_case['messages'][:-1]):
            raise ValueError('訓練對照的情境不同。')
    return existing, value['evaluation']


def score(folder):
    from transformers import AutoTokenizer

    plan, evaluation = verify(folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    groups = {row['id']: row for row in cases.fixtures(fresh=True)}
    outputs = {}
    for arm in ARMS:
        approvals.score(folder / arm)
        outputs[arm] = {stage: approvals.read(folder / arm / f'{stage}-answers.json')
                        for stage in ('baseline', 'reload')}
    if outputs['source']['baseline'] != outputs['value']['baseline']:
        raise ValueError('兩組起始模型的生成結果不一致。')
    results = {}
    arms = {'baseline': outputs['value']['baseline'],
            'value': outputs['value']['reload'], 'source': outputs['source']['reload']}
    prior_correct = set()
    for arm, rows in arms.items():
        counts = defaultdict(Counter)
        for case, row in zip(evaluation, rows, strict=True):
            if case['id'] != row['id']:
                raise ValueError('答案與題號不符。')
            ids = row['generated']
            answer = tokenizer.decode(ids, skip_special_tokens=True).strip()
            ended = ids[-1] == tokenizer.eos_token_id
            ok = ended and answer == case['expected']
            identifier = case['id']
            if arm == 'baseline' and ok:
                prior_correct.add(identifier)
            keys = [case['group']]
            if identifier.startswith('unseen/'):
                _, mode, sub_id = identifier.split('/')
                keys.append('unseen/' + mode)
                if mode == 'source':
                    label, separator, value = answer.partition('|')
                    expected = groups[sub_id]
                    for suffix, correct in (('label', label == expected['source']),
                                            ('value', value == expected['value'])):
                        counts[f'unseen/source/{suffix}'].update(total=1, correct=ended and separator == '|' and correct)
                    if expected['equal_originals']:
                        keys.append('unseen/source/equal-values')
            for key in keys:
                counts[key].update(total=1, correct=ok, losses=identifier in prior_correct and not ok)
        results[arm] = counts
    save(folder / 'scores.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'verify', 'score', *approvals.STAGES))
    parser.add_argument('name')
    parser.add_argument('--reference')
    parser.add_argument('--late', type=Path)
    parser.add_argument('--arm', choices=ARMS)
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        if not args.reference or args.late is None:
            parser.error('prepare requires --reference and --late.')
        freeze(folder, local_folder(args.reference), args.late)
    elif args.stage == 'verify':
        _, evaluation = verify(folder)
        print(len(evaluation))
    elif args.stage == 'score':
        print(json.dumps(score(folder), ensure_ascii=False))
    else:
        if not args.arm:
            parser.error('A GPU stage requires --arm.')
        verify(folder)
        approvals.run(folder / args.arm, args.stage)
        verify(folder)
