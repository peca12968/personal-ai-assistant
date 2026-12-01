"""Train the latest delivery format to survive intervening work turns."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import approval_retention_cases as fixtures, measure_approval_timing as timing
from scripts.learning import original_action_cases, train_original_order_delivery as order
from scripts.learning import train_original_presentation as evaluator
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = evaluator.read, evaluator.worker, evaluator.lora
RATE = 0.000005
FORMAT_FLOOR = 6


def build(reference, timing_folder):
    preceding, earlier = order.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, preceding)
    receipt, previous_early = lora.result(reference, 'reload-1', preceding)
    prior_report = read(reference / 'gate-scores.json')
    early_ids = set(preceding['gate'])
    if ([row['id'] for row in previous_early] != preceding['gate'] or receipt['weights'] != checkpoint['weights']
            or prior_report['checkpoint'] != digest(checkpoint) or prior_report['receipts'] != [digest(receipt)]):
        raise ValueError('既有早期原答與接續權重不符。')
    prior_tail = [answer for answer in read(reference / 'cached-answers.json') if answer['id'] not in early_ids]
    if {row['id'] for row in prior_tail} != {row['id'] for row in earlier['evaluation'] if row['id'] not in early_ids}:
        raise ValueError('尾段對照缺少前次起始權重的原答。')

    spec = read(timing_folder / 'plan.json')
    timing_suite = timing.holdout()
    observed, raw_timing = lora.result(timing_folder, 'baseline', spec)
    variants = read(timing_folder / 'scores.json')
    if (spec['study'] != digest(preceding) or spec['checkpoint'] != digest(checkpoint)
            or spec['source'] != file_hash(Path(timing.__file__)) or spec['suite'] != digest(timing_suite)
            or read(timing_folder / 'suite.json') != timing_suite
            or observed['weights'] != checkpoint['weights'] or variants['receipt'] != digest(observed)
            or [row['id'] for row in raw_timing] != [row['id'] for row in timing_suite['evaluation']]):
        raise ValueError('前次時序對照的輸入、實際載入或原答無法核對。')

    existing = {row['id']: row for row in earlier['evaluation']}
    cached = {row['id']: row for row in previous_early + prior_tail}
    extra_timing = []
    for row, answer in zip(timing_suite['evaluation'], raw_timing, strict=True):
        if row['mode'] != 'original':
            extra_timing.append(row)
            cached[row['id']] = answer
            early_ids.add(row['id'])
            continue
        key = row['source_id']
        prior = existing[key]
        replayed = {**answer, 'id': key}
        if (row['messages'] != prior['messages'] or row['expected'] != prior['expected']
                or (key in early_ids and cached[key] != replayed)):
            raise ValueError('相同原問法的題目或前次原答不符。')
        existing[key] = {**prior, 'timing_mode': row['mode'], 'timing_delivery': row['delivery']}
        cached[key] = replayed
        early_ids.add(key)

    new, held = fixtures.cases(), fixtures.cases(held=True)
    replay = [row for row in earlier['train'] if row['id'].startswith(
        ('order-delivery-train/', 'original-action-replay/', 'two-field-authority-train/', 'scoped-choice-train/'))
        or (row['id'].startswith('original-presentation-train/') and row['intent'] == 'question')]
    replay += [row for row in original_action_cases.cases() if row['variant'] == 'after-lookup']
    suites = {'train': new + replay, 'anchors': earlier['anchors'],
              'evaluation': list(existing.values()) + extra_timing + held}
    worker.trainer.approvals.check_split(suites)
    early_ids.update(row['id'] for row in held)
    early = [row['id'] for row in suites['evaluation'] if row['id'] in early_ids]
    cached = list(cached.values())
    if (len(new), len(replay), len(held), len(early), len(suites['evaluation']), len(cached)) != (
            64, 216, 64, 672, 1454, 1390):
        raise ValueError('教材或早期範圍與凍結規約不符。')
    plan = {key: preceding[key] for key in ('model', 'personal_teacher', 'trainer')}
    plan.update(reference=reference.name, timing=timing_folder.name, earlier=digest(preceding),
                earlier_receipt=digest(receipt), timing_report=digest(variants),
                starting_adapter={'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                                  'files': checkpoint['files']}, tail_control=preceding['starting_adapter']['weights'],
                recipe={**preceding['recipe'], 'steps': len(suites['train']), 'rate': RATE},
                gate=early, previous_losses=prior_report['losses'], minimum=FORMAT_FLOOR,
                cached=digest(cached), suite=digest(suites),
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(fixtures.__file__),
                         Path(original_action_cases.__file__), Path(worker.__file__),
                         Path(worker.trainer.__file__))})
    return plan, suites, cached


def prepare(folder, reference, timing_folder):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference, timing_folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    longest = max(len(tokens(tokenizer, row)) + len(tokenizer.encode(row['expected'], add_special_tokens=False)) + 1
                  for row in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材及預期原答最長 {longest} 詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for key, value in (('plan', plan), ('suite', suite), ('cached-answers', cached)):
        save(folder / f'{key}.json', value)
    print(f"{len(suite['train'])} updates, max {longest} tokens; "
          f"{len(plan['gate'])} early, {len(suite['evaluation'])} full", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']), local_folder(plan['timing']))
    if plan != rebuilt or read(folder / 'suite.json') != suite or read(folder / 'cached-answers.json') != cached:
        raise ValueError('訓練規約或原答內容已變更。')
    early = set(plan['gate'])
    if segment == 'fresh':
        rows = [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]
    elif segment in ('gate', 'tail'):
        rows = [row for row in suite['evaluation'] if (row['id'] in early) == (segment == 'gate')]
    else:
        return plan, suite
    return plan, {**suite, 'evaluation': rows}


def labels(case, risks, early):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        form, position = case['delivery'], case['position']
        tags = ('fresh', f'fresh/{form}', f'fresh/{form}/{position}')
        if form in ('json', 'literal') and form != case['original_form']:
            tags += ('fresh/changed',)
        return tags
    tags = ('legacy', 'legacy/continued' if key in early else 'legacy/common-tail')
    if key in risks:
        tags += ('legacy/previous-losses',)
    if key.startswith('format-choice-holdout/approval-timing/'):
        mode, form = case['mode'], case['delivery']
        tags += (f'legacy/timing/{mode}', f'legacy/timing/{mode}/{form}')
    elif 'timing_mode' in case:
        mode, form = case['timing_mode'], case['timing_delivery']
        tags += (f'legacy/timing/{mode}', f'legacy/timing/{mode}/{form}')
    return tags


def gate_rules(groups):
    return {
        'retains_previous_correct': groups['legacy']['lost'] == 0,
        'retains_fresh_correct': groups['fresh']['lost'] == 0,
        **{f'improves_separated_{form}': groups[f'legacy/timing/original/{form}']['gained'] > 0
           for form in ('json', 'literal')},
        **{f'meets_new_separated_{form}': groups[f'fresh/{form}/separated']['new'] >= FORMAT_FLOOR
           for form in ('json', 'literal')},
    }


def score(folder, *, full=False):
    with (patch.object(evaluator, 'inputs', inputs), patch.object(evaluator, 'labels', labels),
          patch.object(evaluator, 'gate_rules', gate_rules)):
        evaluator.score(folder, full=full)
    report = read(folder / f"{'full' if full else 'gate'}-scores.json")
    groups = report['groups']
    for tag in ('legacy/timing/original', 'legacy/timing/original/json', 'legacy/timing/original/literal',
                'legacy/timing/format-with-approval', 'fresh/changed', 'fresh/json/separated',
                'fresh/literal/separated', 'fresh/open-options', 'fresh/reask'):
        print(tag, groups[tag], flush=True)
    return report


def run_stage(folder, stage):
    model_evaluator = worker.trainer.approvals.prior
    with patch.object(model_evaluator, 'save', evaluator.parent.recovery.save_with_retry):
        if stage == 'baseline':
            lora.run(folder, 'baseline', partial(inputs, segment='fresh'))
        elif stage == 'gate-run':
            worker.run(folder, 'reload', partial(inputs, segment='gate'), attempt=1)
        elif score(folder)['advance']:
            worker.run(folder, 'reload', partial(inputs, segment='tail'), attempt=2)
        else:
            raise ValueError('候選未通過跨輪格式及既有能力的早期驗收。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'gate-run', 'gate-score', 'full-run', 'full-score'))
    parser.add_argument('name')
    parser.add_argument('--reference', default='original-order-delivery-20261125')
    parser.add_argument('--timing', default='approval-timing-20261125')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference), local_folder(args.timing))
    elif args.stage in ('baseline', 'gate-run', 'full-run'):
        run_stage(folder, args.stage)
    elif args.stage == 'fit':
        with patch.object(evaluator, 'inputs', inputs):
            evaluator.fit(folder)
    else:
        score(folder, full=args.stage == 'full-score')
