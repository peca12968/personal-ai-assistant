"""Train separate record authority, reference order, and latest-format decisions."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import handoff_authority_cases as fixtures, measure_handoff_decisions as probe
from scripts.learning import train_approval_wording_transfer as previous
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora, evaluator = previous.read, previous.worker, previous.lora, previous.evaluator
RATE = 0.0000045
PAIRED_FORMAT = ('format-change/2-0-literal/change', 'format-change/2-0-json/change')
ORDER_MODES = ('original-direct', 'original-after-lookup', 'lookup')
ORDINAL_MODES = ('ordinal', 'ordinal-explain')
FORMATS = ('literal-to-literal', 'literal-to-json', 'json-to-literal', 'json-to-json')


def build(reference, comparisons):
    source, initial = previous.inputs(reference)
    _, early = previous.inputs(reference, 'gate')
    checkpoint = worker.verified_checkpoint(reference, source)
    weights = checkpoint['weights']
    receipts, old = previous.previous.verified_rows(reference, 'reload-1', source, early['evaluation'], weights)
    if receipts['checkpoint'] != digest(checkpoint) or not set(PAIRED_FORMAT) <= set(source['gate']):
        raise ValueError('上一輪的獨立重載或兩種待交格式不符。')

    comparison_plan, comparison_suite = probe.inputs(comparisons / 'after')
    if (comparison_plan['checkpoint'] != digest(checkpoint) or comparison_plan['reload'] != digest(receipts)
            or comparison_plan['source_plan'] != digest(source)):
        raise ValueError('配對診斷與上一輪重載來源不同。')
    compared = comparison_suite['evaluation']
    comparison_receipt, comparison_raw = previous.previous.verified_rows(comparisons / 'after', 'baseline',
                                                                            comparison_plan, compared, weights)

    replay = [row for row in initial['train'] if row['id'].startswith(('format-choice-train/', 'two-field-authority-train/'))
              or (row['id'].startswith('approval-wording-transfer-train/') and row['intent'] in ('ordinal-2', 'ordinal-3'))]
    new, held = fixtures.cases(), fixtures.cases(held=True)
    if (len(new), len(replay), len(held), len(old), len(compared)) != (84, 74, 84, 259, 48):
        raise ValueError('教材、重播或凍結驗收數量不符。')
    evaluation = held + compared + early['evaluation']
    suite = {'train': new + replay, 'anchors': initial['anchors'], 'evaluation': evaluation}
    worker.trainer.approvals.check_split(suite)
    cached = comparison_raw + old
    plan = {key: source[key] for key in ('model', 'personal_teacher', 'trainer')}
    plan.update(reference=reference.name, comparisons=comparisons.name, parent=digest(source),
                parent_receipts=[digest(receipts), digest(comparison_receipt)],
                starting_adapter={'path': str(reference / 'candidate'), 'weights': weights, 'files': checkpoint['files']},
                recipe={**source['recipe'], 'steps': len(suite['train']), 'rate': RATE},
                gate=[row['id'] for row in evaluation], previous_losses=list(PAIRED_FORMAT),
                suite=digest(suite), cached=digest(cached), sources={path.name: file_hash(path) for path in (
                    Path(__file__), Path(fixtures.__file__), Path(worker.__file__), Path(worker.trainer.__file__),
                    Path(evaluator.__file__))})
    return plan, suite, cached


def prepare(folder, reference, comparisons):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference, comparisons)
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    enc = worker.trainer.approvals.prior.tokens
    longest = max(len(enc(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for row in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材連答案最多 {longest} 詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('cached-answers', cached)):
        save(folder / f'{name}.json', value)
    print(f"{len(suite['train'])} updates, max {longest} tokens, {len(plan['gate'])} evaluation cases", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']), local_folder(plan['comparisons']))
    if rebuilt != plan or read(folder / 'suite.json') != suite or read(folder / 'cached-answers.json') != cached:
        raise ValueError('固定教材、驗收或既有原答已變動。')
    if segment == 'fresh':
        return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]}
    return plan, suite


def labels(case, risks, gate):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        return 'fresh', f"fresh/{case['state']}/{case['mode']}"
    if key.startswith(probe.PREFIX):
        return 'legacy', 'legacy/decision-probe', f"legacy/probe/{case['family']}/{case['mode']}/{case['state']}"
    tags = ('legacy', 'legacy/previous-gate')
    if key in risks:
        tags += ('legacy/paired-formats',)
    return *tags, *(f'prior/{tag}' for tag in previous.labels(case, (), gate))


def gate_rules(groups):
    return {
        'retains_previous_correct': groups['legacy']['lost'] == 0,
        'retains_new_baseline_correct': groups['fresh']['lost'] == 0,
        'recovers_both_previous_formats': groups['legacy/paired-formats']['new'] == 2,
        **{f'pending/{mode}': groups[f'fresh/pending/{mode}']['new'] >= 4
           for mode in (*ORDER_MODES, *ORDINAL_MODES)},
        **{f'active/{mode}': groups[f'fresh/active/{mode}']['new'] >= 5
           for mode in (*ORDER_MODES, *ORDINAL_MODES)},
        **{f'format/{mode}': groups[f'fresh/pending/format-{mode}']['new'] >= 5 for mode in FORMATS},
    }


def score(folder):
    with (patch.object(evaluator, 'inputs', inputs), patch.object(evaluator, 'labels', labels),
          patch.object(evaluator, 'gate_rules', gate_rules)):
        report = evaluator.score(folder)
    for tag, counts in report['groups'].items():
        if tag in ('legacy/previous-gate', 'legacy/paired-formats', 'legacy/decision-probe') or tag.count('/') == 2 and tag.startswith('fresh/'):
            print(tag, counts, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='approval-wording-transfer-20261125')
    cli.add_argument('--comparisons', default='handoff-decisions-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference), local_folder(args.comparisons))
    elif args.stage == 'fit':
        with patch.object(evaluator, 'inputs', inputs):
            evaluator.fit(folder)
    elif args.stage == 'score':
        score(folder)
    else:
        raw = worker.trainer.approvals.prior
        with patch.object(raw, 'save', evaluator.parent.recovery.save_with_retry):
            if args.stage == 'baseline':
                lora.run(folder, 'baseline', partial(inputs, segment='fresh'))
            else:
                worker.run(folder, 'reload', inputs, attempt=1)
