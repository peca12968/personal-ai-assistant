"""Train paired approval paraphrases and check literal deliveries separately."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import approval_wording_transfer_cases as fixtures, format_choice_pairs as formats
from scripts.learning import train_lookup_reason as previous
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora, evaluator = previous.read, previous.worker, previous.lora, previous.evaluator
RATE = 0.000006


def build(reference):
    source, earlier = previous.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, source)
    legacy = earlier['evaluation']
    ready, cached = previous.verified_rows(reference, 'reload-1', source, legacy, checkpoint['weights'])
    report = read(reference / 'gate-scores.json')
    graded = read(reference / 'gate-graded.json')
    if (ready['checkpoint'] != digest(checkpoint) or report['receipts'] != [digest(ready)]
            or report['checkpoint'] != digest(checkpoint)
            or [row['id'] for row in graded] != [row['id'] for row in legacy]
            or [row['id'] for row in graded if row['old_correct'] and not row['new_correct']] != report['losses']):
        raise ValueError('前輪權重、原答或逐題退步紀錄不符。')
    lost = set(report['losses'])
    literal = [row['id'] for row in graded if row['id'] in lost and row['new'].startswith('{')
               and not row['old'].startswith('{')]
    if len(literal) != 4:
        raise ValueError('四道單值舊退步無法對應。')

    controls = [row for row in formats.cases() if row['mode'] == 'change' and row['stage'] in ('effective', 'approved')]
    replay = [row for row in earlier['train'] if row['id'].startswith('order-delivery-train/')
              and row['intent'] in ('pending-order', 'lookup-order', 'choose')]
    replay += [row for row in earlier['train'] if row['id'].startswith('two-field-authority-train/') and row['workflow'] < 4]
    replay += controls
    held = fixtures.cases(held=True)
    suite = {'train': fixtures.cases() + replay, 'anchors': earlier['anchors'], 'evaluation': held + legacy}
    worker.trainer.approvals.check_split(suite)
    early = [row['id'] for row in suite['evaluation'] if row['id'] in lost or row['id'].startswith((
        fixtures.FRESH, previous.fixtures.FRESH, 'format-choice-holdout/lookup-authority/'))
        or row.get('timing_mode', row.get('mode')) == 'original']
    if len(held) != 84 or len(legacy) != 816 or len(controls) != 32 or len(early) < len(held) + 144:
        raise ValueError('新工作、早期驗收或格式對照題數不符。')
    plan = {key: source[key] for key in ('model', 'personal_teacher', 'trainer')}
    plan.update(reference=reference.name, parent=digest(source), parent_receipt=digest(ready),
                parent_report=digest(report), parent_graded=digest(graded), previous_losses=literal,
                starting_adapter={'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                                  'files': checkpoint['files']}, gate=early,
                recipe={**source['recipe'], 'steps': len(suite['train']), 'rate': RATE},
                suite=digest(suite), cached=digest(cached), sources={path.name: file_hash(path) for path in (
                    Path(__file__), Path(fixtures.__file__), Path(formats.__file__), Path(worker.__file__),
                    Path(worker.trainer.__file__), Path(evaluator.__file__))})
    return plan, suite, cached


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference)
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = worker.trainer.approvals.prior.tokens
    longest = max(len(tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for row in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材連答案最多 {longest} 詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('cached-answers', cached)):
        save(folder / f'{name}.json', value)
    print(f"{len(suite['train'])} updates, max {longest} tokens, {len(plan['gate'])} early, "
          f"{len(suite['evaluation'])} full", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']))
    if rebuilt != plan or read(folder / 'suite.json') != suite or read(folder / 'cached-answers.json') != cached:
        raise ValueError('凍結教材、原答或驗收規約已變動。')
    if segment == 'all':
        return plan, suite
    gate = set(plan['gate'])
    if segment == 'fresh':
        rows = [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]
    elif segment in ('gate', 'tail'):
        rows = [row for row in suite['evaluation'] if (row['id'] in gate) == (segment == 'gate')]
    else:
        raise ValueError('不支援的驗收區段。')
    return plan, {**suite, 'evaluation': rows}


def labels(case, risks, gate):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        group = f"{case['state']}/{case['intent']}"
        return 'fresh', f'fresh/{group}', f"fresh/{group}/{case['format']}"
    tags = ('legacy', 'legacy/early' if key in gate else 'legacy/tail')
    if key in risks:
        tags += ('legacy/literal-regressions',)
    return *tags, *(f'prior/{tag}' for tag in previous.labels(case, (), gate))


def gate_rules(groups):
    conditions = ('ordinal-0', 'ordinal-1', 'ordinal-2', 'ordinal-3')
    return {
        'retains_previous_correct': groups['legacy']['lost'] == 0,
        'retains_new_baseline_correct': groups['fresh']['lost'] == 0,
        'recovers_four_literal_deliveries': groups['legacy/literal-regressions']['new'] == 4,
        **{f'meets_pending/{intent}': groups[f'fresh/pending/{intent}']['new'] >= 4
           for intent in (*conditions, 'original-order')},
        **{f'meets_active/{intent}': groups[f'fresh/active/{intent}']['new'] >= 5
           for intent in (*conditions, 'original-order')},
        **{f'lookup/{state}': groups[f'fresh/{state}/lookup-order']['new'] >= 5 for state in ('active', 'pending')},
        **{f'approval/{state}/{form}': groups[f'fresh/{state}/approval/{form}']['new'] >= 2
           for state in ('active', 'pending') for form in ('json', 'literal')},
    }


def score(folder, *, full=False):
    with (patch.object(evaluator, 'inputs', inputs), patch.object(evaluator, 'labels', labels),
          patch.object(evaluator, 'gate_rules', gate_rules)):
        report = evaluator.score(folder, full=full)
    for tag, counts in report['groups'].items():
        if tag == 'legacy/literal-regressions' or (tag.startswith('fresh/') and tag.count('/') == 2):
            print(tag, counts, flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score', 'tail-run', 'full-score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='lookup-reason-retention-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'fit':
        with patch.object(evaluator, 'inputs', inputs):
            evaluator.fit(folder)
    elif args.stage in ('score', 'full-score'):
        score(folder, full=args.stage == 'full-score')
    else:
        raw = worker.trainer.approvals.prior
        with patch.object(raw, 'save', evaluator.parent.recovery.save_with_retry):
            if args.stage == 'baseline':
                lora.run(folder, 'baseline', partial(inputs, segment='fresh'))
            elif args.stage == 'reload':
                worker.run(folder, 'reload', partial(inputs, segment='gate'), attempt=1)
            elif score(folder)['advance']:
                worker.run(folder, 'reload', partial(inputs, segment='tail'), attempt=2)
            else:
                raise ValueError('候選未通過措辭遷移及既有能力驗收。')
