"""Continue local weights on matched ordering and approval formats."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import format_choice_pairs, measure_presentation_context as context
from scripts.learning import original_order_delivery_cases as fixtures, train_original_presentation as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
prior_inputs = prior.inputs
RATE = 0.000006
LIMITS = {'pending-order': 6, 'lookup-order': 6, 'approval-json': 12, 'approval-literal': 12}


def build(reference, probe_folder):
    source, earlier = prior_inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, source)
    proof = read(reference / 'tail-report.json')
    report = read(reference / 'full-scores.json')
    gates = set(source['gate'])
    raw = []
    receipts = []
    for attempt in ('reload-1', 'reload-2'):
        receipt, rows = lora.result(reference, attempt, source)
        expected = [row['id'] for row in earlier['evaluation']
                    if (row['id'] in gates) == (attempt == 'reload-1')]
        if ([row['id'] for row in rows] != expected or receipt['weights'] != checkpoint['weights']
                or receipt['checkpoint'] != digest(checkpoint)):
            raise ValueError('既有驗收答案與接續起始權重不符。')
        raw.extend(rows)
        receipts.append(digest(receipt))
    losses = report['losses']
    if (proof['full'] != digest(report) or report['receipts'] != receipts
            or report['checkpoint'] != digest(checkpoint) or len(raw) != 1222 or len(losses) != 2):
        raise ValueError('上一輪完整驗收或兩道格式退步無法核對。')

    probes = context.holdout()
    spec = read(probe_folder / 'continued' / 'plan.json')
    loaded, before = lora.result(probe_folder / 'continued', 'baseline', spec)
    probe_report = read(probe_folder / 'scores.json')
    if (proof['context'] != digest(probe_report) or probe_report['receipts']['continued'] != digest(loaded)
            or spec['study'] != digest(source) or spec['checkpoint'] != digest(checkpoint)
            or spec['suite'] != digest(probes) or spec['source'] != file_hash(Path(context.__file__))
            or loaded['weights'] != checkpoint['weights'] or [row['id'] for row in before] !=
            [row['id'] for row in probes['evaluation']] or read(probe_folder / 'continued' / 'suite.json') != probes):
        raise ValueError('前次反序干擾的答案或權重無法核對。')
    raw.extend(before)

    replay = [row for row in earlier['train'] if not row['id'].startswith('original-action-train/')]
    replay += [row for row in format_choice_pairs.cases() if row['stage'] == 'approved']
    fresh, held = fixtures.cases(), fixtures.cases(held=True)
    train = fresh + replay
    evaluation = earlier['evaluation'] + probes['evaluation'] + held
    suite = {'train': train, 'anchors': earlier['anchors'], 'evaluation': evaluation}
    worker.trainer.approvals.check_split(suite)
    gate = [row['id'] for row in evaluation if row['id'] in gates or row['id'] in losses
            or row.get('context') or row['id'].startswith(fixtures.FRESH)
            or (row['id'].startswith(('format-change/', 'format-choice-holdout/'))
                and row.get('stage') in ('pending-choice', 'approved', 'change')
                and row['expected'].startswith('{'))]
    if (len(fresh), len(replay), len(held), len(evaluation), len(raw)) != (64, 224, 64, 1318, 1254):
        raise ValueError('新例、重播或前次原答數量與固定工作不符。')
    plan = {key: source[key] for key in ('model', 'personal_teacher', 'trainer')}
    plan.update(reference=reference.name, probe=probe_folder.name, reference_proof=digest(proof),
                starting_adapter={'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                                  'files': checkpoint['files']},
                recipe={**source['recipe'], 'steps': len(train), 'rate': RATE},
                gate=gate, previous_losses=losses, minimum=LIMITS, cached=digest(raw), suite=digest(suite),
                sources={path.name: file_hash(path) for path in (
                    Path(__file__), Path(fixtures.__file__), Path(format_choice_pairs.__file__),
                    Path(worker.__file__), Path(worker.trainer.__file__))})
    return plan, suite, raw


def prepare(folder, reference, probe_folder):
    from transformers import AutoTokenizer

    plan, suite, raw = build(reference, probe_folder)
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    longest = max(len(encode(tok, case)) + len(tok.encode(case['expected'], add_special_tokens=False)) + 1
                  for case in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材與答案最長 {longest} 詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('cached-answers', raw)):
        save(folder / f'{name}.json', value)
    print(f"{len(suite['train'])} updates, max {longest} tokens, "
          f"{len(plan['gate'])} early, {len(suite['evaluation'])} full", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, raw = build(local_folder(plan['reference']), local_folder(plan['probe']))
    if plan != rebuilt or suite != read(folder / 'suite.json') or raw != read(folder / 'cached-answers.json'):
        raise ValueError('固定的教材、早期規約或既有原答已變更。')
    gate = set(plan['gate'])
    if segment == 'fresh':
        rows = [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]
    elif segment in ('gate', 'tail'):
        rows = [row for row in suite['evaluation'] if (row['id'] in gate) == (segment == 'gate')]
    else:
        return plan, suite
    return plan, {**suite, 'evaluation': rows}


def labels(case, risks, gate):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        intent = case['intent']
        return ('fresh', f'fresh/{intent}')
    tags = ['legacy', 'legacy/early' if key in gate else 'legacy/tail']
    if key in risks:
        tags.append('legacy/repaired-json')
    if case.get('context'):
        tags.append('legacy/context-probe')
        if case['context'] == 'reverse-lookup' and case['intent'] == 'values':
            tags.append('legacy/reverse-pending-order')
    return tags


def gate_rules(groups):
    return {
        'retains_legacy': groups['legacy']['lost'] == 0,
        'retains_new_baseline_correct': groups['fresh']['lost'] == 0,
        'repairs_both_json_deliveries': groups['legacy/repaired-json']['new'] == 2,
        'improves_order_despite_reverse_lookup': groups['legacy/reverse-pending-order']['gained'] > 0,
        **{f'meets_{intent}': groups[f'fresh/{intent}']['new'] >= minimum for intent, minimum in LIMITS.items()},
    }


def score(folder, *, full=False):
    with (patch.object(prior, 'inputs', inputs), patch.object(prior, 'labels', labels),
          patch.object(prior, 'gate_rules', gate_rules)):
        prior.score(folder, full=full)
    report = read(folder / f"{'full' if full else 'gate'}-scores.json")
    groups = report['groups']
    for tag in ('legacy/repaired-json', 'legacy/context-probe', 'legacy/reverse-pending-order',
                *(f'fresh/{name}' for name in LIMITS), 'fresh/reask', 'fresh/choose', 'legacy/tail'):
        if tag in groups:
            print(tag, groups[tag], flush=True)
    return report


def run_stage(folder, stage):
    evaluator = worker.trainer.approvals.prior
    with patch.object(evaluator, 'save', prior.parent.recovery.save_with_retry):
        if stage == 'baseline':
            lora.run(folder, 'baseline', partial(inputs, segment='fresh'))
        elif stage == 'gate-run':
            worker.run(folder, 'reload', partial(inputs, segment='gate'), attempt=1)
        elif score(folder)['advance']:
            worker.run(folder, 'reload', partial(inputs, segment='tail'), attempt=2)
        else:
            raise ValueError('候選尚未通過順序與核准格式的早期保留驗收。')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'gate-run', 'gate-score', 'full-run', 'full-score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='original-presentation-20261125')
    cli.add_argument('--probe', default='presentation-context-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference), local_folder(args.probe))
    elif args.stage in ('baseline', 'gate-run', 'full-run'):
        run_stage(folder, args.stage)
    elif args.stage == 'fit':
        with patch.object(prior, 'inputs', inputs):
            prior.fit(folder)
    else:
        score(folder, full=args.stage == 'full-score')
