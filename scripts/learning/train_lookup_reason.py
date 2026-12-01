"""Learn to explain unresolved approval without changing lookup or delivery authority."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import lookup_reason_cases as fixtures, measure_lookup_authority as authority
from scripts.learning import measure_lookup_wording as wording, train_approval_retention as previous
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora, evaluator = previous.read, previous.worker, previous.lora, previous.evaluator
RATE = 0.000009
MINIMUM = {'active/original-order': 6, 'pending/original-order': 6, 'pending/ordinal': 6,
           'active/ordinal': 7, 'active/lookup-order': 7, 'pending/lookup-order': 7,
           'active/approval': 7, 'pending/approval': 7}


def verified_rows(folder, stage, plan, cases, weights):
    receipt, rows = lora.result(folder, stage, plan)
    if receipt['weights'] != weights or [row['id'] for row in rows] != [case['id'] for case in cases]:
        raise ValueError('既有原答的權重或題序不符。')
    return receipt, rows


def build(reference, authority_folder, wording_folder):
    source, earlier = (read(reference / f'{name}.json') for name in ('plan', 'suite'))
    if source['suite'] != digest(earlier):
        raise ValueError('前次使用的保留題已變動。')
    checkpoint = worker.verified_checkpoint(reference, source)
    weights = checkpoint['weights']
    selection = {'path': str(reference / 'candidate'), 'weights': weights, 'files': checkpoint['files']}
    gate = set(source['gate'])
    legacy = [row for row in earlier['evaluation'] if row['id'] in gate]
    reload, original = verified_rows(reference, 'reload-1', source, legacy, weights)
    if reload['checkpoint'] != digest(checkpoint) or [row['id'] for row in legacy] != source['gate']:
        raise ValueError('既有重載未對應原始保存點與凍結題目。')

    authority_suite = authority.holdout()
    authority_plan = read(authority_folder / 'continued' / 'plan.json')
    if (authority_plan['checkpoint'] != digest(checkpoint) or authority_plan['study'] != digest(source)
            or authority_plan['reload'] != digest(reload) or authority_plan['starting_adapter'] != selection
            or authority_plan['model'] != source['model'] or authority_plan['suite'] != digest(authority_suite)
            or authority_plan['source'] != file_hash(Path(authority.__file__))
            or read(authority_folder / 'continued' / 'suite.json') != authority_suite):
        raise ValueError('前次查閱順序對照無法核對。')
    authority_cases = authority_suite['evaluation']
    authority_receipt, authority_raw = verified_rows(authority_folder / 'continued', 'baseline',
                                                     authority_plan, authority_cases, weights)

    wording_suite = {'evaluation': [after for _, after in wording.pairs(authority_suite)]}
    wording_plan = read(wording_folder / 'plan.json')
    if (wording_plan['previous'] != digest(authority_plan) or wording_plan['model'] != source['model']
            or wording_plan['previous_receipt'] != digest(authority_receipt)
            or wording_plan['starting_adapter'] != selection or wording_plan['suite'] != digest(wording_suite)
            or wording_plan['source'] != file_hash(Path(wording.__file__))
            or read(wording_folder / 'suite.json') != wording_suite):
        raise ValueError('前次措辭對照的輸入、權重或原答已變動。')
    wording_cases = wording_suite['evaluation']
    wording_receipt, wording_raw = verified_rows(wording_folder, 'baseline', wording_plan, wording_cases, weights)

    replay = [row for row in earlier['train'] if row['id'].startswith('approval-retention-train/')
              or (row['id'].startswith('order-delivery-train/') and row['intent'] in
                  ('pending-order', 'lookup-order', 'reask', 'choose'))]
    replay += [row for row in earlier['train'] if row['id'].startswith('two-field-authority-train/')][::2]
    train, held = fixtures.cases(), fixtures.cases(held=True)
    if (len(train), len(replay), len(held), len(legacy), len(authority_cases), len(wording_cases)) != (64, 120, 64, 672, 48, 32):
        raise ValueError('教材、重播與驗收題數須符合凍結規約。')
    suite = {'train': train + replay, 'anchors': earlier['anchors'],
             'evaluation': held + authority_cases + wording_cases + legacy}
    worker.trainer.approvals.check_split(suite)
    cached = authority_raw + wording_raw + original
    plan = {key: source[key] for key in ('model', 'personal_teacher', 'trainer')}
    plan.update(reference=reference.name, authority=authority_folder.name, wording=wording_folder.name,
                parent=digest(source), parent_receipts=[digest(r) for r in (reload, authority_receipt, wording_receipt)],
                starting_adapter=selection, recipe={**source['recipe'], 'steps': len(suite['train']), 'rate': RATE},
                minimum=MINIMUM, gate=[row['id'] for row in suite['evaluation']], previous_losses=[],
                cached=digest(cached), suite=digest(suite), sources={path.name: file_hash(path) for path in (
                    Path(__file__), Path(fixtures.__file__), Path(worker.__file__), Path(worker.trainer.__file__),
                    Path(evaluator.__file__))})
    return plan, suite, cached


def prepare(folder, reference, authority_folder, wording_folder):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference, authority_folder, wording_folder)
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
    print(f"{len(suite['train'])} updates, max {longest} tokens, {len(plan['gate'])} evaluation cases", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(*(local_folder(plan[key]) for key in ('reference', 'authority', 'wording')))
    if rebuilt != plan or read(folder / 'suite.json') != suite or read(folder / 'cached-answers.json') != cached:
        raise ValueError('凍結教材、驗收或原答已變動。')
    if segment == 'fresh':
        suite = {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]}
    return plan, suite


def labels(case, _risks, gate):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        group = f"{case['state']}/{case['intent']}"
        return 'fresh', f'fresh/{group}', f"fresh/{group}/{case['format']}"
    if key.startswith('format-choice-holdout/lookup-authority/'):
        kind = 'explicit' if key.endswith('/explicit') else 'original'
        return 'legacy', 'legacy/lookup-probe', f"legacy/{kind}/{case['state']}/{case['intent']}"
    return 'legacy', 'legacy/prior-suite', *(f'prior/{tag}' for tag in previous.labels(case, (), gate))


def gate_rules(groups):
    return {
        'retains_previous_correct': groups['legacy']['lost'] == 0,
        'retains_new_baseline_correct': groups['fresh']['lost'] == 0,
        **{f'improves_{group}': groups[f'fresh/{group}']['gained'] > 0 and any(
            groups[f'legacy/{kind}/{group}']['gained'] > 0 for kind in ('original', 'explicit'))
           for group in ('active/original-order', 'pending/ordinal')},
        **{f'meets_{group}': groups[f'fresh/{group}']['new'] >= minimum for group, minimum in MINIMUM.items()},
    }


def score(folder):
    with (patch.object(evaluator, 'inputs', inputs), patch.object(evaluator, 'labels', labels),
          patch.object(evaluator, 'gate_rules', gate_rules)):
        report = evaluator.score(folder)
    for tag, counts in report['groups'].items():
        if (tag in ('legacy/prior-suite', 'legacy/lookup-probe') or tag.startswith(('legacy/original/', 'legacy/explicit/'))
                or (tag.startswith('fresh/') and tag.count('/') == 2)):
            print(tag, counts, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='approval-retention-20261125')
    cli.add_argument('--authority', default='lookup-authority-20261125')
    cli.add_argument('--wording', default='lookup-wording-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, *(local_folder(getattr(args, field)) for field in ('reference', 'authority', 'wording')))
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
