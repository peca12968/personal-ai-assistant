"""Train paired selection and re-listing requests, with an early retention gate."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import measure_ordinal_delivery as probe, ordinal_intent_pairs as fixtures, train_format_choice as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = prior.read, prior.worker, prior.lora
ORDINALS = 'ordinal-delivery-20261125'
RETAINED = ('new/two-field-authority', 'new/retention-other', 'earlier/fresh-retention/personal')
RATE = 0.000015


def gate_labels(case):
    if case['id'].startswith(fixtures.FRESH):
        return ('fresh', f"fresh/{case['intent']}", f"fresh/{case['variant']}")
    if case.get('wording') == 'bare-ordinal':
        return ('retained', 'retained/bare-ordinal')
    if case.get('group') in RETAINED:
        return ('retained', case['group'])
    if case['id'].startswith(prior.FRESH) and case.get('stage') == 'effective' and 'wording' not in case:
        return ('previous-difficult-ordinal',)
    return ()


def build(reference):
    parent, base = prior.inputs(reference)
    control, last = lora.result(reference, 'baseline', parent)
    source = parent['starting_adapter']
    cached = read(reference / 'cached-answers.json') + last
    if control['weights'] != source['weights'] or len(cached) != len(base['evaluation']):
        raise ValueError('先前候選實驗的起始原答不符。')
    origin = local_folder(parent['reference'])
    earlier = read(origin / 'suite.json')
    earlier_plan = read(origin / 'plan.json')
    if digest(earlier) != earlier_plan['suite'] or earlier_plan['starting_adapter'] != source:
        raise ValueError('兩欄效力的重播來源不符。')
    probe_folder = local_folder(ORDINALS) / 'starting'
    ordinal_plan, ordinal_suite = probe.inputs(probe_folder)
    receipt, expanded = lora.result(probe_folder, 'baseline', ordinal_plan)
    if (ordinal_plan['study'] != digest(parent) or receipt['weights'] != source['weights']
            or len(expanded) != len(ordinal_suite['evaluation'])):
        raise ValueError('選答診斷的起始權重或題目不符。')
    train = fixtures.cases()
    replay = [row for row in base['train'] if not row['id'].startswith('format-choice-train/')]
    replay += [row for row in earlier['train'] if row['id'].startswith('two-field-authority-train/')]
    if len(train) != 48 or len(replay) != 144:
        raise ValueError('訓練需 48 道配對題和 144 道重播題。')
    suite = {'train': train + replay, 'anchors': base['anchors'],
             'evaluation': base['evaluation'] + ordinal_suite['evaluation'] + fixtures.cases(held=True)}
    worker.trainer.approvals.check_split(suite)
    gate = [row['id'] for row in suite['evaluation'] if gate_labels(row)]
    if len(gate) != 168:
        raise ValueError(f'早期驗收需有 168 道，實際為 {len(gate)} 道。')
    raw = cached + expanded
    plan = {key: parent[key] for key in ('model', 'personal_teacher', 'starting_adapter', 'trainer')}
    plan.update(reference=reference.name, recipe={**parent['recipe'], 'rate': RATE}, suite=digest(suite),
                cached_answers=digest(raw), gate=gate, parent=digest(parent), old_probe=digest(receipt),
                sources={path.name: file_hash(path) for path in (
                    Path(__file__), Path(fixtures.__file__), Path(worker.__file__), Path(worker.trainer.__file__))})
    return plan, suite, raw


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']))
    if plan != rebuilt or suite != read(folder / 'suite.json') or cached != read(folder / 'cached-answers.json'):
        raise ValueError('凍結驗收輸入或原答已變更。')
    return plan, suite


def fresh_inputs(folder):
    plan, suite = inputs(folder)
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]}


def gate_inputs(folder):
    plan, suite = inputs(folder)
    ids = set(plan['gate'])
    return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'] in ids]}


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference)
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    longest = max(len(encode(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for row in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材加原答最長 {longest} 個詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('cached-answers', cached)):
        save(folder / f'{name}.json', data)
    print(f"{len(suite['train'])} updates, {len(plan['gate'])} gate cases, {len(suite['evaluation'])} overall, longest {longest}", flush=True)


def fit(folder):
    original = worker.trainer.fit

    def configured(model, tokenizer, suite, dest, admitted, plan):
        with patch.object(worker.trainer, 'RECIPE', plan['recipe']):
            original(model, tokenizer, suite, dest, admitted, plan)

    with patch.object(worker.trainer, 'fit', configured):
        worker.run(folder, 'fit', inputs)


def score(folder, *, full=False):
    from transformers import AutoTokenizer

    plan, suite = (inputs if full else gate_inputs)(folder)
    control, recent = lora.result(folder, 'baseline', plan)
    marker = worker.verified_checkpoint(folder, plan)
    receipt, current = lora.result(folder, 'reload-2' if full else 'reload-1', plan)
    if (control['weights'] != plan['starting_adapter']['weights'] or receipt['weights'] != marker['weights']
            or receipt['checkpoint'] != digest(marker)):
        raise ValueError('比較原答的權重或重載證據不符。')
    raw = read(folder / 'cached-answers.json') + recent
    by_id = {row['id']: row for row in raw}
    if len(by_id) != len(raw):
        raise ValueError('基線題目重複。')
    cases = suite['evaluation']
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    tokens = [digest(encode(tok, row)) for row in cases]
    before = prior.evaluate_rows(cases, [by_id[row['id']] for row in cases], tokens, tok)
    after = prior.evaluate_rows(cases, current, tokens, tok)
    groups, graded, losses = defaultdict(Counter), [], []
    for case, (old_answer, old), (new_answer, new) in zip(cases, before, after, strict=True):
        labels = gate_labels(case)
        if full and not case['id'].startswith(fixtures.FRESH):
            labels = (*labels, *prior.labels(case))
        if old and not new:
            losses.append(case['id'])
        for label in dict.fromkeys(labels):
            groups[label].update(total=1, old=old, new=new, gained=new and not old, lost=old and not new)
        graded.append({'id': case['id'], 'old': old_answer, 'new': new_answer, 'old_correct': old, 'new_correct': new})
    rules = {
        'preserves_earlier_correct': groups['retained']['lost'] == 0,
        'improves_prefixed_relative_choices': groups['fresh/prefixed-relative']['gained'] > 0,
        'preserves_relisting': groups['fresh/relist']['lost'] == 0,
    }
    report = {'stage': 'full' if full else 'gate', 'checkpoint': digest(marker), 'reload': digest(receipt),
              'rules': rules, 'advance': all(rules.values()), 'groups': groups, 'losses': losses}
    save(folder / ('full-scores.json' if full else 'gate-scores.json'), report)
    save(folder / ('full-graded.json' if full else 'gate-graded.json'), graded)
    print(report['stage'], rules, 'advance', report['advance'], flush=True)
    for label in (*RETAINED, 'retained/bare-ordinal', 'previous-difficult-ordinal', 'fresh', 'fresh/choose',
                  'fresh/prefixed-relative', 'fresh/relist'):
        print(label, dict(groups[label]), flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'gate-run', 'gate-score', 'full-run', 'full-score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='format-choice-context-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'baseline':
        lora.run(folder, 'baseline', fresh_inputs)
    elif args.stage == 'fit':
        fit(folder)
    elif args.stage == 'gate-run':
        worker.run(folder, 'reload', gate_inputs, attempt=1)
    elif args.stage == 'full-run':
        if not score(folder)['advance']:
            raise ValueError('候選尚未通過早期能力保留，完整驗收未啟動。')
        worker.run(folder, 'reload', inputs, attempt=2)
    else:
        score(folder, full=args.stage == 'full-score')
