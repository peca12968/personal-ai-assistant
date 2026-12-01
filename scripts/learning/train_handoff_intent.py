"""Train read-only, resume, and delivery intents on the same record history."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import handoff_intent_cases as fixtures, train_handoff_authority as previous
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora, evaluator = previous.read, previous.worker, previous.lora, previous.evaluator
RATE = 0.0000045


def build(reference):
    source, earlier = previous.inputs(reference)
    mark = worker.verified_checkpoint(reference, source)
    legacy = earlier['evaluation']
    receipt, cached = previous.previous.previous.verified_rows(reference, 'reload-1', source, legacy, mark['weights'])
    report = read(reference / 'gate-scores.json')
    identity = read(reference / 'gate-graded.json')
    losses = [row['id'] for row in identity if row['old_correct'] and not row['new_correct']]
    if (receipt['checkpoint'] != digest(mark) or report['checkpoint'] != digest(mark)
            or report['receipts'] != [digest(receipt)] or losses != report['losses']
            or [row['id'] for row in identity] != [row['id'] for row in legacy] or len(losses) != 4):
        raise ValueError('既有權重、逐題報告或四道退步無法核對。')
    keep = ('original-direct', 'lookup', 'ordinal-explain', 'format-literal-to-json')
    replay = [row for row in earlier['train'] if row['id'].startswith('format-choice-train/')
              or (row['id'].startswith('handoff-authority-train/') and row['mode'] in keep)]
    train, held = fixtures.cases(), fixtures.cases(held=True)
    if (len(train), len(replay), len(held), len(legacy)) != (84, 74, 84, 391):
        raise ValueError('教材、重播及保留題數量不符。')
    suite = {'train': train + replay, 'anchors': earlier['anchors'], 'evaluation': held + legacy}
    worker.trainer.approvals.check_split(suite)
    plan = {key: source[key] for key in ('model', 'personal_teacher', 'trainer')}
    plan.update(reference=reference.name, parent=digest(source), parent_receipt=digest(receipt),
                parent_report=digest(report), parent_graded=digest(identity), previous_losses=losses,
                starting_adapter={'path': str(reference / 'candidate'), 'weights': mark['weights'], 'files': mark['files']},
                recipe={**source['recipe'], 'steps': len(suite['train']), 'rate': RATE},
                gate=[row['id'] for row in suite['evaluation']], cached=digest(cached), suite=digest(suite),
                sources={path.name: file_hash(path) for path in (Path(__file__), Path(fixtures.__file__),
                        Path(worker.__file__), Path(worker.trainer.__file__), Path(evaluator.__file__))})
    return plan, suite, cached


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference)
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    longest = max(len(encode(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for row in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材連答案最多 {longest} 詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, value in (('plan', plan), ('suite', suite), ('cached-answers', cached)):
        save(folder / f'{name}.json', value)
    print(f"{len(suite['train'])} updates, max {longest} tokens, {len(plan['gate'])} evaluation cases", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']))
    if rebuilt != plan or read(folder / 'suite.json') != suite or read(folder / 'cached-answers.json') != cached:
        raise ValueError('凍結的對照、教材或原答不同。')
    if segment == 'fresh':
        return plan, {**suite, 'evaluation': [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]}
    return plan, suite


def labels(case, risks, gate):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        return 'fresh', f"fresh/{case['state']}/{case['mode']}", f"fresh/{case['mode']}/{case['form']}"
    detected = ('legacy', 'legacy/previous-cases')
    if key in risks:
        detected += ('legacy/previous-losses',)
    return *detected, *(f'prior/{tag}' for tag in previous.labels(case, (), gate))


def gate_rules(groups):
    return {
        'retains_previous_correct': groups['legacy']['lost'] == 0,
        'retains_new_baseline_correct': groups['fresh']['lost'] == 0,
        'recovers_four_previous_losses': groups['legacy/previous-losses']['new'] == 4,
        **{f'{state}/{mode}': groups[f'fresh/{state}/{mode}']['new'] >= (4 if state == 'pending' and mode in fixtures.RESUME else 5)
           for state in ('active', 'pending') for mode in (*fixtures.READ, *fixtures.RESUME, *fixtures.DELIVER)},
    }


def score(folder):
    with (patch.object(evaluator, 'inputs', inputs), patch.object(evaluator, 'labels', labels),
          patch.object(evaluator, 'gate_rules', gate_rules)):
        report = evaluator.score(folder)
    for tag, counts in report['groups'].items():
        if tag.startswith(('fresh/active/', 'fresh/pending/')):
            print(tag, counts, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'reload', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='handoff-authority-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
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
