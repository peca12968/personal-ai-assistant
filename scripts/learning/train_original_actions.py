"""Train matched original-document actions and audit previously correct replies."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import original_action_cases as fixtures, record_binding_cases as binding
from scripts.learning import resume_ordinal_validation as recovery, train_ordinal_intent as previous
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read, worker, lora = previous.read, previous.worker, previous.lora
RATE = 0.000009
RISK = ('new/binding-order', 'new/binding-lookup', 'new/scoped-choice')
MINIMUM = {'choose': 18, 'relist': 12, 'lookup': 18}


def build(reference):
    parent, earlier = previous.inputs(reference)
    base, last = lora.result(reference, 'baseline', parent)
    recovered, report = (read(reference / name) for name in ('full-recovery.json', 'full-scores.json'))
    reloaded, answers = lora.result(reference, f"reload-{recovered['attempt']}", parent)
    checkpoint = worker.verified_checkpoint(reference, parent)
    source = parent['starting_adapter']
    if (base['weights'] != source['weights'] or report['reload'] != digest(reloaded)
            or recovered['report'] != digest(report) or report['checkpoint'] != digest(checkpoint)
            or reloaded['weights'] != checkpoint['weights'] or len(answers) != len(earlier['evaluation'])):
        raise ValueError('前次起始權重、候選原答或完整評分不符。')
    cached = read(reference / 'cached-answers.json') + last
    prior_ids = {case['id'] for case in earlier['evaluation']}
    if len(prior_ids) != len(cached) or {row['id'] for row in cached} != prior_ids:
        raise ValueError('既有比較題缺少同起點原答。')
    previous_losses = sorted(report['losses'])
    if len(previous_losses) != 25 or not set(previous_losses) <= prior_ids:
        raise ValueError('前次退步題需有 25 個已核對的識別碼。')
    repairs = set(previous_losses) | set(parent['gate'])
    gate_ids = {case['id'] for case in earlier['evaluation']
                if case['id'] in repairs or case.get('group') in RISK}

    fresh = fixtures.cases()
    holdout = fixtures.cases(held=True)
    replay = [case for case in earlier['train'] if not case['id'].startswith('ordinal-intent-train/')]
    lookups = [{**case, 'id': f"original-action-replay/{case['id']}"} for case in binding.cases()
               if case['task'] != 'delivery']
    train = fresh + replay + lookups
    suite = {'train': train, 'anchors': earlier['anchors'], 'evaluation': earlier['evaluation'] + holdout}
    worker.trainer.approvals.check_split(suite)
    gate = [case['id'] for case in suite['evaluation']
            if case['id'] in gate_ids or case['id'].startswith(fixtures.FRESH)]
    if (len(fresh), len(replay), len(lookups), len(holdout), len(gate)) != (64, 144, 64, 64, 368):
        raise ValueError('教材或早期驗收的固定分組數量不符。')
    plan = {key: parent[key] for key in ('model', 'personal_teacher', 'starting_adapter', 'trainer')}
    plan.update(reference=reference.name, previous_plan=digest(parent), previous_report=digest(report),
                suite=digest(suite), cached=digest(cached), gate=gate, previous_losses=previous_losses,
                recipe={**parent['recipe'], 'steps': len(train), 'rate': RATE}, minimum=MINIMUM, sources={
                    path.name: file_hash(path) for path in (Path(__file__), Path(fixtures.__file__),
                        Path(binding.__file__), Path(worker.__file__), Path(worker.trainer.__file__),
                        Path(recovery.__file__))
                })
    return plan, suite, cached


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference)
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    longest = max(len(encode(tokenizer, row)) + len(tokenizer.encode(row['expected'], add_special_tokens=False)) + 1
                  for row in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材加目標最長 {longest} 個詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('cached-answers', cached)):
        save(folder / f'{name}.json', data)
    print(f"{len(suite['train'])} updates, longest {longest}, {len(plan['gate'])} gate cases, "
          f"{len(suite['evaluation'])} total", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']))
    if (plan != rebuilt or suite != read(folder / 'suite.json')
            or cached != read(folder / 'cached-answers.json')):
        raise ValueError('凍結的教材、判分門檻或起始原答已變更。')
    gate = set(plan['gate'])
    if segment == 'fresh':
        return plan, {**suite, 'evaluation': [row for row in suite['evaluation']
                                              if row['id'].startswith(fixtures.FRESH)]}
    if segment in ('gate', 'tail'):
        return plan, {**suite, 'evaluation': [row for row in suite['evaluation']
                                              if (row['id'] in gate) == (segment == 'gate')]}
    return plan, suite


def fit(folder):
    original = worker.trainer.fit

    def configured(model, tokenizer, suite, dest, admitted, plan):
        with patch.object(worker.trainer, 'RECIPE', plan['recipe']):
            original(model, tokenizer, suite, dest, admitted, plan)

    with patch.object(worker.trainer, 'fit', configured):
        worker.run(folder, 'fit', inputs)


def labels(case, risks):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        return 'fresh', f"fresh/{case['intent']}", f"fresh/{case['variant']}"
    if key.startswith(previous.fixtures.FRESH):
        tags = ('legacy', f"prior/{case['intent']}")
    else:
        tags = ('legacy', *previous.gate_labels(case), *previous.prior.labels(case))
    return (*tags, 'previous-losses') if key in risks else tags


def gate_rules(groups):
    return {
        'keeps_existing_correct': groups['legacy']['lost'] == 0,
        'repairs_previous_losses': groups['previous-losses']['new'] == groups['previous-losses']['total'],
        'keeps_prior_relist_learning': groups['prior/relist']['new'] >= MINIMUM['relist'],
        'improves_new_cases': groups['fresh']['new'] > groups['fresh']['old'],
        **{f'meets_fresh_{intent}': groups[f'fresh/{intent}']['new'] >= count
           and groups[f'fresh/{intent}']['new'] >= groups[f'fresh/{intent}']['old']
           for intent, count in MINIMUM.items()},
    }


def score(folder, full=False):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder, 'all' if full else 'gate')
    checkpoint = worker.verified_checkpoint(folder, plan)
    baseline, fresh = lora.result(folder, 'baseline', plan)
    if baseline['weights'] != plan['starting_adapter']['weights']:
        raise ValueError('新工作原答的起始權重不符。')
    stages = ('reload-1', 'reload-2') if full else ('reload-1',)
    current = {}
    receipts = []
    for stage in stages:
        receipt, rows = lora.result(folder, stage, plan)
        if (receipt['checkpoint'] != digest(checkpoint) or receipt['weights'] != checkpoint['weights']
                or any(row['id'] in current for row in rows)):
            raise ValueError('驗收權重不符或兩個階段有重複原答。')
        expected = (plan['gate'] if stage == 'reload-1' else
                    [case['id'] for case in suite['evaluation'] if case['id'] not in set(plan['gate'])])
        if [row['id'] for row in rows] != expected:
            raise ValueError('驗收答案次序不符。')
        current.update((row['id'], row) for row in rows)
        receipts.append(digest(receipt))

    old = {row['id']: row for row in read(folder / 'cached-answers.json') + fresh}
    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    cases = suite['evaluation']
    tokens = [digest(encode(tokenizer, case)) for case in cases]
    before = previous.prior.evaluate_rows(cases, [old[case['id']] for case in cases], tokens, tokenizer)
    after = previous.prior.evaluate_rows(cases, [current[case['id']] for case in cases], tokens, tokenizer)
    groups, graded, losses = defaultdict(Counter), [], []
    risks = set(plan['previous_losses'])
    for case, (old_answer, old_ok), (new_answer, new_ok) in zip(cases, before, after, strict=True):
        for tag in dict.fromkeys(('overall', *labels(case, risks))):
            groups[tag].update(total=1, old=old_ok, new=new_ok, lost=old_ok and not new_ok,
                               gained=new_ok and not old_ok)
        if old_ok and not new_ok:
            losses.append(case['id'])
        graded.append({'id': case['id'], 'old': old_answer, 'new': new_answer,
                       'old_correct': old_ok, 'new_correct': new_ok})
    rules = gate_rules(groups)
    phase = 'full' if full else 'gate'
    report = {'rules': rules, 'advance': all(rules.values()), 'checkpoint': digest(checkpoint),
              'receipts': receipts, 'groups': groups, 'losses': losses}
    save(folder / f'{phase}-scores.json', report)
    save(folder / f'{phase}-graded.json', graded)
    print(phase, rules, flush=True)
    for tag in ('overall', 'legacy', 'previous-suite', 'previous-losses', *RISK, 'prior/relist',
                'fresh', 'fresh/choose', 'fresh/relist', 'fresh/lookup'):
        print(tag, dict(groups[tag]), flush=True)
    return report


def evaluate(folder, stage):
    evaluator = worker.trainer.approvals.prior
    with patch.object(evaluator, 'save', recovery.save_with_retry):
        if stage == 'baseline':
            lora.run(folder, stage, lambda dest: inputs(dest, 'fresh'))
        elif stage == 'gate-run':
            worker.run(folder, 'reload', lambda dest: inputs(dest, 'gate'), attempt=1)
        elif score(folder)['advance']:
            worker.run(folder, 'reload', lambda dest: inputs(dest, 'tail'), attempt=2)
        else:
            raise ValueError('候選尚未通過早期能力保留。')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'gate-run', 'gate-score', 'full-run', 'full-score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='ordinal-intent-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage in ('baseline', 'gate-run', 'full-run'):
        evaluate(folder, args.stage)
    elif args.stage == 'fit':
        fit(folder)
    else:
        score(folder, args.stage == 'full-score')
