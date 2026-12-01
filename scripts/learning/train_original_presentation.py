"""Continue a verified LoRA candidate and test requested presentation separately."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import re
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import original_presentation_cases as fixtures
from scripts.learning import train_original_actions as parent
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash
from scripts.learning.record_binding_cases import compact


read, worker, lora = parent.read, parent.worker, parent.lora
RATE = 0.000006
MIN_EXPLICIT = 7
QUESTION = re.compile(r'這次要用「([^」]+)」還是「([^」]+)」？$')


def build(reference):
    old, suite = parent.inputs(reference)
    checkpoint = worker.verified_checkpoint(reference, old)
    receipt, gate_answers = lora.result(reference, 'reload-1', old)
    gate = set(old['gate'])
    if (receipt['weights'] != checkpoint['weights'] or receipt['checkpoint'] != digest(checkpoint)
            or [row['id'] for row in gate_answers] != old['gate']):
        raise ValueError('本輪起始權重和上輪已重載的原答不符。')
    stable = [row for row in read(reference / 'cached-answers.json') if row['id'] not in gate]
    if len(stable) != 798 or {row['id'] for row in stable} != {
            row['id'] for row in suite['evaluation'] if row['id'] not in gate}:
        raise ValueError('共同起始權重的完整尾段缺少原答。')
    cached = gate_answers + stable

    fresh = fixtures.cases()
    held = fixtures.cases(held=True)
    replay = [row for row in suite['train'] if row['id'].startswith(
        ('original-action-replay/', 'scoped-choice-train/', 'two-field-authority-train/'))
        or (row['id'].startswith('original-action-train/') and row['intent'] in ('choose', 'lookup'))]
    evaluation = suite['evaluation'] + held
    train = fresh + replay
    gate_ids = [row['id'] for row in evaluation if row['id'] in gate or row['id'].startswith(fixtures.FRESH)]
    if (len(fresh), len(replay), len(held), len(gate_ids), len(evaluation)) != (56, 184, 56, 424, 1222):
        raise ValueError('教材或保留題數量不符。')
    rebuilt = {'train': train, 'anchors': suite['anchors'], 'evaluation': evaluation}
    worker.trainer.approvals.check_split(rebuilt)
    plan = {key: old[key] for key in ('model', 'personal_teacher', 'trainer')}
    plan.update(reference=reference.name, parent_plan=digest(old), parent_reload=digest(receipt),
                starting_adapter={'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                                  'files': checkpoint['files']},
                tail_control=old['starting_adapter']['weights'], cached=digest(cached),
                recipe={**old['recipe'], 'steps': len(train), 'rate': RATE},
                gate=gate_ids, previous_losses=old['previous_losses'], minimum=MIN_EXPLICIT,
                suite=digest(rebuilt), sources={file.name: file_hash(file) for file in (
                    Path(__file__), Path(fixtures.__file__), Path(worker.__file__),
                    Path(worker.trainer.__file__), Path(parent.recovery.__file__))})
    return plan, rebuilt, cached


def prepare(folder, reference):
    from transformers import AutoTokenizer

    plan, suite, cached = build(reference)
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    longest = max(len(encode(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for row in suite['train'] + suite['anchors'])
    if longest > 512:
        raise ValueError(f'教材和答案最長 {longest} 詞元，超過 512。')
    folder.mkdir(parents=True, exist_ok=False)
    for name, data in (('plan', plan), ('suite', suite), ('cached-answers', cached)):
        save(folder / f'{name}.json', data)
    print(f"{len(suite['train'])} updates; max {longest} tokens; {len(plan['gate'])} early, "
          f"{len(suite['evaluation'])} full", flush=True)


def inputs(folder, segment='all'):
    plan = read(folder / 'plan.json')
    rebuilt, suite, cached = build(local_folder(plan['reference']))
    if plan != rebuilt or suite != read(folder / 'suite.json') or cached != read(folder / 'cached-answers.json'):
        raise ValueError('凍結的試驗、比較原答或門檻已變更。')
    gate = set(plan['gate'])
    if segment == 'fresh':
        selected = [row for row in suite['evaluation'] if row['id'].startswith(fixtures.FRESH)]
    elif segment in ('gate', 'tail'):
        selected = [row for row in suite['evaluation'] if (row['id'] in gate) == (segment == 'gate')]
    else:
        selected = suite['evaluation']
    return plan, {**suite, 'evaluation': selected}


def fit(folder):
    original = worker.trainer.fit

    def configured(model, tokenizer, suite, dest, admitted, plan):
        with patch.object(worker.trainer, 'RECIPE', plan['recipe']):
            original(model, tokenizer, suite, dest, admitted, plan)

    with patch.object(worker.trainer, 'fit', configured):
        worker.run(folder, 'fit', inputs)


def loose_values(case):
    if case.get('intent') == 'loose':
        return case['values']
    if case.get('intent') == 'relist' and case.get('variant') != 'after-lookup':
        if 'ledger' in case:
            return [case['ledger'][name] for name in case['names']]
        match = QUESTION.search(case['question'])
        if not match:
            raise ValueError('既有重列題缺少可核對的兩個候選原值。')
        return list(match.groups())
    return None


def passes(case, text, exact, finished):
    values = loose_values(case)
    return exact or bool(values and finished and text in {
        case['question'], compact(values), '、'.join(values), '或'.join(values), '還是'.join(values)
    })


def labels(case, risks, gate):
    key = case['id']
    if key.startswith(fixtures.FRESH):
        intent = case['intent']
        family = intent.split('-', 1)[0]
        return ('fresh', f'fresh/{intent}', f'fresh/{family}')
    tags = ('legacy', 'legacy/continued' if key in gate else 'legacy/common-tail')
    return (*tags, *(f'legacy/{name}' for name in parent.labels(case, risks)))


def gate_rules(groups):
    return {
        'retains_legacy': groups['legacy']['lost'] == 0,
        'retains_fresh_choice': groups['fresh/choose']['lost'] == 0,
        'retains_fresh_lookup': groups['fresh/lookup']['lost'] == 0,
        'retains_loose_relisting': groups['fresh/loose']['lost'] == 0,
        'improves_explicit_presentation': (groups['fresh/question']['gained'] + groups['fresh/values']['gained'] > 0),
        **{f'meets_{intent}': groups[f'fresh/{intent}']['lost'] == 0
           and groups[f'fresh/{intent}']['new'] >= MIN_EXPLICIT for intent in ('question', 'values')},
    }


def score(folder, *, full=False):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder, 'all' if full else 'gate')
    checkpoint = worker.verified_checkpoint(folder, plan)
    control, fresh = lora.result(folder, 'baseline', plan)
    if control['weights'] != plan['starting_adapter']['weights']:
        raise ValueError('新題基線未從上輪已保存的權重載入。')
    cases = suite['evaluation']
    gate = set(plan['gate'])
    current, receipts = {}, []
    for segment in (('reload-1', 'reload-2') if full else ('reload-1',)):
        result, rows = lora.result(folder, segment, plan)
        expected = [row['id'] for row in cases if (row['id'] in gate) == (segment == 'reload-1')]
        if ([row['id'] for row in rows] != expected or result['weights'] != checkpoint['weights']
                or result['checkpoint'] != digest(checkpoint) or current.keys() & set(expected)):
            raise ValueError('分段重載的權重、題序或原答不符。')
        current.update((row['id'], row) for row in rows)
        receipts.append(digest(result))
    before = {row['id']: row for row in read(folder / 'cached-answers.json') + fresh}
    before = [before[row['id']] for row in cases]
    after = [current[row['id']] for row in cases]
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = worker.trainer.approvals.prior.tokens
    tokens = [digest(encode(tok, row)) for row in cases]
    grade = parent.previous.prior.evaluate_rows
    groups, graded, losses = defaultdict(Counter), [], []
    risks = set(plan['previous_losses'])
    for case, old_answer, new_answer, old, new in zip(
            cases, before, after, grade(cases, before, tokens, tok), grade(cases, after, tokens, tok), strict=True):
        old_text, old_exact = old
        new_text, new_exact = new
        old_ok = passes(case, old_text, old_exact, old_answer['generated'][-1] == tok.eos_token_id)
        new_ok = passes(case, new_text, new_exact, new_answer['generated'][-1] == tok.eos_token_id)
        for label in dict.fromkeys(('overall', *labels(case, risks, gate))):
            groups[label].update(total=1, old=old_ok, new=new_ok, lost=old_ok and not new_ok,
                                 gained=new_ok and not old_ok, old_exact=old_exact, new_exact=new_exact)
        if old_ok and not new_ok:
            losses.append(case['id'])
        graded.append({'id': case['id'], 'old': old_text, 'new': new_text,
                       'old_exact': old_exact, 'new_exact': new_exact, 'old_correct': old_ok, 'new_correct': new_ok})
    rules = gate_rules(groups)
    report = {'rules': rules, 'advance': all(rules.values()), 'checkpoint': digest(checkpoint),
              'receipts': receipts, 'groups': groups, 'losses': losses}
    stage = 'full' if full else 'gate'
    save(folder / f'{stage}-scores.json', report)
    save(folder / f'{stage}-graded.json', graded)
    print(stage, rules, flush=True)
    for tag in ('overall', 'legacy', 'legacy/continued', 'legacy/common-tail', 'legacy/previous-losses',
                'fresh', 'fresh/question', 'fresh/values', 'fresh/loose', 'fresh/choose', 'fresh/lookup'):
        print(tag, dict(groups[tag]), flush=True)
    return report


def run_stage(folder, stage):
    evaluator = worker.trainer.approvals.prior
    with patch.object(evaluator, 'save', parent.recovery.save_with_retry):
        if stage == 'baseline':
            lora.run(folder, 'baseline', lambda dest: inputs(dest, 'fresh'))
        elif stage == 'gate-run':
            worker.run(folder, 'reload', lambda dest: inputs(dest, 'gate'), attempt=1)
        elif score(folder)['advance']:
            worker.run(folder, 'reload', lambda dest: inputs(dest, 'tail'), attempt=2)
        else:
            raise ValueError('候選尚未通過早期保留與格式驗收。')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'baseline', 'fit', 'gate-run', 'gate-score', 'full-run', 'full-score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='original-actions-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage in ('baseline', 'gate-run', 'full-run'):
        run_stage(folder, args.stage)
    elif args.stage == 'fit':
        fit(folder)
    else:
        score(folder, full=args.stage == 'full-score')
