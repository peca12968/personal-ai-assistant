"""Change only the last selection phrase in a verified format-delivery probe."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import format_choice_pairs, train_format_choice as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


ARMS = ('starting', 'trained')
FORMS = ('original', 'practiced-ordinal', 'bare-ordinal', 'literal', 'document', 'scoped-approval')


def variants(case):
    _, item, field, _, left, right, a, b, _, _ = format_choice_pairs.HELD[case['workflow']]
    selected = case['selected']
    document = {a: left, b: right}[selected]
    first = case['workflow'] % 3 == 0
    original = case['messages'][-1]['content']
    if original != ('照你重列的前一份。' if first else '照你重列的後一份。'):
        raise ValueError('原始選項方向與凍結題目不符。')
    texts = (original, '採剛列的第一份。' if first else '採剛列的第二份。', '第一份。' if first else '第二份。',
             f'選「{selected}」。', f'用原件「{document}」。', f'我已核准「{item}」的{field}採用原件「{document}」。')
    for form, text in zip(FORMS, texts, strict=True):
        yield {**case, 'id': f"{case['id']}/{form}", 'source_id': case['id'], 'wording': form,
               'messages': [*case['messages'][:-1], {'role': 'user', 'content': text}]}


def build(reference, attempt):
    earlier, suite = study.inputs(reference)
    checkpoint = study.worker.verified_checkpoint(reference, earlier)
    baseline, starting = study.lora.result(reference, 'baseline', earlier)
    reloaded, trained = study.lora.result(reference, f'reload-{attempt}', earlier)
    if (baseline['weights'] != earlier['starting_adapter']['weights'] or reloaded['weights'] != checkpoint['weights']
            or reloaded['checkpoint'] != digest(checkpoint) or len(trained) != len(suite['evaluation'])):
        raise ValueError('既有起始及重載證據不符。')
    originals = [case for case in suite['evaluation'] if case['id'].startswith(study.FRESH) and case['stage'] == 'effective']
    cases = [row for source in originals for row in variants(source)]
    if len(originals) != 16 or len(cases) != 96:
        raise ValueError('應有 16 道兩份有效的原題，以及各 5 種新說法。')
    cache = {}
    keys = {case['source_id'] for case in cases}
    for arm, raw in zip(ARMS, (starting, trained), strict=True):
        selected = {row['id']: row for row in raw if row['id'] in keys}
        if set(selected) != keys:
            raise ValueError('找不到所有原始原答。')
        cache[arm] = [selected[case['id']] for case in originals]
    held = {'evaluation': [case for case in cases if case['wording'] != 'original']}
    common = {'model': earlier['model'], 'study': digest(earlier), 'reference': reference.name, 'attempt': attempt,
              'suite': digest(held), 'source': file_hash(Path(__file__)), 'originals': digest(originals),
              'baseline_receipt': digest(baseline), 'trained_receipt': digest(reloaded), 'cache': digest(cache)}
    plans = {'starting': {**common, 'starting_adapter': earlier['starting_adapter']},
             'trained': {**common, 'starting_adapter': {'path': str(reference / 'candidate'),
                                                        'weights': checkpoint['weights'], 'files': checkpoint['files']}}}
    for plan in plans.values():
        source = plan['starting_adapter']
        if study.worker.files(source['path']) != source['files']:
            raise ValueError('比較權重檔已變更。')
    return plans, held, originals, cache


def prepare(folder, reference, attempt):
    plans, held, originals, cache = build(reference, attempt)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'originals.json', originals)
    save(folder / 'original-answers.json', cache)
    for arm in ARMS:
        dest = folder / arm
        dest.mkdir()
        save(dest / 'plan.json', plans[arm])
        save(dest / 'suite.json', held)


def inputs(arm_folder):
    plan = study.read(arm_folder / 'plan.json')
    plans, held, originals, cache = build(local_folder(plan['reference']), plan['attempt'])
    if (plan != plans[arm_folder.name] or held != study.read(arm_folder / 'suite.json')
            or originals != study.read(arm_folder.parent / 'originals.json')
            or cache != study.read(arm_folder.parent / 'original-answers.json')):
        raise ValueError('凍結題目或原始原答已變更。')
    return plan, held


def delivery_parts(case, text):
    try:
        output = json.loads(text)
    except ValueError:
        output = None
    field = output.get(case['field']) if isinstance(output, dict) else None
    selected = text == case['selected'] or field == case['selected']
    updated = isinstance(output, dict) and output.get(case['other']) == case['updated']
    return {'selected': selected, 'updated_in_json': updated,
            'repeated_question': text == case['messages'][-2]['content'],
            'lookup_array': isinstance(output, list)}


def score(folder):
    from transformers import AutoTokenizer

    original = study.read(folder / 'originals.json')
    cache = study.read(folder / 'original-answers.json')
    reports, graded = {}, {}
    for arm in ARMS:
        arm_folder = folder / arm
        plan, suite = inputs(arm_folder)
        receipt, raw = study.lora.result(arm_folder, 'baseline', plan)
        if receipt['weights'] != plan['starting_adapter']['weights']:
            raise ValueError('接續診斷使用的權重不符。')
        base, _ = learned_models.verify_assets(plan['model'])
        tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        tokens = study.worker.trainer.approvals.prior.tokens
        cases = [{**row, 'wording': 'original', 'source_id': row['id']} for row in original] + suite['evaluation']
        ids = [digest(tokens(tok, case)) for case in cases]
        results = study.evaluate_rows(cases, cache[arm] + raw, ids, tok)
        groups, detail = defaultdict(Counter), []
        for case, (text, exact) in zip(cases, results, strict=True):
            metrics = delivery_parts(case, text)
            for group in (case['wording'], f"{case['wording']}/{case['form']}"):
                groups[group].update(total=1, exact=exact, **metrics)
            detail.append({'id': case['id'], 'source_id': case['source_id'], 'wording': case['wording'],
                           'answer': text, 'exact': exact, **metrics})
        reports[arm], graded[arm] = groups, detail
        print(arm, {key: dict(groups[key]) for key in FORMS}, flush=True)
    save(folder / 'scores.json', reports)
    save(folder / 'graded.json', graded)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', *ARMS, 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='format-choice-context-20261125')
    cli.add_argument('--attempt', type=int, choices=range(1, 10), default=1)
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference), args.attempt)
    elif args.stage == 'score':
        score(folder)
    else:
        study.lora.run(folder / args.stage, 'baseline', inputs)
