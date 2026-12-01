"""Measure which intervening turns affect approval delivery under fixed weights."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import measure_format_change as formats
from scripts.learning import train_original_order_delivery as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


read = study.read
MODES = ('original', 'without-short-reply', 'recent-format', 'format-with-approval')


def contrast(row, format_index, mode):
    messages = row['messages']
    if mode == 'original':
        return messages
    if mode == 'without-short-reply':
        return [*messages[:-3], messages[-1]]
    if mode == 'recent-format':
        return [*messages[:format_index], *messages[format_index + 2:-1],
                *messages[format_index:format_index + 2], messages[-1]]
    if row['expected'].startswith('{'):
        _, first, second = json.loads(row['expected'])
        format_clause = f'交件格式改成一行 JSON，依序填「品項」、「{first}」、「{second}」。'
    else:
        format_clause = '交件格式改成只回剛才那一欄的原值。'
    return [*messages[:-1], {**messages[-1], 'content': messages[-1]['content'] + format_clause}]


def holdout():
    families = [(row, 'legacy', next(i for i, m in enumerate(row['messages'])
                 if m['role'] == 'user' and m['content'].startswith(('交件改成', '交件格式改成'))))
                for row in formats.holdout()['evaluation'] if row['variant'] == 'change' and not row['active']]
    families += [(row, 'new-work', next(i for i, m in enumerate(row['messages'])
                  if m['role'] == 'user' and m['content'].startswith('現在正式交件')))
                 for row in study.fixtures.cases(held=True) if row['variant'] in ('approval-json-0', 'approval-literal-0')]
    rows = []
    for row, family, format_index in families:
        if not row['messages'][-2]['content'].startswith('兩份原件仍待核准。'):
            raise ValueError('對照必須從已拒絕猜答的待核准工作接續。')
        for mode in MODES:
            rows.append({**row, 'id': f"format-choice-holdout/approval-timing/{row['id']}/{mode}",
                         'family': family, 'source_id': row['id'], 'mode': mode,
                         'delivery': 'json' if row['expected'].startswith('{') else 'literal',
                         'messages': contrast(row, format_index, mode)})
    if len(rows) != 96 or len({row['id'] for row in rows}) != 96:
        raise ValueError('需有 24 個工作各四種受控對照。')
    return {'evaluation': rows}


def build(reference):
    source, _ = study.inputs(reference)
    checkpoint = study.worker.verified_checkpoint(reference, source)
    receipt, _ = study.lora.result(reference, 'reload-1', source)
    if receipt['weights'] != checkpoint['weights'] or receipt['checkpoint'] != digest(checkpoint):
        raise ValueError('此對照需使用前次已重載的候選。')
    suite = holdout()
    plan = {'reference': reference.name, 'study': digest(source), 'model': source['model'],
            'checkpoint': digest(checkpoint), 'reload': digest(receipt), 'suite': digest(suite),
            'source': file_hash(Path(__file__)), 'legacy_source': file_hash(Path(formats.__file__)),
            'starting_adapter': {'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                                 'files': checkpoint['files']}}
    return plan, suite


def prepare(folder, reference):
    plan, suite = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    print('Frozen 96 approval timing comparisons', flush=True)


def inputs(folder):
    plan = read(folder / 'plan.json')
    rebuilt, suite = build(local_folder(plan['reference']))
    if plan != rebuilt or suite != read(folder / 'suite.json'):
        raise ValueError('原件核准對照與固定題目不符。')
    return plan, suite


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    receipt, raw = study.lora.result(folder, 'baseline', plan)
    if receipt['weights'] != plan['starting_adapter']['weights']:
        raise ValueError('核准對照未載入指定權重。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    cases = suite['evaluation']
    encode = study.worker.trainer.approvals.prior.tokens
    signatures = [digest(encode(tok, row)) for row in cases]
    grades = study.prior.parent.previous.prior.evaluate_rows(cases, raw, signatures, tok)
    groups, paired, graded = defaultdict(Counter), defaultdict(dict), []
    for row, (answer, correct) in zip(cases, grades, strict=True):
        for tag in (row['mode'], f"{row['delivery']}/{row['mode']}",
                    f"{row['family']}/{row['delivery']}/{row['mode']}"):
            groups[tag].update(total=1, exact=correct)
        paired[row['source_id']][row['mode']] = correct
        graded.append({'id': row['id'], 'answer': answer, 'exact': correct})
    changes = defaultdict(Counter)
    for comparison in paired.values():
        original = comparison['original']
        for mode in MODES[1:]:
            current = comparison[mode]
            changes[mode].update(gained=current and not original, lost=original and not current)
    report = {'receipt': digest(receipt), 'groups': groups, 'paired': changes, 'graded': digest(graded)}
    save(folder / 'scores.json', report)
    save(folder / 'graded.json', graded)
    for tag in (*MODES, *(f'{form}/{mode}' for form in ('json', 'literal') for mode in MODES)):
        print(tag, dict(groups[tag]), flush=True)
    for mode, change in changes.items():
        print(mode, dict(change), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', 'run', 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='original-order-delivery-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'run':
        study.lora.run(folder, 'baseline', inputs)
    else:
        score(folder)
