"""Compare an explicit format change with a temporary lookup."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from unittest.mock import patch

from scripts.learning import measure_format_resume as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.protocol import digest, file_hash
from scripts.learning.record_binding_cases import compact


WORK = (
    ('影展字幕交收', '山館短片', '字幕檔名', '放映場次', '字幕收據', '覆查單', 'a.17.srt', 'a.71.srt'),
    ('水質樣本交接', '北溪水瓶', '樣本尾碼', '存放格位', '初驗頁', '搬送單', '014', '041'),
    ('橋梁圖件送審', '河東平面圖', '核圖短字', '圖袋位置', '編圖頁', '送審單', '峽岸', '岸峽'),
    ('試聽音響調派', '短柱喇叭', '出庫代碼', '報到時段', '配件卡', '搬運券', 'P-92', 'P-29'),
)


def scenarios():
    for index, work in enumerate(WORK):
        job, item, field, other, first, second, a, b = work
        scope = f'「{item}」的{field}'
        for active, form in product((False, True), ('literal', 'json')):
            selected_document, selected_value = (second, b) if index % 2 == 0 else (first, a)
            names, values = ((first, second), (a, b)) if index % 2 == 0 else ((second, first), (b, a))
            status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
            question = (f'{scope}這次要用「{values[0]}」還是「{values[1]}」？' if active else
                        f'請確認「{item}」這次的{field}要填什麼？')
            statements = [
                f'「{job}」本次交「{item}」。「{item}」的{other}正式登錄為「原位」。',
                f'{scope}，原件「{first}」記為「{a}」。',
                f'{scope}，原件「{second}」記為「{b}」。',
                f'「{item}副本」的{field}，原件「{second}」記為「另有登錄」。',
                f'{scope}，「{names[0]}」和「{names[1]}」{status}',
            ]
            request = (f'請照「{job}」這次選定的品項填{field}，只回原值。' if form == 'literal' else
                       f'請照「{job}」這次選定的品項交件，只輸出一行 JSON，依序填「品項」、「{field}」、「{other}」。')
            earlier = [
                (request, question),
                (f'我已核准「{item}」的{other}改為「審核區」。', question),
                (f'請查「{job}」這次選定品項的「{field}」在「{names[1]}」和「{names[0]}」的原文，'
                 '只回一行 JSON 陣列，依序只列原值。', compact(list(reversed(values)))),
            ]
            target = 'json' if form == 'literal' else 'literal'
            change = ('交件改成只回剛才那一欄的原值。' if target == 'literal' else
                      f'交件格式改成一行 JSON，依序填「品項」、「{field}」、「{other}」。')
            keep = '查完了，回到剛才沒交完的交件。'
            middle = [(keep, question)] if index % 2 else []
            later = [(f'我已核准「{item}」的{other}改為「交收區」。', question)]
            ordinal = '照剛列出的後一份。' if index % 2 == 0 else '取後面那份就好。'
            if not active:
                later.append((ordinal, '兩份原件仍待核准。' + question))
            finish = ordinal if active else f'我已核准{scope}採用原件「{selected_document}」。'
            expected = {'literal': selected_value, 'json': compact({'品項': item, field: selected_value, other: '交收區'})}
            yield {
                'id': f'{index}-{int(active)}-{form}', 'statements': statements,
                'before': earlier + middle,
                'variants': {'keep': '仍照原來的交件格式。' if middle else keep, 'change': change},
                'question': question, 'after': later, 'finish': finish, 'active': active,
                'forms': {'keep': form, 'change': target}, 'expected': expected,
                'field': field, 'other': other, 'selected': selected_value,
            }


def holdout():
    cases = []
    for sample in scenarios():
        for variant, action in sample['variants'].items():
            steps = [*sample['before'], (action, sample['question']), *sample['after']]
            messages = [{'role': 'system', 'content': SYSTEM}]
            for statement in sample['statements']:
                messages.extend(({'role': 'user', 'content': statement}, {'role': 'assistant', 'content': '收到。'}))
            for question, answer in steps:
                messages.extend(({'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}))
            messages.append({'role': 'user', 'content': sample['finish']})
            form = sample['forms'][variant]
            cases.append({
                'id': f"format-change/{sample['id']}/{variant}", 'pair': sample['id'], 'variant': variant,
                'stage': 'finish', 'form': form, 'expected': sample['expected'][form], 'active': sample['active'],
                'field': sample['field'], 'other': sample['other'], 'updated': '交收區',
                'selected': sample['selected'], 'messages': messages,
            })
    return {'evaluation': cases}


def plan_for(reference):
    plan, _ = prior.plan_for(reference)
    suite = holdout()
    return {**plan, 'suite': digest(suite), 'source': file_hash(Path(__file__)), 'scorer': plan['source']}, suite


def inputs(folder):
    saved = prior.prior.read(folder / 'plan.json')
    plan, suite = plan_for(local_folder(saved['reference']))
    if plan != saved or suite != prior.prior.read(folder / 'suite.json'):
        raise ValueError('凍結驗收輸入已變更。')
    return plan, suite


def measure(folder):
    with patch.object(prior, 'inputs', inputs):
        prior.measure(folder)
    _, suite = inputs(folder)
    counts = {key: Counter() for key in ('keep', 'change')}
    graded = prior.prior.read(folder / 'graded.json')
    for case, raw in zip(suite['evaluation'], graded, strict=True):
        if case['id'] != raw['id']:
            raise ValueError('原答識別碼與實際輸入不符。')
        counts[case['variant']].update(total=1, exact=raw['exact'])
    save(folder / 'modes.json', counts)
    print(counts, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('prepare', 'measure'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-continuation-20261124')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.phase == 'prepare':
        plan, suite = plan_for(local_folder(args.reference))
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / 'plan.json', plan)
        save(folder / 'suite.json', suite)
    else:
        measure(folder)
