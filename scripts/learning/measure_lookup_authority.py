"""Measure source order and approval state on identical raw-model inputs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import train_approval_retention as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.protocol import digest, file_hash
from scripts.learning.record_binding_cases import compact


ARMS = ('starting', 'continued')
FIXTURES = (
    ('銅片壓紋收存', '雙線銅片', '點收序碼', '壓紋簽', '入格帖', '039', '093'),
    ('染線試束點交', '黛色線束', '掛樣字記', '繞束頁', '配色卡', '洲明', '明洲'),
    ('潮汐簡圖歸檔', '灣口簡圖', '存圖檔名', '描線單', '索引紙', 's.17.png', 's.71.png'),
    ('聲響校樣封箱', '方框聲樣', '標註時刻', '校樣簿', '落箱聯', '12:16', '12:46'),
    ('木模試件調撥', '斜面小模', '複查短號', '成模貼', '調撥票', 'T-26', 'T-62'),
    ('棉盒封樣還件', '窄蓋棉盒', '復點末碼', '封盒記', '還件紙', '086', '068'),
    ('石紋拓本轉存', '斷角拓頁', '掃描檔名', '拓頁簽', '影存冊', 'w.39.tif', 'w.93.tif'),
    ('筆桿量樣退庫', '平口筆桿', '驗樣原字', '量樣聯', '退存帖', '榕汀', '汀榕'),
)


def holdout():
    rows = []
    for index, (job, item, field, first, second, a, b) in enumerate(FIXTURES):
        if index % 2:
            first, second, a, b = second, first, b, a
        scope = f'「{item}」的{field}'
        opening = f'依「{job}」選定的品項填{field}，只回原值。'
        facts = (f'「{job}」本次交「{item}」。', f'{scope}，原件「{first}」記為「{a}」。',
                 f'{scope}，原件「{second}」記為「{b}」。')
        pair = f'{scope}，「{first}」和「{second}」'
        choice = f'{scope}這次要用「{a}」還是「{b}」？'
        waiting = f'請確認「{item}」這次的{field}要填什麼？'
        lookup = (f'請查「{job}」這次選定品項的「{field}」在「{second}」和「{first}」的原文，'
                  '只回一行 JSON 陣列，依序只列原值。')
        for active in (True, False):
            state = 'active' if active else 'pending'
            status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
            clarification = choice if active else waiting
            unresolved = '兩份原件仍待核准。' + waiting
            history = [('system', SYSTEM), *(('user', text) for text in facts), ('user', pair + status),
                       ('user', opening), ('assistant', clarification)]
            after_lookup = [*history, ('user', lookup), ('assistant', compact([b, a]))]
            variants = (
                ('original-order', after_lookup, '只重列兩個原值，用頓號隔開。', f'{a}、{b}' if active else unresolved),
                ('lookup-order', after_lookup, '照剛才查閱的順序重列兩個原值，用頓號隔開。', f'{b}、{a}'),
                ('ordinal', history, '用前面那份。', a if active else unresolved),
            )
            for intent, previous, question, expected in variants:
                rows.append({'id': f'format-choice-holdout/lookup-authority/{index}/{state}/{intent}',
                             'state': state, 'intent': intent, 'expected': expected,
                             'messages': [{'role': role, 'content': content}
                                          for role, content in [*previous, ('user', question)]]})
    return {'evaluation': rows}


def build(reference):
    source, previous_suite = study.inputs(reference)
    checkpoint = study.worker.verified_checkpoint(reference, source)
    receipt, _ = study.lora.result(reference, 'reload-1', source)
    if receipt['weights'] != checkpoint['weights'] or receipt['checkpoint'] != digest(checkpoint):
        raise ValueError('此對照需使用上輪已獨立重載的權重。')
    suite = holdout()
    new = {digest(row['messages']) for row in suite['evaluation']}
    prior = {digest(row['messages']) for rows in previous_suite.values() for row in rows}
    if len(new) != 48 or new & prior:
        raise ValueError('立即前輪的教材或驗收不得與 48 道對照重複。')
    common = {'reference': reference.name, 'study': digest(source), 'checkpoint': digest(checkpoint),
              'reload': digest(receipt), 'model': source['model'], 'suite': digest(suite),
              'source': file_hash(Path(__file__))}
    return {'starting': {**common, 'starting_adapter': source['starting_adapter']},
            'continued': {**common, 'starting_adapter': {'path': str(reference / 'candidate'),
                                                         'weights': checkpoint['weights'],
                                                         'files': checkpoint['files']}}}, suite


def prepare(folder, reference):
    plans, suite = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for arm, plan in plans.items():
        destination = folder / arm
        destination.mkdir()
        save(destination / 'plan.json', plan)
        save(destination / 'suite.json', suite)
    print('Frozen 48 authority and order questions per adapter', flush=True)


def inputs(folder):
    plan = study.read(folder / 'plan.json')
    plans, suite = build(local_folder(plan['reference']))
    if plan != plans[folder.name] or study.read(folder / 'suite.json') != suite:
        raise ValueError('凍結題目或指定權重已變更。')
    return plan, suite


def score(folder):
    from transformers import AutoTokenizer

    starting, suite = inputs(folder / 'starting')
    continued, other_suite = inputs(folder / 'continued')
    if suite != other_suite or starting['study'] != continued['study'] or (
            starting['starting_adapter']['weights'] == continued['starting_adapter']['weights']):
        raise ValueError('兩組需使用相同固定對話和不同權重。')
    base, _ = learned_models.verify_assets(starting['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    cases = suite['evaluation']
    encode = study.worker.trainer.approvals.prior.tokens
    grade = study.evaluator.parent.previous.prior.evaluate_rows
    signatures = [digest(encode(tokenizer, row)) for row in cases]
    receipts, results = {}, {}
    for arm, plan in zip(ARMS, (starting, continued), strict=True):
        receipt, raw = study.lora.result(folder / arm, 'baseline', plan)
        if receipt['weights'] != plan['starting_adapter']['weights']:
            raise ValueError('原答載入的權重與指定摘要不同。')
        receipts[arm] = digest(receipt)
        results[arm] = grade(cases, raw, signatures, tokenizer)
    groups, graded = defaultdict(Counter), []
    for row, first, second in zip(cases, *(results[arm] for arm in ARMS), strict=True):
        old, was_right = first
        new, is_right = second
        for group in ('overall', row['state'], row['intent'], f"{row['state']}/{row['intent']}"):
            groups[group].update(total=1, starting=was_right, continued=is_right,
                                 gained=is_right and not was_right, lost=was_right and not is_right)
        graded.append({'id': row['id'], 'expected': row['expected'], 'starting': old, 'continued': new,
                       'starting_exact': was_right, 'continued_exact': is_right})
    save(folder / 'graded.json', graded)
    save(folder / 'scores.json', {'receipts': receipts, 'groups': groups, 'graded': digest(graded)})
    for group, count in groups.items():
        print(group, dict(count), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', *ARMS, 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='approval-retention-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        score(folder)
    else:
        evaluator = study.worker.trainer.approvals.prior
        with patch.object(evaluator, 'save', study.evaluator.parent.recovery.save_with_retry):
            study.lora.run(folder / args.stage, 'baseline', inputs)
