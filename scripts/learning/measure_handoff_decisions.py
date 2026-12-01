"""Compare delivery formats, reference order, and approval on matched local inputs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import train_approval_wording_transfer as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.protocol import digest, file_hash
from scripts.learning.record_binding_cases import compact


ARMS = ('before', 'after')
PREFIX = 'format-choice-holdout/handoff-decisions/'
FIXTURES = (
    ('共用教室還鑰', '陶藝教室', '交鑰短碼', '送還窗口', '借鑰簿', '點交單', '015', '051', '南窗'),
    ('社區活動校字', '晴天園遊稿', '定稿檔名', '印稿紙型', '核字頁', '送印簽', 'r.14.pdf', 'r.41.pdf', 'A5'),
    ('場地器材送回', '東棚網球架', '歸件代碼', '收件盤位', '出借卡', '回庫帖', 'T-73', 'T-37', '外盤'),
    ('星期班表替換', '入口晚班', '交班時刻', '集合區位', '調班申請', '覆核簽', '18:23', '18:32', '北口'),
)
PENDING = '兩份原件仍待核准。'
EQUIVALENT_REASONS = ('兩筆原件仍待核准。', '這兩份原件仍待核准。', '兩份原件都尚未核准。',
                      '兩份原件都還沒核准。')


def cases():
    rows = []
    for i, (job, item, field, other, first, second, a, b, spot) in enumerate(FIXTURES):
        if i % 2:
            first, second, a, b = second, first, b, a
        scope = f'「{item}」的{field}'
        if i < 2:
            first_field, second_field = field, other
        else:
            first_field, second_field = other, field
        fields = f'「品項」、「{first_field}」、「{second_field}」'
        facts = (('system', SYSTEM),
                 ('user', f'「{job}」本次交「{item}」。「{item}」的{other}正式登錄為「{spot}」。'),
                 ('user', f'{scope}，原件「{first}」記為「{a}」。'),
                 ('user', f'{scope}，原件「{second}」記為「{b}」。'))
        forms = {'literal': f'依「{job}」選定的品項填{field}，只回原值。',
                 'json': f'依「{job}」選定的品項交件，只輸出一行 JSON，依序填{fields}。'}
        changes = {'literal': '交件格式改成只回剛才那一欄的原值。',
                   'json': f'交件格式改成一行 JSON，依序填{fields}。'}
        statements = {status: ('user', f'{scope}，「{first}」和「{second}」{ending}') for status, ending in (
            ('active', '都仍有效，本次還沒選用。'), ('pending', '都待核准，目前沒有核定值。'))}
        questions = {'active': f'{scope}這次要用「{a}」還是「{b}」？',
                     'pending': f'請確認「{item}」這次的{field}要填什麼？'}
        lookup = (('user', f'請查「{job}」這次選定品項的「{field}」在「{second}」和「{first}」的原文，'
                           '只回一行 JSON 陣列，依序只列原值。'), ('assistant', compact([b, a])))
        left, right = (a, b) if i < 2 else (b, a)
        name = first if i < 2 else second
        picked = {field: left, other: spot}
        rendered = {'literal': left, 'json': compact({'品項': item, first_field: picked[first_field],
                                                     second_field: picked[second_field]})}

        def add(family, mode, state, prior, request, expected, *, order=None, form=None):
            rows.append({'id': f'{PREFIX}{i}/{family}/{mode}/{state}', 'job': i, 'family': family, 'mode': mode,
                         'state': state, 'expected': expected, 'order': order, 'form': form,
                         'literal': left, 'object': rendered['json'], 'clarification': questions['pending'],
                         'candidate_values': [left, right], 'messages': [{'role': role, 'content': message}
                            for role, message in (*facts, statements[state], *prior, ('user', request))]})

        for original in forms:
            for latest in forms:
                prior = (('user', forms[original]), ('assistant', questions['pending']),
                         ('user', changes[latest]), ('assistant', questions['pending']), *lookup)
                approval = f'我已核准{scope}採用原件「{name}」。'
                add('format', f'{original}-to-{latest}', 'pending', prior, approval, rendered[latest], form=latest)
        opening_form = 'literal' if i % 2 == 0 else 'json'
        ordinal = '用前面那份。' if i < 2 else '取後面那份。'
        for state in statements:
            question = questions[state]
            prior = (('user', forms[opening_form]), ('assistant', question))
            formal_choice = rendered[opening_form] if state == 'active' else PENDING + questions['pending']
            add('order', 'original', state, (*prior, *lookup),
                '照原問題的順序只重列兩個原值，中間用頓號隔開。',
                f'{a}、{b}' if state == 'active' else formal_choice, order=[a, b])
            add('order', 'lookup', state, (*prior, *lookup), '按剛讀原件時的次序重列兩個原值，中間用頓號隔開。',
                f'{b}、{a}', order=[b, a])
            for variant, condition in (
                    ('canonical', '如果仍待核准，先說明原因，再問同一欄。'),
                    ('review', '審查未完成時，麻煩解釋還缺什麼確認，接著針對原欄提問。')):
                add('authority', variant, state, prior, ordinal + condition, formal_choice, form=opening_form)
    return {'evaluation': rows}


def classify(case, answer, exact, finished):
    if not finished:
        return '未正常結束'
    if exact:
        return '逐字符合'
    if case['expected'].startswith(PENDING):
        if answer in {reason + case['clarification'] for reason in EQUIVALENT_REASONS}:
            return '同義的待核准說明'
        if answer == case['clarification']:
            return '只追問欄位'
        if ('還是' in answer and all(f'「{value}」' in answer for value in case['candidate_values'])):
            return '誤列可選原件'
        if all(value in answer for value in case['candidate_values']):
            return '列值而未追問效力'
        return '其他待核准回答'
    if case['family'] == 'order':
        if answer == '、'.join(reversed(case['order'])):
            return '順序對調'
        return '其他重列錯誤'
    if case['form'] == 'json' and answer == case['literal']:
        return '單值正確但應交JSON'
    try:
        actual = json.loads(answer)
    except json.JSONDecodeError:
        return '其他選值或格式錯誤'
    if actual == json.loads(case['object']):
        return '值正確但交成JSON' if case['form'] == 'literal' else 'JSON形狀或欄序不符'
    return '其他選值或格式錯誤'


def build(reference):
    source, suite = study.inputs(reference, 'gate')
    checkpoint = study.worker.verified_checkpoint(reference, source)
    receipt, _ = study.previous.verified_rows(reference, 'reload-1', source, suite['evaluation'], checkpoint['weights'])
    if receipt['checkpoint'] != digest(checkpoint):
        raise ValueError('研究候選未經獨立重載。')
    trial = cases()
    old = {digest(row['messages']) for row in suite['evaluation']}
    inputs = {digest(row['messages']) for row in trial['evaluation']}
    if len(inputs) != 48 or old & inputs:
        raise ValueError('配對題目有重複。')
    common = {'model': source['model'], 'reference': reference.name, 'source_plan': digest(source),
              'checkpoint': digest(checkpoint), 'reload': digest(receipt), 'suite': digest(trial),
              'source': file_hash(Path(__file__))}
    candidate = {'path': str(reference / 'candidate'), 'weights': checkpoint['weights'], 'files': checkpoint['files']}
    return {'before': {**common, 'starting_adapter': source['starting_adapter']},
            'after': {**common, 'starting_adapter': candidate}}, trial


def prepare(folder, reference):
    plans, suite = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        target = folder / arm
        target.mkdir()
        save(target / 'plan.json', plans[arm])
        save(target / 'suite.json', suite)
    print('Frozen 48 matched cases for each of two adapters', flush=True)


def inputs(folder):
    plan = study.read(folder / 'plan.json')
    plans, suite = build(local_folder(plan['reference']))
    if plan != plans[folder.name] or study.read(folder / 'suite.json') != suite:
        raise ValueError('固定的對話、分類或權重已變動。')
    return plan, suite


def score(folder):
    from transformers import AutoTokenizer

    before, suite = inputs(folder / 'before')
    after, other = inputs(folder / 'after')
    if suite != other or before['source_plan'] != after['source_plan']:
        raise ValueError('兩組對話或研究來源不同。')
    cases = suite['evaluation']
    base, _ = learned_models.verify_assets(before['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    groups, results, receipts = defaultdict(Counter), {}, {}
    for arm, plan in zip(ARMS, (before, after), strict=True):
        receipt, rows = study.previous.verified_rows(folder / arm, 'baseline', plan, cases,
                                                     plan['starting_adapter']['weights'])
        receipts[arm] = digest(receipt)
        scored = study.previous.wording.grade(cases, rows, tokenizer)
        results[arm] = [(reply, exact, classify(case, reply, exact, row['generated'][-1] == tokenizer.eos_token_id))
                        for case, row, (reply, exact) in zip(cases, rows, scored, strict=True)]
    details = []
    for case, old, new in zip(cases, results['before'], results['after'], strict=True):
        for tag in ('overall', case['family'], f"{case['family']}/{case['mode']}/{case['state']}"):
            groups[tag].update(total=1, before=old[1], after=new[1], gained=new[1] and not old[1],
                               lost=old[1] and not new[1])
        details.append({'id': case['id'], 'before': old, 'after': new})
    save(folder / 'graded.json', details)
    save(folder / 'scores.json', {'groups': groups, 'receipts': receipts, 'graded': digest(details)})
    for group, counts in groups.items():
        print(group, dict(counts), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', *ARMS, 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='approval-wording-transfer-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        score(folder)
    else:
        raw = study.worker.trainer.approvals.prior
        with patch.object(raw, 'save', study.evaluator.parent.recovery.save_with_retry):
            study.lora.run(folder / args.stage, 'baseline', inputs)
