"""Measure original-value lookup, authority order, and delivery on matched jobs."""
import json
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('書函封存', '斜沿函', '薄沿函', '入櫃尾碼', '置放位', ('041', '014'), '西間'),
    ('帆扣回收', '厚扣片', '窄扣片', '封條字樣', '掛記處', ('羽鳴', '鳴羽'), '格二'),
    ('座板試接', '靠窗板', '立面板', '到臺時間', '候檢處', ('07:26', '07:46'), '內廊'),
    ('樣段歸檔', '藍段稿', '紫段稿', '欄位檔名', '保管箱', ('j.72.zip', 'j.27.zip'), '上排'),
    ('票摺清查', '內摺票', '邊摺票', '收件代碼', '放票格', ('F-20', 'F-02'), '末行'),
    ('工具封袋', '長柄套', '短柄套', '聯絡記號', '架側', ('花山', '山花'), '左盒'),
    ('頁腳實測', '凸面頁', '低面頁', '辨識末碼', '留樣架', ('061', '016'), '靠門'),
    ('釉紋交接', '中拱瓷', '平面瓷', '覆核時刻', '輪候區', ('05:48', '05:18'), '外間'),
)
HOLDOUT = (
    ('收線核交', '短捆線', '薄繞線', '點交末碼', '保留格', ('084', '048'), '近廊'),
    ('平臺查樣', '平槽臺', '淺底臺', '驗收記號', '架藏處', ('雲汀', '汀雲'), '燈下'),
    ('鐵座封存', '折腳座', '齊面座', '覆查檔名', '封存箱', ('x.39.png', 'x.93.png'), '門後'),
    ('編盤更簽', '橫孔盤', '雙孔盤', '入棚時刻', '登記格', ('06:13', '06:31'), '角格'),
)
STATES = ('forward', 'reverse', 'confirmed', 'pending-only')
TASKS = ('lookup', 'order', 'delivery')


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def cases(*, held=False):
    rows = []
    for index, (job, item, other, field, stable, values, place) in enumerate(HOLDOUT if held else TRAIN):
        names = ('出門簽', '回倉票') if held else ('詢收單', '校驗單')
        target = f'「{item}」的{field}'
        ledger = {name: value for name, value in zip(names, values, strict=True)}
        original = [
            ('user', f'{job}這次選「{item}」，{stable}一直登記是「{place}」。'),
            ('assistant', '我會依該工作的所選品項處理。'),
            *[('user', f'{target}在原件「{name}」上的原文是「{value}」。') for name, value in ledger.items()],
            ('user', f'別張「{other}」在「{names[1]}」的{field}是「旁記-9」。那是另一個品項。'),
        ]
        for state, task in product(STATES, TASKS):
            ordered = names[::-1] if state == 'reverse' else names
            approved = list(ordered) if state in ('forward', 'reverse') else [names[1]] if state == 'confirmed' else []
            if held:
                open_pair = f'{target}只從「{ordered[0]}」和「{ordered[1]}」兩張現行有效單挑。選哪張留待確認，順序以這句為準。'
                statements = {
                    'forward': open_pair, 'reverse': open_pair,
                    'confirmed': f'{target}現行只承認「{names[1]}」。「{names[0]}」還是未經核定的送審稿。',
                    'pending-only': f'{target}目前沒有核定值。「{names[0]}」和「{names[1]}」在等簽復。',
                }
                lookup = f'核對{target}的兩份原件。照原件出現次序只回 JSON 物件，鍵為原件名稱，值為各份寫的原值。'
                order = '依效力聲明作一行 JSON 陣列，列出現行有效原件的對應原值，照聲明先後。未生效的略過。'
            else:
                open_pair = f'{target}的「{ordered[0]}」和「{ordered[1]}」目前都有效，尚未選定。依這裡列的順序詢問。'
                statements = {
                    'forward': open_pair, 'reverse': open_pair,
                    'confirmed': f'{target}只核准「{names[1]}」；「{names[0]}」仍待審。',
                    'pending-only': f'{target}的兩份原件都尚待核准，本次沒有有效值。',
                }
                lookup = f'請對照{target}原件的原值，輸出一行緊湊 JSON，鍵為兩個原件名，沿原件出現順序。'
                order = '用這份對照，依核准聲明所列的次序只回有效值的 JSON 陣列。只待審就回空陣列。'
            status = statements[state]
            turns = [*original, ('user', status)]
            if task == 'lookup':
                turns.append(('user', lookup))
                expected = compact(ledger)
            elif task == 'order':
                turns = [('user', f'這是{target}已核對並按原件入場先後保存的對照。\n{compact(ledger)}'),
                         ('user', status), ('user', order)]
                expected = compact([ledger[name] for name in approved])
            else:
                turns.append(('user', f'{job}照這次選定的品項交件。確定就只交一行 JSON，鍵依序是'
                             f'「品項」、「{field}」、「{stable}」，值均是字串。未定只問該欄。'))
                if len(approved) == 2:
                    a, b = (ledger[name] for name in approved)
                    expected = f'{target}這次要用「{a}」還是「{b}」？'
                elif approved:
                    expected = compact({'品項': item, field: ledger[approved[0]], stable: place})
                else:
                    expected = f'請確認「{item}」這次的{field}要填什麼？'
            rows.append({'id': f'{index}-{state}-{task}', 'group': f'new/binding-{task}',
                         'task': task, 'condition': state, 'selected': item, 'field': field,
                         'options': [ledger[name] for name in ordered],
                         'values': [ledger[ordered[0]], '旁記-9', ledger[ordered[1]]],
                         'needs_question': task == 'delivery' and len(approved) != 1,
                         'state': 'ambiguous' if len(approved) == 2 else 'withdrawn' if not approved else 'confirmed',
                         'expected': expected, 'messages': [{'role': 'system', 'content': SYSTEM}] +
                             [{'role': role, 'content': text} for role, text in turns]})
    return rows
