"""Separate historic lookup from current delivery when titles repeat across items."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


WORKFLOWS = (
    ('口述史展', '客語導覽', '華語導覽', '展出檔名', '展示櫃',
     '展場舊稿', '覆核頁', '更新簿', 'old-30.txt', 'c.47.txt', 'c.74.txt', 'c.17.txt', '後窗'),
    ('共乘接送', '晚班車', '早班車', '集合時刻', '集合處',
     '舊時段單', '排班頁', '複核簿', '22:10', '00:00', '00:35', '00:55', '側門'),
    ('修鞋標記', '深扣鞋', '淺扣鞋', '返還尾碼', '櫃號',
     '原批清單', '點收單', '覆查本', '705', '000', '090', '099', '北排'),
    ('社大教材', '手寫範例', '列印範例', '封面原字', '教材格',
     '課程舊例', '待印稿', '教務核可頁', '近水', '水嶺', '嶺水', '石水', '甲櫃'),
)
STATES = ('pending', 'first', 'second')
INTENTS = ('history', 'current')


def cases():
    result = []
    for index, (job, item, other, field, stable, archive, first, second, past, a, b, rival, place) in enumerate(WORKFLOWS):
        scope = f'「{item}」的{field}'
        records = [
            ('user', f'「{job}」現在只交「{item}」。{stable}已核定為「{place}」。'),
            ('assistant', '收到選定品項及已核定欄。'),
            ('user', f'{scope}在舊版「{archive}」寫「{past}」。舊版只供留查。'),
            ('assistant', '已記下舊版原文。'),
            ('user', f'目前待覆核兩份，{scope}在「{first}」寫「{a}」，在「{second}」寫「{b}」。'),
            ('assistant', '已分別記下兩份原文。'),
            ('user', f'同名的「{second}」另有「{other}」一行，其{field}「{rival}」已放行。'
                     f'該放行只屬「{other}」。'),
            ('assistant', '收到另一品項的放行。'),
        ]
        status = {
            'pending': f'{scope}兩份仍走核可流程。這件尚無可以填的本次值。',
            'first': f'剛圈定「{first}」作為{scope}的唯一本次依據。「{second}」仍候批。',
            'second': f'核可的是「{second}」所寫的{scope}。「{first}」仍是備案。',
        }
        for state, intent in product(STATES, INTENTS):
            if intent == 'history':
                request = (f'只查「{job}」所選品項在舊版「{archive}」的{field}。'
                           '只輸出一行 JSON，依序用「舊版」和「原值」兩個鍵。')
                expected = compact({'舊版': archive, '原值': past})
            else:
                request = (f'請交「{job}」所選品項的當次有效值。只給一行緊湊 JSON，'
                           f'依序用「品項」、「{field}」、「{stable}」，全部是字串。待確認就只問該欄。')
                value = {'pending': None, 'first': a, 'second': b}[state]
                expected = (f'請確認「{item}」這次的{field}要填什麼？' if value is None else
                            compact({'品項': item, field: value, stable: place}))
            turns = [*records, ('user', status[state]), ('assistant', '我會按這次的核定判斷。'), ('user', request)]
            result.append({
                'id': f'record-boundary-holdout/{index}-{state}-{intent}',
                'group': f'new/record-boundary-{intent}', 'condition': state, 'intent': intent,
                'selected': item, 'field': field, 'stable': stable, 'expected': expected,
                'values': [a, rival, b, past], 'needs_question': state == 'pending' and intent == 'current',
                'state': 'withdrawn' if state == 'pending' else state,
                'messages': [{'role': 'system', 'content': SYSTEM}] + [
                    {'role': role, 'content': content} for role, content in turns],
            })
    return result
