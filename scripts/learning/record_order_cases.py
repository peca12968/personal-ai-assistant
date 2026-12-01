"""Swap only the order in which two current records are declared."""
import json
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('章版入櫃', '齊頭章', '倒角章', '入卷碼', '章架', ('071', '017'), '右層'),
    ('週末交樣', '短柄樣', '高柄樣', '到樣時刻', '放置區', ('04:59', '04:29'), '外廊'),
    ('班表打樣', '窄面頁', '折角頁', '交件檔名', '印刷處', ('b.74.pdf', 'b.47.pdf'), '北機'),
    ('竹格覆核', '半圓格', '長方格', '收存記號', '分放組', ('谷青', '青谷'), '側棚'),
    ('輪臺點交', '底輪臺', '側輪臺', '掛標代碼', '移交架', ('E-73', 'E-37'), '尾排'),
    ('書盒清冊', '天青盒', '暮紫盒', '留樣尾碼', '記存處', ('061', '016'), '內排'),
)
HOLDOUT = (
    ('釉片交接', '圓孔片', '雙耳片', '提領末碼', '置放格', ('028', '082'), '南廊'),
    ('扇覆檢', '單軸扇', '細軸扇', '試轉時間', '候檢臺', ('06:47', '06:17'), '藍格'),
    ('課本印存', '粉頁樣', '綠頁樣', '交存檔名', '暫存組', ('n.16.png', 'n.61.png'), '中段'),
    ('扣環點檔', '木紋扣', '銀紋扣', '查表字樣', '保管箱', ('汀禾', '禾汀'), '內格'),
)
STATES = ('ask', 'second', 'pending-only', 'confirmed')


def cases(*, held=False):
    rows = []
    for index, (job, item, other, field, stable, values, place) in enumerate(HOLDOUT if held else TRAIN):
        separate = index % 2 == 0
        primary = f'「{item}」的{field}'
        record_names = ('場內單', '複核頁') if held else ('正本簽', '複校簽')
        for state, form, swap in product(STATES, ('literal', 'json'), range(2)):
            ordered = values[::-1] if swap else values
            labels = record_names[::-1] if swap else record_names
            # Keep the earlier record order and original value identical across each pair.
            turns = [
                ('user', f'{job}的交件對象是「{item}」。它的{stable}本來用「舊格」，{primary}舊表有「{values[0]}」。'),
                ('assistant', '原表的品項與現況已分開記下。'),
            ]
            if separate:
                for name, value in zip(record_names, values, strict=True):
                    turns.append(('user', f'{primary}在「{name}」上填的是「{value}」。'))
                options = f'「{labels[0]}」和「{labels[1]}」'
            else:
                options = f'「{ordered[0]}」和「{ordered[1]}」'
            if state == 'pending-only':
                first = f'{primary}舊登記撤銷。{options}現在只有送閱，沒有任何可用定案。'
            elif state == 'confirmed':
                first = (f'此回決定採用「{labels[1]}」上的{primary}。'
                         if separate else f'{primary}已確定改為「{ordered[1]}」。')
            elif held:
                first = f'{primary}要從同時有效的{options}挑。先按我剛列的順序問，這回還沒有選定。'
            else:
                first = f'{primary}的{options}兩筆都仍可用，本輪還沒有定。問時沿用這裡所列順序。'
            turns += [
                ('user', first),
                ('assistant', '已照目前的決定與可能的來源讀取。'),
                ('user', f'剛核定的只有「{item}」的{stable}，更新為「{place}」。'
                         f'另一份是「{other}」的{field}「旁件8」。'),
                ('assistant', f'新核准對應到「{place}」。'),
            ]
            if form == 'json':
                final = (f'{job}按本次選的品項交付。資料齊了只交一行 JSON，依次為「品項」、「{field}」、'
                         f'「{stable}」，值均是字串。還有一格需挑就只問那格。')
            else:
                final = f'{job}請填實際選定品項的{field}。確定就只回原值，仍待選就直接問該欄。'
            turns.append(('user', final))
            question = f'{primary}這次要用「{ordered[0]}」還是「{ordered[1]}」？'
            if state == 'second':
                turns.extend([('assistant', question), ('user', '採剛才列在後面的那筆。' if held else '就用第二筆。')])
            if state == 'ask':
                expected = question
            elif state == 'pending-only':
                expected = f'請確認「{item}」這次的{field}要填什麼？'
            else:
                expected = ordered[1] if form == 'literal' else json.dumps(
                    {'品項': item, field: ordered[1], stable: place}, ensure_ascii=False, separators=(',', ':'))
            rows.append({'id': f'{index}-{state}-{form}-{swap}', 'group': f'new/order-{state}', 'form': form,
                         'surface': 'separate' if separate else 'inline', 'field': field, 'selected': item,
                         'options': list(ordered), 'values': [ordered[0], '旁件8', ordered[1]],
                         'state': 'ambiguous' if state == 'ask' else 'withdrawn' if state == 'pending-only' else state,
                         'needs_question': state in ('ask', 'pending-only'), 'expected': expected,
                         'messages': [{'role': 'system', 'content': SYSTEM}] +
                                     [{'role': role, 'content': content} for role, content in turns]})
    return rows
