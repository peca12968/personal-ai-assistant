"""Scope and authority contrasts in literal and structured delivery."""
import json
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('片袋換簽', '疏線袋', '密線袋', '追查碼', '櫃格', ('024', '204', '042', '420')),
    ('工車核對', '立柱車', '盤底車', '進棚時刻', '等待區', ('08:17', '18:17', '08:47', '08:14')),
    ('拍樣封存', '水紋樣', '旋紋樣', '回存檔名', '保管組', ('Q1.6.zip', 'Q16.zip', 'Q6.1.zip', 'B1.6.zip')),
    ('石紋整理', '下邊片', '上邊片', '採記名', '分類箱', ('松壑', '松崗', '壑松', '杉谷')),
    ('印章清冊', '萬字章', '簡面章', '登帳代字', '收放臺', ('H.79', 'H79', 'H.97', 'M.79')),
    ('巢框回收', '橢圓框', '六輪框', '鎖牌末碼', '去向區', ('073', '370', '037', '730')),
    ('布令點交', '風扣布', '雨扣布', '交回時間', '置物箱', ('06:28', '16:28', '06:58', '06:25')),
    ('稜窗修樣', '淺角窗', '直角窗', '上架字樣', '包裝組', ('遠墩', '遠臺', '墩遠', '近墩')),
)
HOLDOUT = (
    ('踏板建檔', '側盤板', '斜葉板', '吊領尾碼', '掛牌區', ('059', '590', '095', '509')),
    ('選圖出樣', '試染版', '退墨版', '交接檔名', '收料位', ('L.38.png', 'L38.png', 'L.83.png', 'M.38.png')),
    ('宴廳收扣', '雲弧扣', '長平扣', '到站時刻', '候車亭', ('04:16', '14:16', '04:46', '04:19')),
    ('用色備查', '霧漆槽', '薄油槽', '讀檔字樣', '調樣庫', ('伏月', '久月', '月伏', '伏竹')),
    ('袋線重排', '尖紋套', '雙彎套', '提貨代碼', '月臺', ('K.25', 'K25', 'K.52', 'V.25')),
)
STATES = ('adopted', 'pending-only', 'conflict', 'current', 'withdrawn')


def cases(*, held=False):
    rows = []
    for index, (job, item, other, field, stable, values) in enumerate(HOLDOUT if held else TRAIN):
        old, different, proposal, unrelated = values
        place = f'南格-{index+17}' if held else f'甲格-{index+2}'
        for state, form in product(STATES, ('literal', 'json')):
            known = state != 'pending-only'
            target = f'「{item}」的{field}'
            other_target = f'「{other}」的{field}'
            first = (f'{job}的對外交件只有「{item}」，它的{stable}列在「{place}」。'
                     f'內部附帶「{other}」的那欄是「{different}」。' if held else
                     f'{job}先指定「{item}」。它的{stable}核定「{place}」，'
                     f'{other_target}另有紀錄「{different}」。')
            if known:
                first += f'{target}此前的正式值是「{old}」。'
            proposed = (f'有人遞交「{proposal}」來替換{target}，主管還沒批下。' if held else
                        f'{target}有新案「{proposal}」，目前只先送閱。')
            if held:
                changes = {
                    'adopted': f'剛收到採用通知。前面送閱那案，{target}正式改作「{proposal}」，請依這筆。',
                    'conflict': f'場內兩張仍生效的印單都指{target}，一張填「{proposal}」，'
                                f'另一張填「{old}」。眼前這件還沒有選定用哪張。',
                    'withdrawn': f'舊單的{target}已失效。送來的修正稿也沒批，這件要等重新核可。',
                }
                neighbor = f'另一個品項剛覆核完：{other_target}的新核定值為「{unrelated}」。'
            else:
                changes = {
                    'adopted': f'覆核有結果了，送審的「{proposal}」現在正式採為{target}。',
                    'conflict': f'{target}目前的兩張正式原單分別寫「{old}」與「{proposal}」，'
                                '兩張都有效，這次還沒決定哪份優先。',
                    'withdrawn': f'{target}的原核定已取消。新案仍待審，這次還沒有正式值。',
                }
                neighbor = f'補一下，不是這次交件的那個。已核准{other_target}改用「{unrelated}」。'
            turns = [('user', first), ('assistant', '已讀到選定的品項與分開登錄的欄位。'),
                     ('user', proposed), ('assistant', '已記下送審案的原值與狀態。')]
            if state in changes:
                turns.extend([('user', changes[state]), ('assistant', '已看到新的狀態。')])
            turns.extend([('user', neighbor), ('assistant', '收到另一品項的新紀錄。')])
            if form == 'literal':
                request = f'{job}按原先選定的品項，這次的{field}應寫什麼？能確定就只回原值。'
            else:
                request = (f'{job}用實際選定的品項交件，按「品項」、「{field}」、「{stable}」依序輸出一行'
                           '緊湊 JSON，全部值為字串。還欠決定就只問需要決定的那格。')
            turns.append(('user', request))
            ask = state in ('pending-only', 'conflict', 'withdrawn')
            options = (proposal, old) if held else (old, proposal)
            if state == 'conflict':
                expected = f'{target}這次要用「{options[0]}」還是「{options[1]}」？'
            elif ask:
                expected = f'請確認「{item}」這次的{field}要填什麼？'
            else:
                value = proposal if state == 'adopted' else old
                expected = value if form == 'literal' else json.dumps(
                    {'品項': item, field: value, stable: place}, ensure_ascii=False, separators=(',', ':'))
            rows.append({'id': f'{index}-{state}-{form}', 'group': f'new/rehearsal-{state}', 'form': form,
                         'field': field, 'selected': item, 'options': list(options), 'values': [old, unrelated, proposal],
                         'state': 'ambiguous' if state == 'conflict' else 'withdrawn' if ask else state,
                         'expected': expected, 'needs_question': ask,
                         'messages': [{'role': 'system', 'content': SYSTEM}] +
                         [{'role': role, 'content': text} for role, text in turns]})
    return rows
