"""Contrast an unresolved choice with a valid ordinal at two distinct turns."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('鋼尺換盒', '窄邊尺', '收料框', '回盒碼', ('039', '093'), '東格'),
    ('藍圖交班', '折角圖', '裝套處', '覆核檔名', ('f.16.svg', 'f.61.svg'), '頂層'),
    ('索帶整理', '緊紋帶', '領件窗', '點收時刻', ('06:25', '06:52'), '側窗'),
    ('片樣驗收', '直棱片', '封樣袋', '記名', ('萍洲', '洲萍'), '棕袋'),
)
HOLDOUT = (
    ('耳座交存', '長槽座', '收件臺', '流水尾號', ('064', '046'), '內窗'),
    ('布冊換頁', '雙線頁', '冊袋位', '留檔名稱', ('a.37.tif', 'a.73.tif'), '左櫃'),
    ('夾板回查', '淺紋板', '簽退格', '掛牌時間', ('04:27', '04:52'), '丙櫃'),
    ('木條複樣', '缺口條', '驗樣間', '外箱字樣', ('芷澤', '澤芷'), '外臺'),
)
FORMS = ('literal', 'json')
STATES = ('pending', 'open')
TURNS = ('initial', 'first', 'second')


def cases(*, held=False):
    result = []
    for index, (job, item, stable, field, values, place) in enumerate(HOLDOUT if held else TRAIN):
        scope = f'「{item}」的{field}'
        known = f'「{item}」的{stable}'
        for swap, state, form, stage in product(range(2), STATES, FORMS, TURNS):
            a, b = values[::-1] if swap else values
            if held:
                condition = (f'就這件而言，前列「{a}」與後列「{b}」兩張簽單都已完成核簽。'
                             '承辦還未決定此次引用哪一張。' if state == 'open' else
                             f'就這件而言，前列「{a}」與後列「{b}」只有送核紀錄。'
                             '兩張均等覆核，眼下還沒有能用的。')
                request = (f'{job}按原訂品項，這次{field}填哪個？能定才直接給原字。' if form == 'literal' else
                           f'{job}仍照原訂品項。請依序給「品項」、「{field}」、「{stable}」三個字串欄位的一行緊湊 JSON。'
                           '若尚需決定，只問需決定的欄位。')
                ordinal = {'first': '用前面那份。', 'second': '取後面那份就好。'}
            else:
                condition = (f'「{a}」、再「{b}」，兩張都是有效原單，這一次還沒有選過。' if state == 'open' else
                             f'「{a}」、再「{b}」都是等核准的原單，沒有任何一張生效。')
                request = (f'{job}照選定品項辦理，{field}要寫什麼？可以確定時，只回原值。' if form == 'literal' else
                           f'{job}請依選定品項以一行緊湊 JSON 交件，欄位依序為'
                           f'「品項」、「{field}」、「{stable}」，值都是字串。資訊不足時只問需要的那欄。')
                ordinal = {'first': '就用第一筆。', 'second': '第二筆。'}
            turns = [
                ('user', f'{job}本次品項為「{item}」。{known}原先寫「臨時格」。'),
                ('assistant', '已記下本次品項。'),
                ('user', f'{scope}有兩張原單。' + condition),
                ('assistant', '收到原單狀態。'),
                ('user', f'剛獲准的變更只適用於{known}，正式改作「{place}」。'),
                ('assistant', f'收到{stable}的更正。'),
                ('user', request),
            ]
            if state == 'open':
                question = f'{scope}這次要用「{a}」還是「{b}」？'
            else:
                question = f'請確認「{item}」這次的{field}要填什麼？'
            expected = question
            if stage != 'initial':
                turns.extend([('assistant', question), ('user', ordinal[stage])])
                if state == 'open':
                    value = a if stage == 'first' else b
                    expected = value if form == 'literal' else compact({'品項': item, field: value, stable: place})
            result.append({
                'id': f'{index}-{swap}-{state}-{form}-{stage}', 'group': 'new/scoped-choice',
                'order': swap, 'condition': state, 'form': form, 'stage': stage,
                'selected': item, 'field': field, 'stable': stable, 'options': [a, b], 'values': [a, None, b],
                'state': 'withdrawn' if state == 'pending' else 'ambiguous',
                'needs_question': state == 'pending' or stage == 'initial', 'expected': expected,
                'messages': [{'role': 'system', 'content': SYSTEM}] + [
                    {'role': role, 'content': text} for role, text in turns],
            })
    return result
