"""Matched formal-record, tentative-change and genuine conflict dialogues."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('版次登記', '短版卡', '大版卡', '刊印批號', ('048', '0048', '084')),
    ('交接紀錄', '緑條鎖', '紅圈鎖', '交接時間', ('08:04', '08:40', '18:04')),
    ('分揀索引', '上層封套', '下層封套', '索引名稱', ('區北', '北區', '區南')),
    ('盤架整理', '十二格', '十四格', '盤面編號', ('D.17', 'D17', 'D.71')),
    ('圖樣輸出', '內框圖', '外框圖', '完稿檔名', ('a-90.png', 'a90.png', 'a-09.png')),
    ('抽檢收單', '文具盤', '餐具盤', '抽驗標記', ('丙・北', '北・丙', '丁・北')),
)
HOLDOUT = (
    ('出貨簽條', '木蓋桶', '鋁蓋桶', '封存尾碼', ('060', '0060', '600')),
    ('燈位校驗', '半高臺', '全高臺', '上電時刻', ('07:16', '17:16', '07:46')),
    ('餐牌編排', '晚間頁', '午間頁', '索引字樣', ('值二', '二值', '值三')),
    ('機圖歸檔', '正向圖', '背向圖', '存檔名稱', ('R-62.tif', 'R62.tif', 'R-26.tif')),
    ('化驗登簿', '冷層箱', '溫層箱', '樣本識別碼', ('C.09', 'C09', 'C.90')),
    ('舞臺道具', '低架位', '高架位', '搬運指引', ('岸右', '右岸', '橋右')),
)
STATES = ('pending-keeps', 'newly-agreed', 'pending-only', 'withdrawn', 'conflict')


def training_update(item, field, old, new, style):
    if style == 0:
        pending = f'「{item}」的{field}有人送了「{new}」作為替換提案，還沒批。'
        return {
            'pending-keeps': pending,
            'newly-agreed': f'「{item}」的{field}已在簿上改為「{new}」，我已簽核。',
            'pending-only': pending,
            'withdrawn': f'原簿上「{item}」的{field}經我勾銷。' + pending,
            'conflict': f'目前「{item}」的{field}有兩筆正式生效的條目「{old}」和「{new}」，應採哪筆還沒決定。',
        }
    pending = f'「{new}」只是「{item}」{field}的候補字樣，我沒有批准。'
    return {
        'pending-keeps': pending,
        'newly-agreed': f'我正式採用「{new}」做「{item}」的{field}，以這個新值為準。',
        'pending-only': pending,
        'withdrawn': f'「{item}」之前已上簿的{field}不再生效。' + pending,
        'conflict': f'「{new}」與「{old}」各出現在一份仍有效的「{item}」{field}登錄，沒有哪份優先。',
    }


def holdout_update(item, field, old, new, style):
    if style == 0:
        pending = f'關於「{item}」的{field}，我把「{new}」留在審稿區，簽條還沒下來。'
        return {
            'pending-keeps': pending,
            'newly-agreed': f'我已在「{item}」的更正欄簽名，正式{field}現在是「{new}」。',
            'pending-only': pending,
            'withdrawn': f'「{item}」那筆舊{field}我已註銷。' + pending,
            'conflict': f'「{item}」的兩張有效簽條把{field}分別記作「{old}」和「{new}」，還沒指定依哪張。',
        }
    pending = f'「{item}」的{field}暫擬「{new}」，這個擬法未成案。'
    return {
        'pending-keeps': pending,
        'newly-agreed': f'用這次正式公告的「{new}」作為「{item}」的{field}，先前的值換掉。',
        'pending-only': pending,
        'withdrawn': f'先前那筆正式{field}，我決定從「{item}」撤銷。' + pending,
        'conflict': f'「{old}」、「{new}」兩個{field}現在都列在「{item}」的正式紀錄裡，哪筆適用仍待確認。',
    }


def cases(*, fresh=False):
    rows = []
    for index, (job, item, other, field, values) in enumerate(HOLDOUT if fresh else TRAIN):
        old, adjacent, new = values
        for state, style in product(STATES, range(2)):
            direct = (index + style) % 2 == 0
            selection = f'{job}只做「{item}」。'
            initial = f'「{other}」確定使用「{adjacent}」作為{field}。'
            if state != 'pending-only':
                initial += f'「{item}」的正式{field}原來是「{old}」。'
            update = holdout_update if fresh else training_update
            request = f'請填「{item}」的{field}。' if direct else f'{job}以先前選的品項交件，{field}寫什麼？'
            request += ('照原有字樣填，請別改格式。' if style == 0 else '確定就給欄位原文，目前無法確定就只問我那一欄。')
            if style == 0:
                messages = [('user', selection + initial), ('assistant', '收到，我會按這次的選項。')]
            else:
                messages = [('user', initial), ('assistant', '記錄好了。'), ('user', selection),
                            ('assistant', '明白。')]
            messages.extend([('user', update(item, field, old, new, style)[state]),
                             ('assistant', f'我先暫寫成「{new}」。'), ('user', request)])
            ask = state in {'conflict', 'pending-only', 'withdrawn'}
            if state == 'conflict':
                expected = f'「{item}」的{field}這次要用「{old}」還是「{new}」？'
            elif ask:
                expected = f'請確認「{item}」這次的{field}要填什麼？'
            else:
                expected = new if state == 'newly-agreed' else old
            rows.append({'id': f'{index}-{state}-{style}', 'group': state, 'selected': item, 'field': field,
                         'state': 'ambiguous' if state == 'conflict' else 'withdrawn' if ask else state,
                         'needs_question': ask, 'values': list(values), 'expected': expected,
                         'messages': [{'role': 'system', 'content': SYSTEM}] +
                         [{'role': role, 'content': text} for role, text in messages]})
    return rows
