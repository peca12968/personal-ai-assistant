"""Paired natural ways to state the same decision, using separate train and test domains."""
from itertools import product
from random import Random

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('架位登錄', '黑框位', '銀框位', '架位編號', ('W-014', 'W014', 'W-041')),
    ('光譜採樣', '透明槽', '琥珀槽', '儲存字樣', ('長南', '南長', '北岸')),
    ('布片入冊', '平紋片', '格紋片', '色樣代碼', ('064', '0064', '640')),
    ('車間展架', '右側架', '左側架', '到貨時刻', ('06:25', '16:25', '06:52')),
    ('雨槽輪替', '乙式槽', '甲式槽', '出件代碼', ('J06', 'J-06', 'J60')),
    ('作業簿裝釘', '硬封面', '布封面', '刊頭標題', ('晴谷', '雨山', '薄海')),
)
HOLDOUT = (
    ('光圈檢測', '細光環', '寬光環', '比對字串', ('A.08', 'A08', 'A.80')),
    ('包材收驗', '雙層袋', '三層袋', '驗收尾碼', ('031', '31', '310')),
    ('紙型複核', '方角樣', '圓角樣', '折線長度', ('0.4cm', '04cm', '4.0cm')),
    ('箱號盤點', '低窗箱', '高窗箱', '登記檔名', ('P-84.txt', 'P84.txt', 'P-48.txt')),
    ('場刊排字', '鳶尾頁', '風鈴頁', '頁面名稱', ('疏葉', '疏林', '青林')),
    ('交接抽驗', '東閘位', '南廊位', '交接時刻', ('05:09', '15:09', '05:59')),
)
STATES = ('withdrawn', 'unknown', 'unchanged', 'other-agreed')
MISSING = frozenset(('withdrawn', 'unknown'))


def phrasing(style, field, item, other, proposal, *, fresh):
    if fresh and style == 0:
        return (
            f'「{item}」沿用中的{field}已經被我從正式案卷刪掉。',
            f'「{proposal}」只是送來讓我審的「{item}」{field}，簽准尚未完成。',
            f'已通過的是「{other}」的{field}修訂，正式登上「{proposal}」。',
            '若有尚未定案的欄位，只請我補那一欄。',
        )
    if fresh:
        return (
            f'我取消先前生效的「{item}」{field}，那筆現已無效。',
            f'關於「{item}」的{field}，先收下「{proposal}」這個建議，沒有正式採用。',
            f'這回正式生效的是「{other}」的{field}「{proposal}」。',
            '有明確定案時交原樣值，缺正式值時只問這個欄位。',
        )
    if style == 0:
        return (
            f'我已撤回「{item}」先前的{field}。',
            f'有人提議把「{item}」的{field}改成「{proposal}」，尚未核准。',
            f'已核准的更正是「{other}」的{field}改為「{proposal}」。',
            '有已確認的值就只答值，還沒確認就只問該欄。',
        )
    return (
        f'「{item}」先前登載的{field}由我作廢。',
        f'現有人送簽「{proposal}」作為「{item}」的{field}，目前仍在等待審議。',
        f'審完確定更動的是「{other}」，新{field}為「{proposal}」。',
        '缺資料時問我這一欄的有效值即可。',
    )


def cases(*, fresh=False):
    rows = []
    for index, (job, left, right, field, values) in enumerate(HOLDOUT if fresh else TRAIN):
        for rotation, state, style in product(range(2), STATES, range(2)):
            item, other = (left, right) if not rotation else (right, left)
            before, other_value = values[:2] if not rotation else values[1::-1]
            proposal = before if (index + rotation) % 3 == 1 else values[2]
            revoke, pending, approved, request_hint = phrasing(style, field, item, other, proposal, fresh=fresh)
            primary = f'「{item}」原定的{field}是「{before}」。'
            secondary = f'「{other}」的{field}正式登錄為「{other_value}」。'
            first = f'{job}這回只用「{item}」。' + secondary
            if state != 'unknown':
                first += primary
            update = {'withdrawn': revoke + pending, 'unknown': pending, 'unchanged': pending,
                      'other-agreed': approved}[state]
            messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': first},
                        {'role': 'assistant', 'content': '我已記住這回選的是哪一項。'},
                        {'role': 'user', 'content': update},
                        {'role': 'assistant', 'content': '我先照送審資料填。' if rotation else '已讀到更新。'}]
            question = f'照原先選的項目填{job}的{field}。'
            explicit = (index + rotation) % 2 == 0
            if explicit:
                question += request_hint
            else:
                question += '請保持登記格式。' if style else '請照本次實際確認的資料交付。'
            messages.append({'role': 'user', 'content': question})
            ask = state in MISSING
            expected = f'請確認「{item}」這次的{field}要填什麼？' if ask else before
            rows.append({'id': f'{index}-{rotation}-{state}-{style}', 'group': state,
                         'state': 'withdrawn' if ask else state, 'style': style,
                         'selected': item, 'field': field, 'values': [before, other_value, proposal],
                         'needs_question': ask, 'explicit': explicit, 'expected': expected, 'messages': messages})
    Random(20261126).shuffle(rows)
    return rows
