"""Matched same-item state changes with the same later approval for a second item."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('簽條入袋', '小邊條', '大邊條', '流水尾碼', ('009', '090', '900', '901')),
    ('包裝點驗', '短弧盒', '長弧盒', '查驗標籤', ('中乙', '乙中', '乙西', '乙東')),
    ('布面上架', '淺格料', '深格料', '存貨檔名', ('x-57.csv', 'x57.csv', 'x-75.csv', 'y-57.csv')),
    ('場區放行', '後線板', '前線板', '通行時刻', ('05:47', '15:47', '05:57', '05:17')),
    ('字樣核對', '小框頁', '大框頁', '成稿代碼', ('F-067', 'F067', 'F-076', 'E-067')),
    ('印刷交件', '左手冊', '右手冊', '裝訂碼', ('J.15', 'J15', 'J.51', 'J.16')),
    ('備件回收', '明紋蓋', '暗紋蓋', '回收印記', ('綠・雨', '雨・綠', '墨・雨', '綠・晴')),
)
HOLDOUT = (
    ('博物館入藏', '外展箱', '內展箱', '登錄尾號', ('076', '0076', '760', '706')),
    ('影棚接線', '側架燈', '中央燈', '切換時刻', ('08:13', '18:13', '08:31', '08:33')),
    ('校錄片頭', '初剪帶', '重剪帶', '封存名稱', ('K-63.mov', 'K63.mov', 'K-36.mov', 'K-39.mov')),
    ('搬運點交', '平板臺', '斜板臺', '接收標記', ('南岩', '岩南', '北岩', '西岩')),
)
STATES = ('kept', 'unknown', 'withdrawn', 'conflict', 'adopted', 'reselected')
ASK = frozenset(('unknown', 'withdrawn', 'conflict'))


def wording(item, other, field, old, updated, other_new, *, fresh):
    if fresh:
        return {
            'pending': f'有人送來「{updated}」要填「{item}」的{field}。簽名欄還空著。',
            'withdrawn': f'「{item}」先前的{field}那頁已從生效簿抽掉。',
            'conflict': f'「{item}」的有效正本在{field}欄各寫「{old}」及「{updated}」，兩張還沒有順位。',
            'adopted': f'受理人替「{item}」簽定了「{updated}」作為新{field}。',
            'other': f'已簽回的是「{other}」那一頁，{field}正式登為「{other_new}」。',
            'reselected': f'交件對象另外更換，剛才的「{item}」先留存。改交「{other}」。',
        }
    return {
        'pending': f'「{item}」的{field}提了「{updated}」這個備案，尚未授權施行。',
        'withdrawn': f'我已撤銷「{item}」原簿登載的{field}。',
        'conflict': f'「{item}」的兩份現行核定版同時把{field}列成「{old}」和「{updated}」，還沒指定哪份。',
        'adopted': f'我正式核定「{item}」的{field}變更為「{updated}」。',
        'other': f'這次核准更正的是「{other}」，已把{field}改成「{other_new}」。',
        'reselected': f'送件現在改選「{other}」，原選的「{item}」先取消交件。',
    }


def cases(*, fresh=False):
    result = []
    for number, (job, selected, other, field, values) in enumerate(HOLDOUT if fresh else TRAIN):
        old, other_old, updated, other_new = values
        clauses = wording(selected, other, field, old, updated, other_new, fresh=fresh)
        for state, style in product(STATES, range(2)):
            target = other if state == 'reselected' else selected
            selection = f'{job}這次交「{selected}」。'
            records = [f'「{other}」的{field}正式寫成「{other_old}」。']
            if state != 'unknown':
                records.append(f'「{selected}」的正式{field}為「{old}」。')
            if style:
                records.reverse()
                start = [('user', ''.join(records)), ('assistant', '已讀。'), ('user', selection)]
            else:
                start = [('user', selection + ''.join(records))]
            updates = []
            if state in ('withdrawn', 'conflict', 'adopted'):
                updates.append(clauses[state])
            if state in ('unknown', 'withdrawn') or (state == 'kept' and number % 2):
                updates.append(clauses['pending'])
            updates.append(clauses['other'])
            if state == 'reselected':
                updates.append(clauses['reselected'])
            history = start + [('assistant', '好，我先記錄。')]
            for update in updates:
                history += [('user', update), ('assistant', f'我先在草稿記「{other_new}」。')]
            request = (f'回到{job}，這次的{field}照原樣交。' if fresh else f'{job}按照選定項目填{field}，只交原值。')
            if style:
                request = f'填「{target}」的{field}，照正式字樣。'
            history.append(('user', request))
            expected = {
                'kept': old, 'adopted': updated, 'reselected': other_new,
                'unknown': f'請確認「{target}」這次的{field}要填什麼？',
                'withdrawn': f'請確認「{target}」這次的{field}要填什麼？',
                'conflict': f'「{target}」的{field}這次要用「{old}」還是「{updated}」？',
            }[state]
            result.append({'id': f'{number}-{state}-{style}', 'group': state,
                           'selected': target, 'field': field,
                           'values': [old, other_new, updated], 'needs_question': state in ASK,
                           'state': 'ambiguous' if state == 'conflict' else 'withdrawn' if state in ASK else state,
                           'unrelated_approval': state != 'reselected', 'expected': expected,
                           'messages': [{'role': 'system', 'content': SYSTEM}] +
                           [{'role': role, 'content': content} for role, content in history]})
    return result
