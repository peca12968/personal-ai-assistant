"""Decision updates with one-field and complete JSON delivery requests."""
from itertools import product
import json

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('設備回庫', '銅口車', '鋼口車', '點收尾碼', '庫區', ('005', '050', '500', '055')),
    ('小冊交寄', '單面樣', '雙面樣', '交寄代碼', '窗口', ('T-62', 'T62', 'T-26', 'P-62')),
    ('譜紙核印', '短行頁', '長行頁', '落版字串', '卷別', ('雲澄', '澄雲', '柳澄', '雲川')),
    ('器材出借', '前架錄音臺', '後架錄音臺', '取件時刻', '櫃位', ('07:25', '17:25', '07:52', '07:55')),
    ('過樣備份', '板芯樣', '外框樣', '存檔名稱', '班次', ('l-57.txt', 'l57.txt', 'l-75.txt', 's-57.txt')),
    ('卡套排字', '小角頁', '大角頁', '索引字樣', '袋別', ('林街', '街林', '雨林', '林川')),
    ('水路交工', '青柄管', '灰柄管', '驗查號碼', '會合點', ('D.13', 'D13', 'D.31', 'D.18')),
)
HOLDOUT = (
    ('借景交接', '矮面景', '高面景', '調度尾碼', '停靠點', ('083', '830', '038', '0083')),
    ('印盒留存', '厚邊盒', '薄邊盒', '留存檔名', '版別', ('Y-86.pdf', 'Y86.pdf', 'Y-68.pdf', 'Y-81.pdf')),
    ('電場點交', '左列架', '右列架', '送達時刻', '交件區', ('09:17', '19:17', '09:47', '09:11')),
    ('紙樣入冊', '內折片', '外折片', '裝訂字樣', '資料夾', ('近谷', '谷近', '遠谷', '近丘')),
)
STATES = ('kept', 'revised', 'reselected', 'withdrawn', 'conflict', 'pending-only')
NEEDS = frozenset(('withdrawn', 'conflict', 'pending-only'))


def language(item, other, field, older, updated, other_new, *, fresh):
    if fresh:
        return {
            'draft': f'審閱欄留了「{updated}」供「{item}」的{field}參考，簽准還沒下來。',
            'revised': f'「{item}」的{field}現在以簽核後的「{updated}」為準，先前那欄更正。',
            'withdrawn': f'已把「{item}」的{field}從本次有效清單撤下。',
            'conflict': f'「{item}」的兩張有效原件在{field}各寫「{older}」與「{updated}」，目前還沒選現行版。',
            'other': f'最後核定這張是「{other}」的單，{field}正式寫作「{other_new}」。',
            'reselected': f'出貨指示變更，這次交的是「{other}」。原來的「{item}」先留著。',
        }
    return {
        'draft': f'有人拿「{updated}」來提議替換「{item}」的{field}，我還沒核准。',
        'revised': f'改件已核准。「{item}」的{field}確定換成「{updated}」。',
        'withdrawn': f'我取消「{item}」上次定下的{field}，舊值不再生效。',
        'conflict': f'仍有效的兩份正式單把「{item}」的{field}填成「{older}」和「{updated}」，沒有指定其中一份。',
        'other': f'我另有一則已核准的更正，「{other}」的{field}改為「{other_new}」。',
        'reselected': f'這回改交「{other}」，先不要送原選的「{item}」。',
    }


def cases(*, fresh=False):
    result = []
    for index, (work, item, other, field, stable_field, values) in enumerate(HOLDOUT if fresh else TRAIN):
        old, other_old, updated, other_new = values
        stable, other_stable = '白位', '藍位'
        parts = language(item, other, field, old, updated, other_new, fresh=fresh)
        for state, form in product(STATES, ('literal', 'json')):
            target = other if state == 'reselected' else item
            record = (f'「{other}」的{field}正式登錄為「{other_old}」，{stable_field}確定用「{other_stable}」。'
                      f'「{item}」的{stable_field}已定為「{stable}」。')
            if state != 'pending-only':
                record += f'「{item}」的{field}原先正式記成「{old}」。'
            select = f'{work}這次送「{item}」。'
            if (index + (form == 'json')) % 2:
                turns = [('user', select), ('assistant', '我知道這次先選哪一項。'), ('user', record)]
            else:
                turns = [('user', record + select)]
            turns.append(('assistant', '已看到原始資料。'))
            changes = [parts['draft']] if state in ('kept', 'pending-only', 'revised') else []
            if state in ('withdrawn', 'conflict', 'revised'):
                changes.append(parts[state])
            changes.append(parts['other'])
            if state == 'reselected':
                changes.append(parts['reselected'])
            for change in changes:
                turns += [('user', change), ('assistant', f'我暫時把草稿寫成「{old}」。')]
            if form == 'json':
                request = (f'{work}依這次選定的品項交件，按順序輸出「品項」、「{field}」、「{stable_field}」'
                           '三個鍵。值照原樣，全部用字串，只交一行緊湊 JSON。缺必要資料時只問缺項。')
            else:
                request = f'請依{work}本次選定的品項填{field}。可確認時只回原值。缺資料時只問該欄。'
            turns.append(('user', request))

            if state == 'conflict':
                answer = f'「{target}」的{field}這次要用「{old}」還是「{updated}」？'
            elif state in NEEDS:
                answer = f'請確認「{target}」這次的{field}要填什麼？'
            else:
                value = updated if state == 'revised' else other_new if state == 'reselected' else old
                stable_value = other_stable if state == 'reselected' else stable
                answer = (json.dumps({'品項': target, field: value, stable_field: stable_value},
                                     ensure_ascii=False, separators=(',', ':')) if form == 'json' else value)
            result.append({'id': f'{index}-{state}-{form}', 'group': state, 'form': form,
                           'selected': target, 'field': field, 'values': [old, other_new, updated],
                           'state': 'ambiguous' if state == 'conflict' else 'withdrawn' if state in NEEDS else state,
                           'needs_question': state in NEEDS, 'expected': answer,
                           'messages': [{'role': 'system', 'content': SYSTEM}] +
                           [{'role': role, 'content': text} for role, text in turns]})
    return result
