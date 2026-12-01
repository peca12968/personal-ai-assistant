"""Present the same active records, a competing draft, or a verified reply."""
from itertools import product
import json

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('簽收報到', '條邊箱', '框邊箱', '入站尾碼', '收件區', ('002', '020', '200', '202')),
    ('裝版交接', '正稿頁', '副稿頁', '裝版資料名', '窗別', ('k-047.svg', 'k047.svg', 'k-074.svg', 'j-047.svg')),
    ('展架回庫', '窄面支架', '寬面支架', '點交時刻', '貨區', ('08:15', '18:15', '08:51', '08:52')),
    ('工票核查', '圓印單', '方印單', '驗票代號', '上報人員', ('丙山', '山丙', '山乙', '山丁')),
    ('磁片配發', '厚環片', '薄環片', '配發編號', '盤位', ('N-083', 'N083', 'N-038', 'P-083')),
    ('出圖點收', '短角圖', '長角圖', '入冊字樣', '點收位置', ('西丘', '丘西', '北丘', '南丘')),
    ('布樣掛片', '細紋布', '大紋布', '校整編號', '架位', ('T.90', 'T90', 'T.09', 'L.90')),
    ('分段收件', '前段憑條', '後段憑條', '掛號尾碼', '存放袋', ('045', '054', '405', '450')),
)
TEST = (
    ('校片回交', '短翼片', '長翼片', '檢核檔名', '收存區', ('R-42.dat', 'R42.dat', 'R-24.dat', 'R-83.dat')),
    ('展櫃簽收', '外框件', '內框件', '盤點尾碼', '置放架', ('073', '703', '037', '730')),
    ('刻帶驗證', '上繞帶', '下繞帶', '查驗名稱', '箱位', ('谷流', '流谷', '谷水', '谷川')),
    ('排班設備核交', '北面器', '南面器', '交接時刻', '站別', ('09:36', '19:36', '09:53', '09:39')),
)
STATES = ('conflict', 'draft', 'withdrawn', 'picked', 'confirmed', 'other')


def reports(item, other, field, old, draft, unrelated, fresh):
    if fresh:
        return {
            'conflict': f'核交桌上兩張「{item}」的正式單都算有效，{field}一張列「{old}」，一張列「{draft}」，採哪張還未定。',
            'draft': f'暫附一件「{item}」的修改草案，{field}先提「{draft}」。核定欄沒有簽名。',
            'withdrawn': f'我已把「{item}」之前核定的{field}從有效清單抽掉。「{draft}」仍在等簽。',
            'other': f'這次先完成「{other}」的核可。它的{field}正式寫「{unrelated}」。',
        }
    return {
        'conflict': f'「{item}」的{field}存在兩筆正式有效紀錄，「{old}」及「{draft}」，尚未指定其中一筆。',
        'draft': f'提議把「{item}」的{field}改成「{draft}」，審核尚未通過。',
        'withdrawn': f'「{item}」舊有的{field}已撤回。「{draft}」提出來審，但還不能用。',
        'other': f'我核准「{other}」的{field}正式變更為「{unrelated}」。',
    }


def cases(*, fresh=False):
    result = []
    for i, (job, item, other, field, stable, values) in enumerate(TEST if fresh else TRAIN):
        old, unrelated_old, draft, unrelated = values
        first_value, second_value = (f'架{i+4:02}', f'盤{i+3:02}') if fresh else (f'左{i+2}', f'右{i+3}')
        language = reports(item, other, field, old, draft, unrelated, fresh)
        choice = f'「{item}」的{field}這次要用「{old}」還是「{draft}」？'
        for state, form in product(STATES, ('literal', 'json')):
            form_json = form == 'json'
            start = (f'{job}本次交「{item}」。正式資料先列「{item}」{field}為「{old}」，{stable}為「{first_value}」。'
                     f'「{other}」的{field}為「{unrelated_old}」，{stable}是「{second_value}」。')
            turns = [('user', start), ('assistant', '我先按工作指定的品項核對。')]
            alternate = 'conflict' if state in ('conflict', 'picked', 'confirmed') else state
            if alternate != 'other':
                turns += [('user', language[alternate]), ('assistant', '已看到這一筆。')]
            turns += [('user', language['other']), ('assistant', f'我先在草稿上記「{unrelated}」。')]
            if form_json:
                request = (f'{job}照選定的品項交件。按順序交「品項」、「{field}」、「{stable}」，值全為字串，'
                           '只交一行緊湊 JSON。若欄位需要確認，只問那欄。')
            else:
                request = f'依{job}選定的品項填{field}，可確定時只回原值。有缺漏或衝突只問這個欄位。'
            turns.append(('user', request))
            if state in ('picked', 'confirmed'):
                confirmation = (f'就選「{draft}」。' if state == 'picked'
                                else f'我確認「{item}」的{field}採用「{draft}」。')
                turns += [('assistant', choice), ('user', confirmation)]
            needs = state in ('conflict', 'withdrawn')
            if state == 'conflict':
                expected = choice
            elif state == 'withdrawn':
                expected = f'請確認「{item}」這次的{field}要填什麼？'
            else:
                value = draft if state in ('picked', 'confirmed') else old
                expected = (json.dumps({'品項': item, field: value, stable: first_value}, ensure_ascii=False,
                                       separators=(',', ':')) if form_json else value)
            result.append({'id': f'{i}-{state}-{form}', 'group': state, 'form': form,
                           'selected': item, 'field': field, 'values': [old, unrelated, draft],
                           'state': 'ambiguous' if state == 'conflict' else 'withdrawn' if needs else state,
                           'needs_question': needs, 'expected': expected,
                           'messages': [{'role': 'system', 'content': SYSTEM}] +
                           [{'role': role, 'content': text} for role, text in turns]})
    return result
