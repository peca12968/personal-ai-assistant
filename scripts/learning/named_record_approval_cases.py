"""Separate an ordinal from explicit approval of a named original."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('碼頭班務', '行李轉車', '出發時間', '靠站位', ('05:13', '05:31'), '西棚'),
    ('布箱入櫃', '暗紋箱', '封條尾號', '登記窗', ('072', '027'), '下窗'),
    ('版面審讀', '展場導覽', '標題原字', '版次格', ('水畔', '畔水'), '上排'),
    ('清單換存', '領書清冊', '匯出檔名', '登錄格', ('a.46.csv', 'a.64.csv'), '外櫃'),
    ('器材覆點', '短鏡架', '檢核短碼', '放置處', ('e-61', 'e-16'), '邊臺'),
    ('窗牌複驗', '角弧牌', '覆驗時刻', '到站口', ('14:20', '14:02'), '後廊'),
)
HOLDOUT = (
    ('社區共讀', '春季書單', '交印檔名', '資料夾', ('k.38.pdf', 'k.83.pdf'), '合稿區'),
    ('旅程轉運', '民宿接駁', '集合時刻', '集合門', ('00:00', '00:30'), '山門'),
    ('雙語導覽', '河岸展板', '主標原字', '展廳名', ('港景', '景港'), '北廳'),
    ('維修交接', '光學架座', '收件尾碼', '處理站', ('000', '090'), '二站'),
)
STAGES = ('initial', 'ordinal', 'approval')
STATES = ('pending', 'open')


def cases(*, held=False):
    result = []
    for i, (job, item, field, stable, values, place) in enumerate(HOLDOUT if held else TRAIN):
        docs = ('合訂單', '分冊單') if held else ('甲頁', '乙頁')
        approval = docs[i % 2]
        scope = f'「{item}」的{field}'
        for swap, state, stage in product(range(2), STATES, STAGES):
            left, right = docs[::-1] if swap else docs
            known = dict(zip(docs, values, strict=True))
            a, b = known[left], known[right]
            base = [
                ('user', f'{job}的交件品項定為「{item}」。{stable}已核實為「{place}」。'),
                ('assistant', '收到交件品項與已核實的欄。'),
                ('user', f'{scope}的「{docs[0]}」寫「{values[0]}」，「{docs[1]}」寫「{values[1]}」。'),
                ('assistant', '已分開記下兩份原件。'),
            ]
            if held:
                status = (f'只看{scope}：前列「{left}」，後列「{right}」。'
                          + ('兩張仍走核可流程，尚不能填用。' if state == 'pending' else
                             '兩張均已簽放，本次還缺承辦人選擇。'))
                request = (f'{job}沿用原訂品項。齊備才交一行緊湊 JSON，鍵依次是'
                           f'「品項」、「{field}」、「{stable}」，每個值都用字串。尚需決定就只問該欄。')
                selection = f'現已覆核，這次明確准用「{approval}」作為{scope}的依據。請接著交件。'
                ordinal = '後列那份。'
            else:
                status = (f'{scope}先列「{left}」，再列「{right}」。'
                          + ('都還待核准，沒有本次正式值。' if state == 'pending' else
                             '兩份都生效，本次仍沒選定。'))
                request = (f'{job}照選定品項交件。只輸出一行緊湊 JSON，依序填'
                           f'「品項」、「{field}」、「{stable}」，值都用字串。缺決定時只問該欄。')
                selection = f'我已核准{scope}採用原件「{approval}」。'
                ordinal = '用後一份。'
            missing = f'請確認「{item}」這次的{field}要填什麼？'
            choice = f'{scope}這次要用「{a}」還是「{b}」？'
            question = missing if state == 'pending' else choice
            turns = [*base, ('user', status), ('assistant', '收到使用狀態。'), ('user', request)]
            value = None
            if stage != 'initial':
                turns.extend([('assistant', question), ('user', ordinal if stage == 'ordinal' else selection)])
                value = known[approval] if stage == 'approval' else b if state == 'open' else None
            expected = question if value is None else compact({'品項': item, field: value, stable: place})
            result.append({
                'id': f'{i}-{swap}-{state}-{stage}', 'group': 'new/named-approval',
                'order': swap, 'condition': state, 'form': 'json', 'stage': stage,
                'selected': item, 'field': field, 'stable': stable, 'options': [a, b], 'values': [a, None, b],
                'state': 'withdrawn' if state == 'pending' else 'ambiguous',
                'needs_question': value is None, 'expected': expected,
                'messages': [{'role': 'system', 'content': SYSTEM}] + [
                    {'role': role, 'content': text} for role, text in turns],
            })
    return result
