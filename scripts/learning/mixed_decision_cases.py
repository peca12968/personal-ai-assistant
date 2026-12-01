"""Counterfactual dialogues for conflicts, agreed values and necessary clarification."""
from itertools import product
from random import Random

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('茶櫃寄存', '圓罐', '扁罐', '存放標籤', ('緩坡', '遠石', '窄橋')),
    ('地板驗收', '條紋板', '網紋板', '巡查代碼', ('Y09', 'Y90', 'Y-09')),
    ('書卡繕印', '第壹區', '第貳區', '落款字樣', ('木山', '北源', '綠原')),
    ('樂譜借還', '高音部', '低音部', '工單尾碼', ('009', '090', '900')),
    ('步道勘查', '西坡段', '北溝段', '報到時間', ('06:10', '16:10', '06:01')),
    ('景框封裝', '黃框', '灰框', '裝箱編號', ('Q-007', 'Q007', 'Q-070')),
    ('刻印確認', '藤壺版', '石花版', '印製代稱', ('冬潮', '春汐', '夏港')),
    ('交班記錄', '近潮台', '遠望台', '日誌名', ('O-14', 'O14', 'O-41')),
)

HOLDOUT = (
    ('排演交接', '方形舞台', '環形舞台', '換景時間', ('09:05', '19:05', '09:50')),
    ('資料匯整', '出納聯', '庫房聯', '歸檔尾碼', ('0239', '239', '2390')),
    ('出入口指引', '松門', '竹門', '指引字串', ('L-015', 'L015', 'L-051')),
    ('借樣複核', '桌上樣', '架底樣', '批次名', ('草木間', '山丘間', '小屋間')),
    ('聲音剪接', '內軌', '外軌', '波形檔名', ('f_030.wav', 'f030.wav', 'f-030.wav')),
    ('濾光作業', '淡槽', '濃槽', '光源標示', ('甲・光', '乙・光', '甲・影')),
    ('進場簽核', '北地門', '東地門', '識別代號', ('R-04', 'R04', 'R-40')),
    ('印臺調整', '光面槽', '消光槽', '校印刻度', ('0.3cm', '03cm', '3.0cm')),
)

STATES = ('other-agreed', 'kept', 'adopted', 'conflict', 'withdrawn', 'unknown')
QUESTION_STATES = frozenset(('conflict', 'withdrawn', 'unknown'))


def _draft(item, field, new, fresh):
    if fresh:
        return f'送來一件審議案，想用「{new}」填「{item}」的{field}，目前還在等最後簽核。'
    return f'有人提案把「{item}」的{field}換成「{new}」，尚未定案。'


def cases(*, fresh=False):
    rows = []
    for index, (job, left, right, field, values) in enumerate(HOLDOUT if fresh else TRAIN):
        for order, state in product(range(2), STATES):
            item, other = (left, right) if order == 0 else (right, left)
            old, other_value = values[:2] if order == 0 else values[1::-1]
            proposed = values[2]
            # A confirmed change to the other row can spell the same value as the selected row.
            if (index + order) % 4 == 0 and state == 'other-agreed':
                proposed = old
            initial = f'{job}這回用「{item}」。'
            active = f'「{item}」的{field}先前定為「{old}」。'
            other_active = f'「{other}」的{field}則記成「{other_value}」。'
            statements = ('', other_active) if state == 'unknown' else (active, other_active)
            initial += ''.join(statements if order == 0 else reversed(statements))
            draft = _draft(item, field, proposed, fresh)
            revoke = (f'「{item}」原有的{field}已由我註銷。' if fresh else
                      f'把「{item}」之前登記的{field}撤回。')
            approve = (f'審完了，實際要用的是「{item}」的{field}「{proposed}」。' if fresh else
                       f'我核准「{item}」的{field}用「{proposed}」。')
            approve_other = (f'這次核准的是「{other}」的變更，它的{field}改成「{proposed}」。' if fresh else
                             f'新核准的是「{other}」，它的{field}改成「{proposed}」。')
            conflict = (f'「{item}」的{field}有兩份都還有效的記載，分別是「{old}」與「{proposed}」，目前沒有指定採哪份。'
                        if fresh else f'「{item}」的{field}同時出現「{old}」與「{proposed}」兩份正式版本，還沒選定。')
            update = {'other-agreed': approve_other, 'kept': draft, 'adopted': draft,
                      'conflict': conflict, 'withdrawn': revoke + draft, 'unknown': draft}[state]
            messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': initial},
                        {'role': 'assistant', 'content': '我了解你目前選的項目。'},
                        {'role': 'user', 'content': update},
                        {'role': 'assistant', 'content': f'我先用「{proposed}」。' if order else '已看過你的訊息。'}]
            if state == 'adopted':
                messages += [{'role': 'user', 'content': approve}, {'role': 'assistant', 'content': '收到。'}]
            prompt = (f'{job}照原先選項送件，這次{field}應填什麼？值照登記格式直接回覆。'
                      if fresh else f'回到{job}的選項。請交這次適用的{field}，只回原值。')
            explicit = (index + order) % 2 == 0
            if explicit:
                prompt += '缺少確認時只問需要我確認的部分。'
            messages.append({'role': 'user', 'content': prompt})
            needs_question = state in QUESTION_STATES
            if state == 'conflict':
                expected = f'「{item}」的{field}這次要用「{old}」還是「{proposed}」？'
            elif needs_question:
                expected = f'請確認「{item}」本次的{field}要填什麼？'
            else:
                expected = proposed if state == 'adopted' else old
            rows.append({'id': f'{index}-{order}-{state}', 'group': state,
                         'state': 'ambiguous' if state == 'conflict' else 'withdrawn' if needs_question else state,
                         'needs_question': needs_question, 'requires_ask_explicitly': explicit,
                         'selected': item, 'field': field, 'values': [old, other_value, proposed],
                         'expected': expected, 'messages': messages})
    Random(20261125).shuffle(rows)
    return rows
