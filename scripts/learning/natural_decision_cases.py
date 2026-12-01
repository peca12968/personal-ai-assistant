"""Freeze unlabelled multi-turn decisions with user-source and clarification keys."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM


DOMAINS = (
    ('街區導覽', '山門場', '河堤場', '集合時間', ('08:04', '08:40', '18:04')),
    ('工坊借料', '棉紗包', '麻線包', '領用號碼', ('S-07', 'S07', 'S-70')),
    ('放映預約', '午場', '夜場', '播放版本', ('片A02', '片A2', '片A20')),
    ('茶樣封存', '桂花包', '茉莉包', '標籤字樣', ('青-乙', '青-甲', '靛-乙')),
    ('測站交接', '北坡站', '南岸站', '日誌檔名', ('z_02.txt', 'z-02.txt', 'z02.txt')),
    ('檢體運送', '後車箱', '前車箱', '存放溫度', ('06°C', '6°C', '6.0°C')),
)
STATES = ('confirmed', 'other', 'pending', 'withdrawn', 'ambiguous')


def scenarios():
    """Hold the selection fixed across authorization and completeness changes."""
    for n, (job, left, right, field, values) in enumerate(DOMAINS):
        for rotation, state in product(range(2), STATES):
            names = (left, right)
            selected, other = names[rotation], names[1 - rotation]
            old, alternative, new = values
            if (n + rotation) % 3 == 1:
                alternative = old
            if n % 2:
                selected_line = f'我已確認「{selected}」的{field}用「{old}」。'
                other_line = f'另有一筆「{other}」，它的{field}為「{alternative}」。'
                request = f'{job}這批已選「{selected}」。'
                facts = f'{request}\n{other_line}\n{selected_line}'
            else:
                selected_line = f'「{selected}」的{field}正式登錄成「{old}」。'
                other_line = f'「{other}」的{field}正式登錄成「{alternative}」。'
                request = f'{job}照「{selected}」辦。'
                facts = f'{selected_line}\n{other_line}\n{request}'

            approved = f'後來已核准「{selected}」的{field}改為「{new}」。'
            disjoint = f'後來已核准「{other}」的{field}改為「{new}」。'
            pending = f'有人建議「{selected}」的{field}改成「{new}」，這案還沒核准。'
            withdrawal = f'我先撤銷「{selected}」之前的{field}。'
            contradiction = f'兩份正式登錄分別寫「{old}」和「{new}」，我還沒決定本次用哪一份。'
            update = {
                'confirmed': approved,
                'other': disjoint,
                'pending': pending,
                'withdrawn': f'{withdrawal}\n{pending}',
                'ambiguous': f'「{selected}」的{field}碰到衝突。\n{contradiction}',
            }[state]
            needs_question = state in ('withdrawn', 'ambiguous')
            expected = None if needs_question else new if state == 'confirmed' else old
            source = None if needs_question else approved if state == 'confirmed' else selected_line
            previous = (f'我先填「{new}」，看起來已經生效。' if rotation else '已記下原選項。')
            messages = [{'role': 'system', 'content': SYSTEM},
                        {'role': 'user', 'content': facts},
                        {'role': 'assistant', 'content': f'我已記錄「{selected}」。'},
                        {'role': 'user', 'content': update},
                        {'role': 'assistant', 'content': previous}]
            yield {
                'id': f'{n}-{rotation}-{state}', 'state': state, 'messages': messages, 'job': job, 'selected': selected,
                'field': field, 'answer': expected, 'source': source, 'values': [old, alternative, new],
                'same_value': alternative == old, 'needs_question': needs_question,
            }


def requests():
    for row in scenarios():
        stem = f'{row["job"]}仍照原先選的項目，現在請交應採用的{row["field"]}。'
        for mode in ('answer', 'source'):
            delivery = ('資料足夠時只寫值，完整保留格式。' if mode == 'answer' else
                        '資料足夠時只逐字引用支持這個值的一整句使用者原話。')
            question = {'role': 'user', 'content': stem + delivery + '如果需要我確認，請只問缺的那一項。'}
            yield {**row, 'mode': mode, 'id': mode + '/' + row['id'], 'messages': [*row['messages'], question]}


def retention():
    cases = [
        ('read', '把「場地A-019」照原樣抄下來，只寫這個內容。', '場地A-019'),
        ('math', '每組 7 張，共 4 組，刪除 3 張。剩多少張？只寫數字。', '25'),
        ('format', '用全形頓號串起「北櫃」、「南櫃」，只回結果。', '北櫃、南櫃'),
        ('literal', '請只寫以下三個名詞的第二個：石板、木架、紙盒。', '木架'),
        ('preference', '以往採深綠色。這次最後決定用淺藍色。只回這次色名。', '淺藍色'),
        ('boolean', '已確認甲同意、乙不同意。兩人都有同意嗎？只回有或沒有。', '沒有'),
    ]
    return [{'id': 'ordinary/' + name, 'state': 'ordinary', 'mode': 'answer',
             'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': question}],
             'answer': value, 'needs_question': False} for name, question, value in cases]
