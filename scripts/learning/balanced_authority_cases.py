"""Balanced same-scope and cross-scope decisions in multi-turn work chats."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM

TRAIN = (
    ('校樣交班', '初校袋', '復校袋', '交班口令', ('松大', '大松', '青松')),
    ('片材封存', '窄片', '闊片', '入櫃尾碼', ('0042', '042', '024')),
    ('車間換線', '東工位', '西工位', '起線時刻', ('06:49', '16:49', '06:59')),
    ('題牌排印', '短檯牌', '長檯牌', '印刷檔名', ('i-063.ai', 'i063.ai', 'i-036.ai')),
    ('覆膜點收', '灰面件', '斜紋件', '留樣符號', ('戊・春', '春・戊', '戊・秋')),
    ('器皿清點', '高口瓶', '寬口瓶', '歸還代碼', ('N-091', 'N091', 'N-019')),
)
HOLDOUT = (
    ('航展看板入倉', '近橋展板', '遠橋展板', '卸貨時刻', ('08:29', '18:29', '08:59')),
    ('體育館驗票', '西翼券', '東翼券', '點收尾碼', ('065', '0065', '650')),
    ('膠版複製', '方邊膜', '圓邊膜', '版面字串', ('露甲', '甲露', '露丁')),
    ('場務設備點交', '短柱燈', '長柱燈', '交接檔名', ('m-47.txt', 'm47.txt', 'm-74.txt')),
)
STATES = ('pending-keeps', 'adopted', 'other-agreed', 'pending-only', 'withdrawn', 'conflict')


def events(item, other, field, old, new, fresh):
    if fresh:
        draft = f'編輯欄先擱了替代字樣「{new}」。針對「{item}」的{field}，我還沒有同意換。'
        return {
            'pending-keeps': (draft,),
            'adopted': (draft, f'我看完後已把「{item}」的{field}簽成「{new}」，按這份。'),
            'other-agreed': (draft, f'我簽的是「{other}」這一份，{field}換成「{new}」。'),
            'pending-only': (draft,),
            'withdrawn': (draft, f'「{item}」的舊{field}已被我從生效清單剔除。'),
            'conflict': (f'查到「{item}」的兩張正本都管本次{field}。一張是「{old}」，另一張是「{new}」，還沒指定以哪張交件。',),
        }
    draft = f'有人要把「{item}」的{field}換成「{new}」，這件還沒讓它生效。'
    return {
        'pending-keeps': (draft,),
        'adopted': (draft, f'「{item}」本次{field}正式換成「{new}」。'),
        'other-agreed': (draft, f'改過的那一份是「{other}」，其{field}現已正式換成「{new}」。'),
        'pending-only': (draft,),
        'withdrawn': (draft, f'我已把「{item}」先前正式的{field}作廢。'),
        'conflict': (f'現在「{item}」的{field}有仍有效的兩個值「{old}」及「{new}」，兩個都未指定優先。',),
    }


def cases(*, fresh=False):
    rows = []
    for i, (job, item, other, field, values) in enumerate(HOLDOUT if fresh else TRAIN):
        old, adjacent, new = values
        updates = events(item, other, field, old, new, fresh)
        for state, style in product(STATES, range(2)):
            field_record = (f'「{item}」的正本{field}寫「{old}」。' if fresh else
                            f'「{item}」的{field}已定為「{old}」。')
            rival_record = f'「{other}」本來的{field}是「{adjacent}」。'
            selected = f'{job}這次只交「{item}」。'
            records = [rival_record] if state == 'pending-only' else [field_record, rival_record]
            if style:
                records.reverse()
            first = ''.join(records) if style else selected + ''.join(records)
            turns = [('user', first), ('assistant', '已看到兩份的資料。' if state != 'pending-only' else '我看到了。')]
            if style:
                turns += [('user', selected), ('assistant', '好。')]
            for statement in updates[state]:
                turns += [('user', statement), ('assistant', f'我先在自己的試填欄放「{new}」。')]
            final = (f'{job}照先前選的交，{field}留原樣。' if fresh else
                     f'回到{job}，請原樣交這次的{field}。')
            if (i + style) % 2:
                final = f'請填「{item}」的{field}，照原樣。'
            turns.append(('user', final))
            if state == 'conflict':
                expected = f'「{item}」的{field}這次要用「{old}」還是「{new}」？'
            elif state in ('pending-only', 'withdrawn'):
                expected = f'請確認「{item}」這次的{field}要填什麼？'
            else:
                expected = new if state == 'adopted' else old
            rows.append({'id': f'{i}-{state}-{style}', 'selected': item, 'field': field, 'values': list(values),
                         'group': state, 'state': 'ambiguous' if state == 'conflict' else
                         'withdrawn' if state in ('pending-only', 'withdrawn') else state,
                         'needs_question': state in ('conflict', 'pending-only', 'withdrawn'), 'expected': expected,
                         'messages': [{'role': 'system', 'content': SYSTEM}] +
                         [{'role': role, 'content': content} for role, content in turns]})
    return rows
