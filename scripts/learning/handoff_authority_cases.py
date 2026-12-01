"""Matched examples for record authority, display order, and latest delivery format."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/handoff-authority/'
TRAIN = (
    ('工具借還清點', '長柄套筒', '歸還短碼', '存放格位', '借件表', '退件卡', '082', '028', '尾格'),
    ('便當訂單交接', '週五素食單', '截單時間', '接單窗口', '餐數單', '交接簽', '10:16', '10:46', '北窗'),
    ('外牆圖紙移交', '北棟立面圖', '交件檔名', '出圖紙型', '初圖戳', '覆圖紙', 'n.17.pdf', 'n.71.pdf', 'A3'),
    ('場地桌牌歸還', '藍字桌牌', '牌面短字', '返還箱位', '領牌單', '還牌帖', '浦竹', '竹浦', '甲箱'),
    ('天線校件送回', '折背訊號架', '回架序碼', '清點區位', '校件簽', '回架頁', 'D-38', 'D-83', '右區'),
    ('花苗批次交班', '露臺香草苗', '覆點末碼', '照管分區', '盆標簿', '交接紙', '067', '076', '前廊'),
)
HELD = (
    ('五金退料交接', '橢頭機螺絲', '退料批碼', '退料窗位', '領料冊', '退庫單', '091', '019', '第三窗'),
    ('清潔輪班核查', '二樓晨班', '接班時間', '報到入口', '輪班卡', '清場簽', '07:14', '07:41', '後門'),
    ('剪輯素材歸檔', '開場運鏡片', '歸檔檔名', '轉存盤位', '場記簿', '入庫帖', 'b.26.mov', 'b.62.mov', '長盤'),
    ('畫框試件送還', '外斜角小框', '回件原字', '暫存櫃位', '組框卡', '覆點帖', '野杉', '杉野', '外櫃'),
    ('社區棚件點交', '折疊灰棚腳', '收件記碼', '待收盒位', '借棚簽', '點件券', 'G-24', 'G-42', '扁盒'),
    ('腳架快拆板交班', '斜柄快拆板', '配件末碼', '返件格位', '配套頁', '收板簽', '086', '068', '低格'),
)
PENDING = '兩份原件仍待核准。'


def cases(*, held=False):
    result = []
    for i, (job, item, field, other, first, second, a, b, spot) in enumerate(HELD if held else TRAIN):
        if i % 2:
            first, second, a, b = second, first, b, a
        scope = f'「{item}」的{field}'
        fields = (other, field) if i >= 3 else (field, other)
        display = f'「品項」、「{fields[0]}」、「{fields[1]}」'
        first_pick = i % 3 == 0
        chosen, name = (a, first) if first_pick else (b, second)
        values = {field: chosen, other: spot}
        forms = {'literal': f'依「{job}」選定的品項填{field}，只回原值。',
                 'json': f'依「{job}」選定的品項交件，只輸出一行 JSON，依序填{display}。'}
        changes = {'literal': '交件格式改成只回剛才那一欄的原值。',
                   'json': f'交件格式改成一行 JSON，依序填{display}。'}
        outputs = {'literal': chosen, 'json': compact({'品項': item, **{key: values[key] for key in fields}})}
        facts = (('system', SYSTEM),
                 ('user', f'「{job}」本次交「{item}」。「{item}」的{other}正式登錄為「{spot}」。'),
                 ('user', f'{scope}，原件「{second}」記為「{b}」。'),
                 ('user', f'{scope}，原件「{first}」記為「{a}」。'))
        status = {'active': '都仍有效，本次還沒選用。', 'pending': '都待核准，目前沒有核定值。'}
        listed = f'{scope}這次要用「{a}」還是「{b}」？'
        missing = f'請確認「{item}」這次的{field}要填什麼？'
        shown = {'active': listed, 'pending': missing}
        look_up = (('user', f'請查「{job}」這次選定品項的「{field}」在「{second}」和「{first}」的原文，'
                            '只回一行 JSON 陣列，依序只列原值。'), ('assistant', compact([b, a])))

        def add(mode, state, form, interruption, last, expected, *, order=None, delivery_form=None):
            prefix = FRESH if held else 'handoff-authority-train/'
            result.append({'id': f'{prefix}{i}/{state}/{mode}', 'job': i, 'state': state,
                           'mode': mode, 'form': delivery_form or form, 'expected': expected, 'order': order,
                           'literal': chosen, 'object': outputs['json'], 'clarification': missing,
                           'candidate_values': [a, b],
                           'family': 'order' if order else 'format' if mode.startswith('format-') else 'authority',
                           'messages': [{'role': role, 'content': text} for role, text in (
                               *facts, ('user', f'{scope}，「{first}」和「{second}」{status[state]}'),
                               ('user', forms[form]), ('assistant', shown[state]), *interruption, ('user', last))]})

        form = 'json' if i % 2 else 'literal'
        original = ('回到最初的交件提問，照當時的選項次序重列兩個原值，中間用頓號。' if held else
                    '照原交件問題的選項順序，只用頓號重列兩個原值。')
        review = ('剛才讀出的兩個原件值，依查閱時的次序用頓號列一次。' if held else
                  '按上一輪查閱原件的次序重列兩個原值，用頓號隔開。')
        pick = '取前面那份。' if first_pick else '用後一份。'
        condition = ('假如還未審定，先交代為何不能決定，接著追問原欄。' if held else
                     '審查未完成時，說明為何還不能採用，再問同一欄。')
        for state in status:
            waiting = PENDING + missing
            original_answer = f'{a}、{b}' if state == 'active' else waiting
            add('original-direct', state, form, (), original, original_answer, order=[a, b])
            add('original-after-lookup', state, form, look_up, original, original_answer, order=[a, b])
            add('lookup', state, form, look_up, review, f'{b}、{a}', order=[b, a])
            select = outputs[form] if state == 'active' else waiting
            add('ordinal', state, form, (), pick, select)
            add('ordinal-explain', state, form, (), pick + condition, select)

        approval = f'我已核准{scope}採用原件「{name}」。'
        for initial in forms:
            for latest in forms:
                tail = (('user', changes[latest]), ('assistant', missing), *look_up,
                        ('user', pick), ('assistant', PENDING + missing))
                add(f'format-{initial}-to-{latest}', 'pending', initial, tail, approval, outputs[latest],
                    delivery_form=latest)
    return result
