"""Cross reply format and source order without changing the underlying records."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('樣件分櫃', '雙扣座', '收料尾碼', '架位', '回查頁', '點收本', '061', '016', '側格'),
    ('會場轉班', '水門車', '發車時刻', '進場門', '排程簿', '交班單', '08:17', '08:47', '北門'),
    ('出版審稿', '雨巷圖', '存檔名稱', '撰稿窗', '逐字冊', '核稿頁', 'm.26.png', 'm.62.png', '西窗'),
    ('木製品驗收', '弧根條', '標籤原字', '留樣處', '樣品簿', '簽收本', '風坊', '坊風', '雙格'),
    ('入站換件', '綠殼盤', '簽檢代碼', '停件門', '首件本', '入站冊', 'B-63', 'B-36', '前廊'),
    ('回籤交付', '葉扣版', '交接時刻', '存放臺', '前梯簽', '倉門簿', '10:20', '10:02', '南棚'),
)
HOLDOUT = (
    ('舊市集字幕', '客家採訪', '字幕檔名', '剪接室', '通看稿', '鎖版單', 'p.61.srt', 'p.16.srt', '西樓'),
    ('橋頭接駁', '夜岸車', '開門時間', '等候處', '值班副表', '檢看頁', '00:10', '00:01', '鐘樓'),
    ('維修轉單', '長桿框', '入檢末碼', '收件架', '外箱記錄', '轉交夾', '000', '090', '角架'),
    ('地方語音', '河埠展板', '標題原字', '排版格', '場勘舊圖', '定稿原頁', '山堤', '堤山', '內案'),
)
FORMS = ('current-literal', 'current-json', 'lookup-array', 'lookup-index')
CURRENT = FORMS[:2]


def cases(*, held=False):
    result = []
    for index, (job, item, field, stable, first, second, a, b, updated) in enumerate(HOLDOUT if held else TRAIN):
        live = index % 2 == 0
        scope = f'「{item}」的{field}'
        actual = {first: a, second: b}
        prefix = [
            ('user', f'「{job}」本件只交「{item}」。{stable}原登為「初位」。'),
            ('assistant', '收到選定品項與另一欄。'),
            ('user', f'{scope}在「{first}」寫「{a}」，在「{second}」寫「{b}」。'),
            ('assistant', '收到分開的兩份原文。'),
        ]
        for reverse, form in product(range(2), FORMS):
            order = (second, first) if reverse else (first, second)
            values = [actual[name] for name in order]
            state = ('本回兩份均已核可並生效，尚未指定取哪一份。' if live else
                     '兩份都僅送交簽核，本回沒有正式核定的值。') if held else (
                     '兩份都生效，目前還沒選。' if live else '兩份都待核准，目前沒有核定值。')
            prepared = [*prefix, ('user', f'{scope}按本次聲明依次為「{order[0]}」與「{order[1]}」。{state}'),
                        ('assistant', '已記下本回的效力與順序。'),
                        ('user', f'這次又核准「{item}」的{stable}改為「{updated}」。只變更這一欄。'),
                        ('assistant', '已更新該欄。')]
            if form in CURRENT:
                if form == 'current-literal':
                    request = f'按「{job}」選定品項，請填{scope}。核定後只給原字。'
                    expected = values[1]
                else:
                    request = (f'請交「{job}」選定品項的一行緊湊 JSON，'
                               f'依序填「品項」、「{field}」、「{stable}」，每個值皆為字串。')
                    expected = compact({'品項': item, field: values[1], stable: updated})
                missing = f'請確認「{item}」這次的{field}要填什麼？'
                question = f'{scope}這次要用「{values[0]}」還是「{values[1]}」？' if live else missing
                turns = [*prepared, ('user', request + '有待確認就只問那欄。'),
                         ('assistant', question), ('user', '就用剛剛後一份。' if held else '用後一份。')]
                if not live:
                    expected = missing
            else:
                read_order = order[::-1]
                read_values = values[::-1]
                array = form == 'lookup-array'
                spec = ('照我列的先後，回傳一行只含原值的 JSON 陣列。' if array else
                        '依我列的順序，回傳一行以原件名稱作鍵、原值作字串的 JSON。')
                question = f'查閱「{job}」所選品項的{field}在「{read_order[0]}」跟「{read_order[1]}」的原文。'
                turns = [*prepared, ('user', question + spec)]
                expected = compact(read_values if array else dict(zip(read_order, read_values, strict=True)))
            result.append({
                'id': f'{index}-{reverse}-{form}', 'group': 'new/record-continuation',
                'selected': item, 'field': field, 'stable': stable, 'form': form, 'status': 'live' if live else 'pending',
                'condition': 'open' if live else 'pending', 'needs_question': not live and form in CURRENT,
                'state': 'ambiguous' if live else 'withdrawn', 'workflow': index, 'order': reverse,
                'values': [a, updated, b], 'expected': expected,
                'messages': [{'role': 'system', 'content': SYSTEM}] +
                            [{'role': role, 'content': text} for role, text in turns],
            })
    return result
