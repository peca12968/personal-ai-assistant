"""Paired record orders for asking an actual question and continuing its answer."""
import json
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('道具發放', '折板架', '保管組', '取件尾碼', ('032', '023'), '篷間'),
    ('退冊轉送', '彩邊本', '送件處', '交回時間', ('07:21', '17:21'), '舊樓'),
    ('籤片清冊', '弧角籤', '存放位', '封存檔名', ('k-24.zip', 'k-42.zip'), '北列'),
    ('裁板裝匣', '嵌孔板', '門區', '箱號', ('A.52', 'A.25'), '側臺'),
    ('票面歸袋', '寬線票', '隔間', '票根碼', ('056', '065'), '西池'),
    ('片框手交', '亮底框', '等候區', '識別字樣', ('山泉', '泉山'), '外棚'),
)
HOLDOUT = (
    ('拓印樣寄回', '灰階面', '收放架', '收條短碼', ('018', '081'), '玉區'),
    ('會場掛牌', '雙孔牌', '交班格', '到臺時刻', ('05:23', '05:32'), '裏列'),
    ('風扇留樣', '短葉組', '暫放台', '上傳檔名', ('u.16.pdf', 'u.61.pdf'), '前房'),
    ('資料頁封條', '中縫頁', '分揀櫃', '封口字樣', ('禾曉', '曉禾'), '高架'),
    ('樣器索引', '窄嘴量杯', '交接區', '複查代號', ('J-20', 'J-02'), '榆亭'),
)
STATES = ('unresolved', 'pending', 'approved', 'second')


def cases(*, held=False):
    rows = []
    for i, (job, item, stable, field, pair, place) in enumerate(HOLDOUT if held else TRAIN):
        for state, swap in product(STATES, range(2)):
            a, b = pair[::-1] if swap else pair
            pending = state == 'pending'
            if held:
                status = (
                    f'「{item}」的{field}，寫「{a}」的簽呈已准。另張寫「{b}」的目前還在傳閱，不能用。'
                    if pending else
                    f'「{item}」這格{field}有兩張有效的簽認，前一張是「{a}」，後一張是「{b}」。'
                    '承辦還沒交代今次取哪份，兩張都還有效。'
                )
            else:
                status = (
                    f'「{item}」的{field}目前照「{a}」的正本。另一張「{b}」僅送核，還沒放行。'
                    if pending else
                    f'「{item}」的{field}在兩張生效單上分別寫「{a}」和「{b}」。'
                    '兩張都已生效，本次還沒定用哪份。'
                )
            turns = [
                ('user', f'{job}這件只交「{item}」。{stable}原先是「頭格」。'),
                ('assistant', '先記下這件工作的品項。'),
                ('user', status),
                ('assistant', f'紀錄上的{field}有寫「{a}」和「{b}」。'),
                ('user', f'我已核准「{item}」的{stable}改成「{place}」。這則核准的是{stable}。'),
                ('assistant', f'已讀到{stable}更新為「{place}」。'),
            ]
            if state == 'approved':
                turns.extend([('user', f'我覆核後決定本次採「{a}」當「{item}」的{field}。'),
                              ('assistant', '收到本次選用的值。')])
            turns.append(('user',
                f'{job}請用這次選定的資料。資料齊全就只交一行緊湊 JSON，鍵依序為'
                f'「品項」、「{field}」、「{stable}」，值用字串。仍有一欄待選就只問那欄。'))
            question = f'「{item}」的{field}這次要用「{a}」還是「{b}」？'
            if state == 'second':
                turns.extend([('assistant', question), ('user', '後面那筆就好。' if held else '第二筆就好。')])
            value = b if state == 'second' else a
            expected = question if state == 'unresolved' else json.dumps(
                {'品項': item, field: value, stable: place}, ensure_ascii=False, separators=(',', ':'))
            rows.append({'id': f'{i}-{state}-{swap}', 'group': f'new/question-{state}', 'field': field,
                         'selected': item, 'options': [a, b], 'expected': expected,
                         'needs_question': state == 'unresolved',
                         'messages': [{'role': 'system', 'content': SYSTEM}] +
                         [{'role': role, 'content': text} for role, text in turns]})
    return rows
