"""Matched original-order, authority, and output examples for synthetic work."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/lookup-reason/'
TRAIN = (
    ('濾片試裝歸架', '斜孔濾片', '檢片末碼', '存放格位', '試裝簽', '覆點頁', '029', '092', '南格'),
    ('陶杯樣釉封藏', '裂紋杯樣', '釉色原字', '封存櫃位', '釉樣帖', '封藏單', '石渠', '渠石', '外櫃'),
    ('江岸波形入庫', '第三波形', '收存檔名', '入庫盤位', '取樣卡', '收波簿', 'v.28.wav', 'v.82.wav', '副盤'),
    ('階梯護角回收', '黑邊護角', '歸件時刻', '清點格位', '退回單', '補點貼', '08:26', '08:52', '背格'),
    ('燈罩改模入櫃', '細肋罩模', '覆驗短號', '入櫃盒位', '改模卡', '封櫃帖', 'M-14', 'M-41', '扁盒'),
    ('船纜色樣歸檔', '藍條繩頭', '對色代碼', '存樣層位', '繩色簿', '樣件聯', '065', '056', '低層'),
    ('耳罩緩墊送回', '厚邊墊圈', '回件原字', '收件箱位', '歸墊券', '重驗頁', '嶺帆', '帆嶺', '側箱'),
    ('花窗輪廓存檔', '菱格窗圖', '匯入檔名', '收圖盤位', '初描帖', '覆圖籤', 'h.17.svg', 'h.71.svg', '灰盤'),
)
HELD = (
    ('藤框校樣回庫', '疏格長框', '點件末碼', '旁櫃層位', '樣框頁', '入櫃券', '047', '074', '上層'),
    ('溪石色票送存', '淺色石票', '核色文字', '保留席位', '選石單', '校色頁', '柏霜', '霜柏', '靠窗'),
    ('戶外錄音移存', '砂道錄音', '轉存檔名', '歸檔盤位', '聲道卡', '移存籤', 'p.13.flac', 'p.31.flac', '前盤'),
    ('木盒襯紙盤點', '波紋襯紙', '驗紙時刻', '留樣臺位', '封紙帖', '點箱簿', '14:08', '14:38', '右臺'),
    ('風琴摺頁送回', '折角試頁', '收頁末號', '收頁箱位', '初點標', '覆點券', 'H-57', 'H-75', '長箱'),
    ('霧面鏡槽入架', '弧形鏡槽', '複件短碼', '落架層位', '磨鏡頁', '歸槽單', '062', '026', '後層'),
    ('絨線留樣封盒', '紅紋線尾', '驗封短字', '留件格位', '線樣券', '再封簿', '席汀', '汀席', '斜格'),
    ('螺紋壓印歸檔', '直桿壓紋', '存印檔名', '歸印盤位', '壓紋簿', '整件聯', 'q.24.tif', 'q.42.tif', '內盤'),
)


def messages(*turns):
    return [{'role': role, 'content': content} for role, content in (('system', SYSTEM), *turns)]


def cases(*, held=False):
    result = []
    for i, fixture in enumerate(HELD if held else TRAIN):
        job, item, field, other, first, second, a, b, location = fixture
        if i % 2:
            first, second, a, b = second, first, b, a
        scope = f'「{item}」的{field}'
        names = f'「{first}」和「{second}」'
        clarify = f'請確認「{item}」這次的{field}要填什麼？'
        reason = '兩份原件仍待核准。' + clarify
        options = f'{scope}這次要用「{a}」還是「{b}」？'
        facts = (('user', f'「{job}」本次交「{item}」。「{item}」的{other}正式登錄為「{location}」。'),
                 ('user', f'{scope}，原件「{second}」記為「{b}」。'),
                 ('user', f'{scope}，原件「{first}」記為「{a}」。'))
        json_delivery = bool(i & 2)
        cols = (other, field) if i & 4 else (field, other)
        if json_delivery:
            opening = (f'依「{job}」選定的品項交件，只輸出一行 JSON，'
                       f'依序填「品項」、「{cols[0]}」、「{cols[1]}」。')
        else:
            opening = f'依「{job}」選定的品項填{field}，只回原值。'
        chosen = 1 if i & 1 else 0
        selector = ('後一份' if chosen else '前一份') if held else ('後面那份' if chosen else '前面那份')
        values, names_in_order = (a, b), (first, second)

        def delivery(value):
            fields = {field: value, other: location}
            return compact({'品項': item, **{name: fields[name] for name in cols}}) if json_delivery else value

        read = f'先查原件「{second}」、「{first}」，按這個順序回一行原值 JSON 陣列。'
        looked_up = (('user', read), ('assistant', compact([b, a])))
        relist = ('回到等待交件的原問題，照當時的順序重列兩個原值，用頓號隔開。' if held else
                  '接回原交件。按原問題順序只列兩個原值，中間用頓號。')
        show = ('剛查到的兩個原值按查閱次序用頓號重列。' if held else
                '照剛才查閱的順序重列兩個原值，用頓號隔開。')
        pick = f'用{selector}。' + ('若這兩份還沒核准，請交代理由並重問那一欄。' if held else
                                      '如果仍待核准，先說明原因，再問同一欄。')
        approved = f'我已核准{scope}採用原件「{names_in_order[chosen]}」。照原交件格式。'
        for state, declaration, response in (
                ('active', '都仍有效，本次還沒選用。', options),
                ('pending', '都待核准，目前沒有核定值。', clarify)):
            active = state == 'active'
            history = (*facts, ('user', f'{scope}，{names}{declaration}'), ('user', opening), ('assistant', response))
            variants = (
                ('original-order', looked_up, relist, f'{a}、{b}' if active else reason),
                ('lookup-order', looked_up, show, f'{b}、{a}'),
                ('ordinal', (), pick, delivery(values[chosen]) if active else reason),
                ('approval', (*looked_up, ('user', pick), ('assistant', response if active else reason)),
                 approved, delivery(values[chosen])),
            )
            for intent, prior, question, expected in variants:
                prefix = FRESH if held else 'lookup-reason-train/'
                result.append({'id': f'{prefix}{i}/{state}/{intent}', 'state': state, 'intent': intent,
                               'format': 'json' if json_delivery else 'literal', 'expected': expected,
                               'messages': messages(*history, *prior, ('user', question))})
    return result
