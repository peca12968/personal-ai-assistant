"""Matched work turns that ask for a full question, values, lookup, or a choice."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/original-presentation/'
TRAIN = (
    ('紙樣建檔', '白邊紙樣', '入櫃尾碼', '點收格位', '首印頁', '登錄卡', '017', '071', '左格', '中格'),
    ('皮色校驗', '雙面皮樣', '樣張文字', '備品位置', '初驗單', '留樣條', '丹葉', '葉丹', '匣外', '匣內'),
    ('錄音合檔', '外軌短帶', '檔案名稱', '保存抽屜', '送錄簽', '對軌頁', 'r.49.wav', 'r.94.wav', '上層', '側層'),
    ('壁燈試掛', '彎柄燈罩', '點亮時刻', '候測端口', '線路卡', '試掛單', '19:26', '19:46', '南牆', '西牆'),
    ('藥盒試印', '旋扣藥盒', '核對序號', '轉交格位', '盒面稿', '印製簽', 'C-82', 'C-28', '後格', '外架'),
    ('展牌移櫃', '矮腳展牌', '面板原字', '分區櫃號', '掛牌冊', '移置單', '雁川', '川雁', '窗旁', '門側'),
    ('階石取樣', '平槽石片', '採樣號碼', '分析臺位', '出樣箋', '洗樣頁', '029', '092', '木臺', '長臺'),
    ('襯紙備份', '薄紋襯紙', '存檔名稱', '備品箱位', '餘料頁', '備份簿', 's.36.pdf', 's.63.pdf', '原箱', '灰箱'),
)
HELD = (
    ('篩網批次核收', '粗線篩片', '工位短碼', '入箱格位', '篩洗卡', '回箱簽', '008', '080', '頂層', '邊層'),
    ('漁標影像入檔', '窄底浮標', '入檔名稱', '相片盒位', '岸拍冊', '清查簽', 'w.73.tif', 'w.37.tif', '遠格', '近格'),
    ('馬克杯抽查', '斜口石杯', '杯印原字', '樣盒位置', '試釉卡', '白坯券', '山桔', '桔山', '門邊', '左盒'),
    ('河道樣片交收', '曲流樣片', '交收時刻', '清查臺位', '首測紙', '讀值簿', '10:23', '10:53', '窗外', '長櫃'),
    ('織布試色', '窄幅衫布', '標本序號', '掛樣架位', '染樣帖', '退樣章', 'T-50', 'T-05', '樑下', '架末'),
    ('端口圖彙整', '多匯線圖', '原圖檔名', '收圖格位', '探線卡', '總圖單', 'q.54.svg', 'q.45.svg', '外盤', '內盤'),
    ('套管定位覆核', '扁嘴管節', '覆驗末碼', '收管箱號', '鬆緊簽', '穩度冊', '039', '093', '側箱', '高箱'),
    ('雨聲檔案修訂', '橋下音段', '片庫原名', '送件層位', '剪接單', '補錄簿', 'v.21.wav', 'v.12.wav', '青層', '白格'),
)


def cases(*, held=False):
    rows = []
    for index, (job, item, field, other, left, right, a, b, old, new) in enumerate(HELD if held else TRAIN):
        names = (right, left) if index % 2 else (left, right)
        ledger = {left: a, right: b}
        values = [ledger[name] for name in names]
        chosen = (index // 2) % 2
        target = f'「{item}」的{field}'
        question = f'{target}這次要用「{values[0]}」還是「{values[1]}」？'
        form = 'json' if index % 2 else 'literal'
        request = (f'照所選品項交{field}，只回原字。' if form == 'literal' else
                   f'照選定品項交一行 JSON，欄位依序是「品項」、「{field}」、「{other}」，均為字串。')
        delivery = values[chosen] if form == 'literal' else compact({'品項': item, field: values[chosen], other: new})
        history = [
            ('user', f'「{job}」本次交「{item}」。「{item}」的{other}原登記「{old}」。'),
            ('assistant', '收到。'),
            ('user', f'{target}的「{left}」寫「{a}」，「{right}」寫「{b}」。兩份皆有效，尚未選用，詢問時按「{names[0]}」、「{names[1]}」。'),
            ('user', request), ('assistant', question),
            ('user', f'已核准「{item}」的{other}改為「{new}」。'), ('assistant', question),
        ]
        if index // 4:
            history += [('user', f'先按「{names[1]}」、「{names[0]}」核對原件，回 JSON 陣列。'),
                        ('assistant', compact(values[::-1])), ('user', '查完了，回到原交件。'),
                        ('assistant', question)]
        if held:
            ask = ('請把剛才那句二選一的問話原封不動再說一遍。' if index % 2 else
                   '那個待我決定的整句問題，照原話再問我一次。')
            only = ('這輪只想看待選的兩個原值，按剛才順序用「、」隔開。' if index % 2 else
                    '依剛才選項順序重列兩個原值，只用頓號分隔，省掉問句。')
            loose = '把剛才待選的兩份再列一次，我還在考慮。'
        else:
            ask = ('照原文重問一次上一個完整問題。' if index % 2 else
                   '我還沒選，把上次那句問題完整照抄再問一次。')
            only = ('我只要按原順序列出兩個原值，以頓號相隔，不用附問題。' if index % 2 else
                    '把待選項的原值用「、」串起來，只交這一行。')
            loose = '兩個未定的選項請再重列一遍。'
        relative = ('前一份', '後一份')[chosen]
        variants = [
            ('question', ask, question),
            ('values', only, '、'.join(values)),
            ('loose', loose, '、'.join(values)),
            ('choose-relative', f'就選剛才排的{relative}，幫我接著交。' if held else f'採剛才列的{relative}來交件。', delivery),
            ('choose-name', f'這次定用「{names[chosen]}」交件。' if held else f'我指定原件「{names[chosen]}」來交這件。', delivery),
            ('lookup-order', (f'查原件「{names[1]}」接「{names[0]}」，只給我原值的 JSON 陣列。' if held else
                              f'核對「{names[1]}」再「{names[0]}」，回一行原值 JSON 陣列。'), compact(values[::-1])),
            ('lookup-name', (f'按「{names[1]}」、「{names[0]}」看原件，只交原件名和原值對照的 JSON 物件。' if held else
                             f'先看「{names[1]}」再看「{names[0]}」，用原件名作鍵、原值作值交 JSON 物件。'),
             compact({name: ledger[name] for name in names[::-1]})),
        ]
        prefix = FRESH if held else 'original-presentation-train/'
        for intent, last, expected in variants:
            rows.append({'id': f'{prefix}{index}/{intent}', 'workflow': index, 'intent': intent,
                         'form': form, 'question': question, 'values': values, 'expected': expected,
                         'messages': [{'role': 'system', 'content': SYSTEM}] +
                                     [{'role': role, 'content': text} for role, text in [*history, ('user', last)]]})
    return rows
