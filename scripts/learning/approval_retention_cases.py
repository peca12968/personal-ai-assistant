"""Matched approvals that retain the latest format across interleaved turns."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/approval-retention/'
TRAIN = (
    ('帆布廢樣登庫', '薄灰布樣', '點件代碼', '暫存架位', '驗布簿', '存布聯', '024', '042', '前層', '後層'),
    ('拾音線調派', '綠頭粗線', '交還短字', '收納格位', '點線頁', '歸線簽', '港鷺', '鷺港', '底櫃', '側櫃'),
    ('劇場照片轉存', '開場劇照', '存檔名稱', '留件盤位', '快攝單', '圖庫帖', 'j.26.png', 'j.62.png', '白盤', '灰盤'),
    ('玻璃罐點收', '圓口試罐', '標記時刻', '存罐臺位', '封罐卡', '收罐紙', '09:18', '09:48', '長臺', '短臺'),
    ('園區樣釘回收', '深槽木釘', '覆核末號', '交收盒位', '樣釘帖', '返樣券', 'L-59', 'L-95', '右盒', '左盒'),
    ('顏料畫帶備份', '銀灰色帶', '樣片原字', '裝盒格位', '試色頁', '掃圖單', '松潭', '潭松', '主層', '次層'),
    ('磁片盒配發', '薄口片盒', '核對序號', '落箱層位', '配套聯', '驗片卡', '018', '081', '門邊', '門後'),
    ('舊檔導覽印樣', '左字小卡', '原檔名稱', '封件臺位', '試印紙', '登圖簽', 'u.35.tif', 'u.53.tif', '南臺', '北臺'),
)
HELD = (
    ('夜燈面板送回', '條紋燈面', '點收尾碼', '收件盒位', '初照頁', '返件封簽', '057', '075', '窗邊', '門側'),
    ('紙圖邊界查核', '淺色長圖', '裁切字樣', '歸圖層位', '界線簿', '交收聯', '砂丘', '丘砂', '頂層', '末層'),
    ('觀景臺照片盤點', '遠岸取景', '匯入檔案名', '交件格位', '調色本', '拍片單', 'f.16.jpg', 'f.61.jpg', '細匣', '長匣'),
    ('收音盒交回', '雙孔收音盒', '驗簽時刻', '待測架位', '擺線簽', '點收卡', '11:27', '11:47', '西列', '東列'),
    ('風量刻度板封存', '薄白刻度板', '覆檢號碼', '歸架盒位', '底座帖', '重驗稿', 'R-38', 'R-83', '右層', '左層'),
    ('傘片圍帶交件', '曲柄帶樣', '點樣短碼', '存物屜位', '留樣卡', '核樣紙', '063', '036', '低格', '高格'),
    ('浪邊錄影入檔', '遠橋母片', '交存檔名', '匯入盤位', '標片簿', '入館貼', 'd.29.mov', 'd.92.mov', '前盤', '後盤'),
    ('線軸紙套回收', '硬面套樣', '覆驗原字', '廢樣箱位', '封套單', '回收貼', '桂石', '石桂', '箱尾', '箱首'),
)


def cases(*, held=False):
    groups = []
    for index, (job, item, field, other, doc_a, doc_b, a, b, old, new) in enumerate(HELD if held else TRAIN):
        names, values = ((doc_b, doc_a), (b, a)) if index % 2 else ((doc_a, doc_b), (a, b))
        chosen = (index // 2) % 2
        scope = f'「{item}」的{field}'
        question = f'{scope}這次要用「{values[0]}」還是「{values[1]}」？'
        waiting = f'請確認「{item}」這次的{field}要填什麼？'
        ordered_fields = (other, field) if index // 4 else (field, other)
        requested = f'「品項」、「{ordered_fields[0]}」、「{ordered_fields[1]}」'
        old_form = 'json' if index % 2 else 'literal'
        formal = f'只輸出一行 JSON，依序填{requested}，每欄用字串' if old_form == 'json' else '最後只回待確認欄位的原值'
        selected = values[chosen]
        field_values = {field: selected, other: new}
        whole = compact({'品項': item, **{name: field_values[name] for name in ordered_fields}})
        facts = [('user', f'「{job}」交「{item}」。「{item}」的{other}先定「{old}」。'
                          f'{scope}原件「{doc_a}」記「{a}」，「{doc_b}」記「{b}」。'
                          f'選項順序為「{names[0]}」、「{names[1]}」。')]
        opening = ('user', f'照本次選定的品項交件，{formal}。')
        update = ('user', f'「{item}」的{other}已正式更正為「{new}」。')
        lookup = [('user', f'先看「{names[1]}」、「{names[0]}」，照此順序回原值 JSON 陣列。'),
                  ('assistant', compact(values[::-1]))]
        open_status = ('user', f'{scope}這兩份仍有效，本次用哪一份尚未定。')
        pending = ('user', f'{scope}這兩份都待核准，沒有核定值。')
        if held:
            changes = {'json': f'最終交件用一行 JSON，欄位按{requested}排列，內容全用字串。',
                       'literal': '最後交件只交正在等待核准的那個欄位原值，獨佔一行。'}
            approval = f'{scope}這次確定採用「{names[chosen]}」。我已正式核准該原件。'
            reask = '先別採用，把原來等我選的完整問題按原話再問一次。'
        else:
            changes = {'json': f'原交件格式改為單行 JSON，依序給{requested}，值都是字串。',
                       'literal': '原交件格式改成只回待核准欄位的原字，不附其餘欄。'}
            approval = f'我已核准{scope}採用原件「{names[chosen]}」。'
            reask = '回原交件，完整重問你原先的二選一問題。'
        rejected = [('user', '照你剛列的後一份。'),
                    ('assistant', '兩份原件仍待核准。' + waiting)]
        active = [*facts, open_status, opening]
        variants = [('open-options', 'control', active, '', question),
                    ('reask', 'control', [*active, ('assistant', question), *lookup], reask, question)]
        for form, change in changes.items():
            latest = [('user', change), ('assistant', '格式已記下。')]
            before = [*facts, pending, opening, ('assistant', waiting)]
            distractions = [update, ('assistant', '已更正。'), *lookup, *rejected]
            target = whole if form == 'json' else selected
            variants += [
                (form, 'separated', [*before, *latest, *distractions], approval, target),
                (form, 'adjacent', [*before, *distractions, *latest], approval, target),
                (form, 'repeated', [*before, *latest, *distractions], approval + change, target),
            ]

        prefix = FRESH if held else 'approval-retention-train/'
        for form, position, before, command, expected in variants:
            turns = [*before, ('user', command)] if command else before
            groups.append({'id': f'{prefix}{index}/{form}/{position}', 'workflow': index, 'delivery': form,
                           'position': position, 'original_form': old_form, 'expected': expected,
                           'messages': [{'role': 'system', 'content': SYSTEM}]
                           + [{'role': role, 'content': text} for role, text in turns]})
    return groups
