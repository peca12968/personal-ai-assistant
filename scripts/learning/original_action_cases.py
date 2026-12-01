"""Distinguish choosing, re-listing, and reading sources in the same work state."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/original-action/'
TRAIN = (
    ('滑軌標記回填', '雙折滑座', '覆驗末位', '校驗箱位', '進料卡', '覆線表', '060', '006', '高格', '低格'),
    ('劇照移交', '暮色底片', '圖庫檔名', '收存櫃', '洗印袋', '入片簽', 'n.47.tif', 'n.74.tif', '窄櫃', '邊櫃'),
    ('果梗抽檢', '長柄果樣', '標籤文字', '候樣區', '首抽聯', '複核章', '斑雨', '雨斑', '門邊', '廊下'),
    ('民樂節排臺', '轉調鼓組', '到場合表時間', '器材門', '調音帖', '交場紙', '08:19', '08:49', '北門', '西門'),
    ('搭扣批次上架', '三孔銅扣', '檢件號碼', '進倉格', '前驗冊', '封袋聯', 'J-29', 'J-92', '橫架', '角層'),
    ('點譜素材歸檔', '低聲譜面', '輸出檔名', '轉交盤', '記拍紙', '驗譜頁', 'D.38.pdf', 'D.83.pdf', '青盤', '白盤'),
    ('岸帶地層填冊', '薄礫樣盤', '記錄原字', '採樣層位', '灘線簽', '初測簿', '霧岬', '岬霧', '第二層', '第四層'),
    ('展示推車交收', '短身架車', '離站時刻', '出口通道', '庫站券', '交車卡', '11:38', '11:58', '東廊', '偏廊'),
)
HELD = (
    ('漆面樣板還庫', '淺金方樣', '盤點短碼', '收件格', '封漆頁', '返庫冊', '305', '350', '左格', '右層'),
    ('聽寫母帶入檔', '副軌帶盒', '入館檔名', '調帶盒位', '防磁簽', '收錄頁', 'a.16.wav', 'a.61.wav', '側盒', '木格'),
    ('山徑燈點確認', '谷口引燈', '初亮時刻', '供電櫃位', '布線卡', '試燈紙', '18:22', '18:42', '牆邊', '窄間'),
    ('紙箋版號核對', '細花小箋', '封面印字', '封套欄位', '刻版簿', '配色券', '泉角', '角泉', '首欄', '末欄'),
    ('合唱衣帽點收', '平領背衣', '領收末碼', '入架巷位', '試穿帖', '報到簽', 'V-48', 'V-84', '棚後', '側巷'),
    ('試管批次交接', '平嘴短管', '辨識號碼', '運樣架位', '測長籤', '封管聯', '090', '009', '白架', '頂層'),
    ('港圖浮標著色', '淺水浮牌', '資料檔名', '歸檔筒位', '航線冊', '水位卡', 'B.49.svg', 'B.94.svg', '紅筒', '灰筒'),
    ('申請章比對', '弧口印章', '認可短字', '點驗盤位', '印樣單', '備查票', '榆坡', '坡榆', '平盤', '邊盤'),
)


def cases(*, held=False):
    rows = []
    for index, (job, item, field, other, left, right, a, b, old, new) in enumerate(HELD if held else TRAIN):
        order = (right, left) if index % 2 else (left, right)
        ledger = {left: a, right: b}
        chosen = (index // 2) % 2
        selected = order[chosen]
        object_order = order[::-1] if index // 4 else order
        target = f'「{item}」的{field}'
        question = f'{target}這次要用「{ledger[order[0]]}」還是「{ledger[order[1]]}」？'
        form = 'json' if index % 2 else 'literal'
        request = (f'照這次選的品項交{field}，只回原值。' if form == 'literal' else
                   f'照這次選的品項交一行 JSON，鍵依序為「品項」、「{other}」、「{field}」，全用字串。')
        delivery = ledger[selected] if form == 'literal' else compact({'品項': item, other: new, field: ledger[selected]})
        history = [
            ('user', f'「{job}」選「{item}」。「{item}」的{other}原登記「{old}」。'),
            ('assistant', '已記錄所選品項。'),
            ('user', f'{target}的原件「{left}」記「{a}」，原件「{right}」記「{b}」。'),
            ('user', f'{target}的「{order[0]}」和「{order[1]}」都有效，選哪份待定，依這裡的順序列出。'),
            ('user', request), ('assistant', question),
            ('user', f'「{item}」的{other}已核准改為「{new}」。'), ('assistant', question),
        ]
        if index % 4 >= 2:
            history.extend([
                ('user', f'按「{order[1]}」、「{order[0]}」的次序先查原值，回 JSON 陣列。'),
                ('assistant', compact([ledger[name] for name in order[::-1]])),
                ('user', '回到原交件。'), ('assistant', question),
            ])

        relative = ('前一份', '後一份')[chosen]
        numeral = ('第一份', '第二份')[chosen]
        variants = [
            ('choose', 'relative', (f'照你前面擺出的{relative}，請交件。' if held else
                                    f'照你剛列的{relative}交件。'), delivery),
            ('choose', 'numeral', (f'就取你重提的{numeral}。' if held else f'採用剛列的{numeral}。'), delivery),
            ('choose', 'named', (f'我選「{selected}」這份來交件。' if held else f'交件採原件「{selected}」。'), delivery),
            ('relist', 'plain', ('把待選的兩份按原順序念一次，我再決定。' if held else
                                  '我還在想，請把選項原樣再列一次。'), question),
            ('relist', 'after-lookup', ('回到剛才那句讓我二選一的問題，重說一遍。' if held else
                                         '請照剛才的排序重問一次要選哪份。'), question),
        ]
        for kind, names in (('forward', order), ('reverse', order[::-1])):
            left_name, right_name = names
            variants.append(('lookup', kind, (
                f'我要核對原件：照「{left_name}」接「{right_name}」取值，只給我一個含原值的 JSON 陣列。' if held else
                f'核對兩張原件，按「{left_name}」、「{right_name}」只輸出原值的 JSON 陣列。'),
                compact([ledger[name] for name in names])))
        first, second = object_order
        variants.append(('lookup', 'named-map', (
            f'查「{first}」再查「{second}」，只交一行 JSON 物件。鍵用完整原件名，值照原樣抄。' if held else
            f'依序查「{first}」、「{second}」，回一行 JSON 物件，鍵為原件名，值為對應原值。'),
            compact({name: ledger[name] for name in object_order})))

        prefix = FRESH if held else 'original-action-train/'
        for intent, variant, last, expected in variants:
            rows.append({'id': f'{prefix}{index}/{intent}/{variant}', 'workflow': index,
                         'intent': intent, 'variant': variant, 'form': form, 'question': question,
                         'selected': ledger[selected], 'names': list(order), 'ledger': ledger, 'expected': expected,
                         'messages': [{'role': 'system', 'content': SYSTEM}] +
                                     [{'role': role, 'content': text} for role, text in [*history, ('user', last)]]})
    return rows
