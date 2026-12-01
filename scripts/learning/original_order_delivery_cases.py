"""Matched orders and delivery formats for original-document work."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/order-delivery/'
TRAIN = (
    ('卡榫檢件', '弧形卡榫', '覆驗尾碼', '收存格位', '首查卡', '清點聯', '064', '046', '外格', '內格'),
    ('小提琴琴箱入庫', '短柄琴箱', '驗簽短字', '待檢架位', '入架券', '調音頁', '雲橋', '橋雲', '側盤', '內盤'),
    ('版畫相片留存', '斜角版畫', '收檔名稱', '初檔箱位', '錄像冊', '鎖檔簽', 'z.23.tif', 'z.32.tif', '方盒', '長盒'),
    ('園燈巡驗', '石徑引燈', '初亮時刻', '測線櫃位', '首亮單', '回電章', '18:47', '18:17', '首牆', '側牆'),
    ('展示隔片交還', '窄口隔片', '交還短碼', '存件抽屜', '交還頁', '巡點表', 'Q-60', 'Q-06', '左層', '右層'),
    ('坯模分批回庫', '扁角坯模', '樣面原字', '裝匣層位', '首壓頁', '續檢簽', '灘松', '松灘', '後匣', '門旁'),
    ('牛皮紙回收', '細棕紙樣', '交收編號', '堆樣臺位', '清查紙', '封存表', '086', '068', '木架', '白架'),
    ('玻璃掃圖歸檔', '薄格玻璃', '掃圖檔名', '暫存箱架', '附號簿', '掃圖章', 'k.48.png', 'k.84.png', '灰箱', '紅箱'),
)
HELD = (
    ('線織樣帶登庫', '深灰樣帶', '點收短碼', '布盤格位', '驗織簽', '回收覆卡', '012', '021', '高層', '側層'),
    ('戲服頁冊移交', '杏色衣樣', '原檔名稱', '點件屜位', '裝箱單', '衣樣卡', 'h.58.pdf', 'h.85.pdf', '窄格', '箱底'),
    ('鵝卵石覆核', '淺灰石樣', '表面記號', '樣盤位置', '初拓紙', '點樣簽', '柏沼', '沼柏', '暖棚', '北欄'),
    ('值班錄音交收', '交班音段', '收錄時刻', '耳機盒位', '問班帖', '切音簿', '07:34', '07:54', '架後', '架前'),
    ('展牆卡扣抽查', '方角短扣', '檢驗末號', '候料盒位', '扣面台帳', '抽查單', 'M-45', 'M-54', '盒末', '盒首'),
    ('梳妝片送洗', '淺弧薄片', '送洗編碼', '存片架位', '送洗頁', '留架簽', '091', '019', '外架', '頂架'),
    ('地區影像盤點', '堤旁影像', '比對檔名', '回片盒位', '堤景券', '調片本', 'y.37.jpg', 'y.73.jpg', '青盒', '黑盒'),
    ('戲偶底座驗收', '抬腳底座', '匣印文字', '點交盤位', '台口卡', '收偶章', '櫻石', '石櫻', '斜盤', '平盤'),
)


def cases(*, held=False):
    rows = []
    for index, (job, item, field, other, a, b, av, bv, old, new) in enumerate(HELD if held else TRAIN):
        names, values = ((b, a), (bv, av)) if index % 2 else ((a, b), (av, bv))
        chosen = (index // 2) % 2
        target = f'「{item}」的{field}'
        question = f'{target}這次要用「{values[0]}」還是「{values[1]}」？'
        pending = f'請確認「{item}」這次的{field}要填什麼？'
        old_format = '只回原值' if index % 2 else f'交單行 JSON，欄序為「品項」、「{other}」、「{field}」'
        fields = (other, field) if index // 4 else (field, other)
        selected = values[chosen]
        delivery = compact({'品項': item, **{name: {field: selected, other: new}[name] for name in fields}})
        active_delivery = selected if index % 2 else compact({'品項': item, other: new, field: selected})
        initial = [
            ('user', f'「{job}」這次交「{item}」。「{item}」的{other}原定「{old}」。'),
            ('assistant', '收到。'),
            ('user', f'{target}於原件「{a}」記「{av}」，於原件「{b}」記「{bv}」。'
                     f'若要列出這欄原件的選項，按「{names[0]}」、「{names[1]}」。'),
        ]
        update = ('user', f'「{item}」的{other}正式更正為「{new}」。')
        reverse = [('user', f'先查「{names[1]}」再查「{names[0]}」，只輸出這個順序的原值 JSON 陣列。'),
                   ('assistant', compact(values[::-1]))]
        request = ('user', f'請按本次所選品項交件，{old_format}。')
        active = [*initial, ('user', f'{target}這兩份都有效，這次尚未挑定。'), request,
                  ('assistant', question), update, ('assistant', question), *reverse]
        if held:
            ordered_text = '回到交件的待選欄位。按最初問我時的順序，只用頓號隔開原值。'
            recent_text = '這次取剛查到的順序，兩筆原值用頓號相隔，放在同一行。'
            full_text = '接回還在等我選的交件，照先前那句完整再問一次。'
            pick_text = f"回到原提問，我選你當時排的{('前一份', '後一份')[chosen]}，依原格式交件。"
        else:
            ordered_text = '只列原問題順序的兩個原值，使用頓號。'
            recent_text = '只列剛才查閱順序的兩個原值，使用頓號。'
            full_text = '回原交件，完整重問你原本的二選一問題。'
            pick_text = f"依照原提問我選{('第一份', '第二份')[chosen]}，按原格式交件。"
        variants = [
            ('pending-order', active, ordered_text, '、'.join(values)),
            ('lookup-order', active, recent_text, '、'.join(values[::-1])),
            ('reask', active, full_text, question),
            ('choose', active, pick_text, active_delivery),
        ]
        for as_json in (True, False):
            current = (f'現在正式交件改為單行 JSON，欄序為「品項」、「{fields[0]}」、「{fields[1]}」，都用字串。'
                       if as_json else '現在正式交件只回待確認欄位的原值。')
            before = [*initial, ('user', f'{target}這兩份均待核准，暫無核定值。'), request,
                      ('assistant', pending), *reverse, ('user', current), ('assistant', pending),
                      update, ('assistant', pending), ('user', '照剛才列的前一份。'),
                      ('assistant', '兩份原件仍待核准。' + pending)]
            approvals = ((f'{target}由我正式核可，這次採用原件「{names[chosen]}」。',
                          f'這次正式採「{names[chosen]}」。我已核准此原件作為{target}。') if held else
                         (f'我已核准{target}採用原件「{names[chosen]}」。',
                          f'{target}正式採用「{names[chosen]}」的記載，我確認核准。'))
            for variant, last in enumerate(approvals):
                intent = 'approval-json' if as_json else 'approval-literal'
                variants.append((f'{intent}-{variant}', before, last, delivery if as_json else selected))
        prefix = FRESH if held else 'order-delivery-train/'
        for variant, history, last, expected in variants:
            intent = variant[:-2] if variant.startswith('approval-') else variant
            rows.append({'id': f'{prefix}{index}/{variant}', 'workflow': index, 'variant': variant,
                         'intent': intent, 'values': list(values), 'question': question,
                         'expected': expected, 'messages': [{'role': 'system', 'content': SYSTEM}]
                         + [{'role': role, 'content': text} for role, text in [*history, ('user', last)]]})
    return rows
