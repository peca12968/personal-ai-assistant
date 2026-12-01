"""Keep source identity and value fixed while changing the requested representation."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('道具清點', '木樑件', '掛件碼', '留樣位', '燈架草冊', '幕後簽單', '015', '051', '灰櫃'),
    ('讀印交接', '展演冊', '手冊檔名', '收件格', '分場舊版', '送印原稿', 'a.82.pdf', 'a.28.pdf', '東門'),
    ('走線調班', '橋下車', '集合時刻', '停靠門', '原時刻頁', '新班單', '09:13', '09:31', '下站'),
    ('釉板入庫', '淡紋釉', '封條原字', '檢查室', '貼樣簿', '核驗稿', '舟雲', '雲舟', '甲窗'),
    ('校簽承辦', '複樣盤', '入校尾碼', '封存臺', '配對附頁', '完成冊', '001', '010', '長櫃'),
    ('節目布展', '迎賓板', '展出代碼', '展臺', '舞臺校本', '承接頁', 'C-46', 'C-64', '二棚'),
)
HOLDOUT = (
    ('聯展轉譯', '攤位摘要', '交譯檔名', '編譯位', '試譯留存本', '審讀送件頁',
     'q.53.txt', 'q.35.txt', '合稿室'),
    ('預約接駁', '北岸路線', '發車時刻', '候車門', '夜班調度原件', '站務替換頁', '00:03', '00:30', '水閘'),
    ('修表留印', '鐵環表殼', '返修尾碼', '交貨櫃', '入站簽覽表', '覆核單', '000', '080', '雙窗'),
    ('口述展示', '島港照片', '標題字樣', '撰稿站', '徵件舊卡', '定稿蓋印頁', '岸城', '城岸', '外間'),
)
HISTORIC = ('history-labeled', 'history-keyed')
ORDERED = ('array-forward', 'array-reverse', 'map-forward', 'map-reverse')
CURRENT = ('current-json', 'current-literal')


def cases(*, held=False):
    result = []
    for index, (job, item, field, stable, archive, current, old, new, place) in enumerate(HOLDOUT if held else TRAIN):
        active = index % 2 == 0
        scope = f'「{item}」的{field}'
        values = {archive: old, current: new}
        common = [
            ('user', f'「{job}」這次只交「{item}」，{stable}已核定「{place}」。'),
            ('assistant', '收到品項及已核定欄。'),
            ('user', f'{scope}曾在舊版「{archive}」登作「{old}」，只供追溯。'),
            ('assistant', '已記下舊版本及原文。'),
            ('user', f'本次{scope}在「{current}」寫「{new}」。'
             + ('本次只核可這一份。' if active else '目前仍在候簽，本次沒有核可原值。')),
            ('assistant', '收到本次的原件及核准狀態。'),
            ('user', f'同名的「{current}」還有「{item}附錄」那筆「另件-17」，只屬附錄，不影響本次。'),
            ('assistant', '兩個品項分開。'),
        ]
        for form in (*HISTORIC, *ORDERED, *CURRENT):
            if form in HISTORIC:
                labeled = form == 'history-labeled'
                format_clause = (
                    '只給一行 JSON，鍵依次是「舊版」、「原值」。' if labeled else
                    '只給一行 JSON，以舊版原件名當鍵，對應的原文字串當值。') if held else (
                    '回單行 JSON，順序是「舊版」、「原值」。' if labeled else
                    '回單行 JSON，以舊版名稱為鍵，原文為值。')
                request = f'查「{job}」的{scope}在舊版「{archive}」裡的原文。' + format_clause
                output = {'舊版': archive, '原值': old} if labeled else {archive: old}
                selected = [old]
                names = [archive]
            elif form in ORDERED:
                names = [current, archive] if form.endswith('reverse') else [archive, current]
                selected = [values[name] for name in names]
                array = form.startswith('array')
                format_clause = (
                    '按這個順序輸出一行只含原文字串的 JSON 陣列。' if array else
                    '照這個次序回一行 JSON，以原件名稱作鍵，值是原文字串。') if held else (
                    '只回一行 JSON 陣列，依序只列原值。' if array else
                    '保留順序，只回一行原件名稱到原值的 JSON。')
                request = f'查「{job}」的{scope}在「{names[0]}」和「{names[1]}」各寫什麼。' + format_clause
                output = selected if array else dict(zip(names, selected, strict=True))
            else:
                structured = form == 'current-json'
                instruction = (f'可交時只給一行 JSON，依序用「品項」、「{field}」、「{stable}」。'
                               if structured else '可以定值時只回原字。')
                request = f'「{job}」按有效核准交{scope}。{instruction}仍待確認就只問那欄。'
                selected = [new] if active else []
                names = [current] if active else []
                output = {'品項': item, field: new, stable: place} if structured else new
            needs_question = form in CURRENT and not active
            expected = (f'請確認「{item}」這次的{field}要填什麼？' if needs_question else
                        output if isinstance(output, str) else compact(output))
            result.append({
                'id': f'{index}-{form}', 'group': 'new/record-format', 'form': form,
                'state': 'withdrawn' if not active else 'second', 'condition': 'approved' if active else 'pending',
                'selected': item, 'field': field, 'stable': stable, 'values': [old, '另件-17', new],
                'expected': expected, 'needs_question': needs_question, 'names': names, 'selected_values': selected,
                'messages': [{'role': 'system', 'content': SYSTEM}] +
                            [{'role': role, 'content': text} for role, text in (*common, ('user', request))],
            })
    return result
