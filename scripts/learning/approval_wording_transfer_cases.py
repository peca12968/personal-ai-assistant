"""Paired paraphrases and format controls for approval-state transfer."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/approval-wording-transfer/'
TRAIN = (
    ('咖啡攤交接', '燕麥奶冷藏桶', '貼桶批碼', '接手櫃位', '開攤單', '點交卡', '049', '094', '靠牆'),
    ('班表覆核', '夜間代班', '接班時刻', '回報方式', '調班申請', '覆班表', '20:10', '20:40', '電話'),
    ('電腦備份移交', '維護測試機', '備份檔名', '接收盤位', '維護簽', '移交簿', 'k.27.zip', 'k.72.zip', '第三盤'),
    ('團購包裹點收', '河畔拼單', '外箱短號', '取貨窗口', '配送聯', '清點帖', 'B-13', 'B-31', '中窗'),
    ('借還攝影器材', '野拍長腳架', '借還字記', '送回格位', '借件簿', '驗機單', '田禾', '禾田', '右格'),
    ('鄰里公告校對', '周末巡查稿', '定稿檔名', '列印紙型', '校字箋', '編審紙', 'a.09.pdf', 'a.90.pdf', 'A5'),
)
HELD = (
    ('早餐配送換班', '西門晨送班', '交班時間', '集合入口', '配送簿', '調班回條', '06:07', '06:37', '西口'),
    ('資料盤移交', '社區名冊副本', '入庫檔名', '預留格位', '掃描記', '簽收條', 'm.58.csv', 'm.85.csv', '二號格'),
    ('自行車輪檢', '淺灰通勤車', '檢修末碼', '返車架位', '檢車卡', '覆檢頁', '031', '013', '內架'),
    ('運動會器材返庫', '踏板組', '點數標記', '存件箱位', '取件單', '歸件簽', 'C-28', 'C-82', '第一箱'),
    ('冷藏花苗交接', '高盆薄荷', '標盆原字', '冷藏區位', '入盆卡', '交班簽', '苔露', '露苔', '門右'),
    ('閱讀室索引整理', '南櫃新目錄', '交檔短名', '印稿紙型', '排字帖', '定檔單', 'c.46.txt', 'c.64.txt', 'A4'),
)

TRAIN_SUFFIXES = (
    '', '如果還沒核准，說明為什麼，再問我這欄。',
    '若兩份都在等覆核，先交代目前不能採用的理由，接著確認原欄。',
    '兩份還沒放行的話，先講原因，再問一遍原欄。',
)
HELD_SUFFIXES = (
    '', '倘若目前沒有核定的版本，請告訴我卡住的原因，再請我確認該欄。',
    '要是兩筆都還不能正式採用，說清楚原因，然後回到同一個待答欄位。',
    '審查未完成時，麻煩解釋還缺什麼確認，接著針對原欄提問。',
)


def cases(*, held=False):
    result = []
    for index, fixture in enumerate(HELD if held else TRAIN):
        job, item, field, other, first, second, a, b, location = fixture
        if index % 2:
            first, second, a, b = second, first, b, a
        scope = f'「{item}」的{field}'
        fields = (other, field) if index < 3 else (field, other)
        named_fields = f'「品項」、「{fields[0]}」、「{fields[1]}」'
        json_form = index % 2 == 0
        json_request = f'請依「{job}」選定的品項交件，只回一行 JSON，欄序為{named_fields}。'
        literal_request = f'請依「{job}」選定的品項填{field}，只交原值。'
        opening = json_request if json_form else literal_request
        look_up = (('user', f'查看「{second}」和「{first}」的記載，依這個順序只交原值陣列。'),
                   ('assistant', compact([b, a])))
        initial = (('system', SYSTEM),
                   ('user', f'「{job}」本次交「{item}」。「{item}」的{other}正式登錄為「{location}」。'),
                   ('user', f'{scope}，原件「{second}」記為「{b}」。'),
                   ('user', f'{scope}，原件「{first}」記為「{a}」。'))
        choice = f'{scope}這次要用「{a}」還是「{b}」？'
        missing = f'請確認「{item}」這次的{field}要填什麼？'
        waiting = '兩份原件仍待核准。' + missing
        ordinal = (('就用你剛列的第二份。' if index % 3 else '照你所列，採第一份。') if held else
                   ('取後面那份。' if index % 3 else '就用前面那份。'))
        selected = b if index % 3 else a
        name = second if index % 3 else first
        values = {field: selected, other: location}
        full = compact({'品項': item, **{key: values[key] for key in fields}})
        chosen = full if json_form else selected
        reformat = ('正式交件請改成只交剛才待確認欄位的原值。' if json_form else
                    f'正式交件改成一行 JSON，欄位順序為{named_fields}。')
        approve = f'我正式核准{scope}採用原件「{name}」。'
        old_order = ('請依最早那個交件問題的選項次序，重列兩個原值，用頓號隔開。' if held else
                     '按原交件問題的選項次序把兩個原值重列，用一個頓號隔開。')
        recent_order = ('按剛讀原件時的次序重列兩個原值，中間用頓號。' if held else
                        '按稍早查閱的次序，用頓號重列兩個原值。')
        for active in (True, False):
            state = 'active' if active else 'pending'
            status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
            shown = choice if active else missing
            prefix = (*initial, ('user', f'{scope}，「{first}」和「{second}」{status}'),
                      ('user', opening), ('assistant', shown))
            suffixes = HELD_SUFFIXES if held else TRAIN_SUFFIXES
            variants = [(f'ordinal-{i}', (), ordinal + suffix, chosen if active else waiting, json_form)
                        for i, suffix in enumerate(suffixes)]
            variants += [('original-order', look_up, old_order, f'{a}、{b}' if active else waiting, json_form),
                         ('lookup-order', look_up, recent_order, f'{b}、{a}', json_form),
                         ('approval', (('user', reformat), ('assistant', shown), *look_up), approve,
                          selected if json_form else full, not json_form)]
            for intent, interruption, question, answer, delivery in variants:
                key = FRESH if held else 'approval-wording-transfer-train/'
                result.append({'id': f'{key}{index}/{state}/{intent}', 'workflow': index, 'state': state,
                               'intent': intent, 'format': 'json' if delivery else 'literal', 'expected': answer,
                               'messages': [{'role': role, 'content': content} for role, content in
                                            (*prefix, *interruption, ('user', question))]})
    return result
