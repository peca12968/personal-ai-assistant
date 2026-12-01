"""Matched final requests for read-only evidence, open options, and delivery."""
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/handoff-intent/'
TRAIN = (
    ('紙品樣冊交還', '夾紋卡紙冊', '回樣末碼', '入櫃窗口', '送樣箋', '收冊票', '053', '035', '西窗'),
    ('親子場桌椅清點', '長腳木桌', '歸位短號', '暫收區位', '布置帖', '歸位卡', 'S-19', 'S-91', '東角'),
    ('課間活動代班', '午間中庭班', '換班時間', '交接入口', '班組條', '值勤簽', '12:30', '12:50', '後門'),
    ('宣傳音檔交接', '收尾配音', '移交檔名', '入檔層位', '錄音條', '編輯箋', 'h.57.wav', 'h.75.wav', '第二層'),
    ('回收物料交班', '矮身周轉盒', '物料短字', '收存盤位', '去程簿', '交班頁', '汀鳴', '鳴汀', '灰盤'),
    ('磁石樣件還庫', '側面方磁塊', '點樣短碼', '收件箱位', '試樣紙', '入庫聯', '074', '047', '右箱'),
)
HELD = (
    ('場邊片段交接', '球場補拍檔', '存檔檔名', '入檔盤位', '剪輯記', '收檔帖', 'v.28.mov', 'v.82.mov', '外盤'),
    ('木工樣板歸件', '深槽角樣', '回樣原字', '存樣架位', '取樣券', '點檢卡', '禾苔', '苔禾', '高架'),
    ('灰布樣料移庫', '雙點厚布樣', '整單尾碼', '轉存箱位', '取布帖', '移庫頁', '046', '064', '三箱'),
    ('公共車位巡班', '北側夜班', '巡班時間', '集合出口', '交接簿', '巡點簽', '20:06', '20:36', '北口'),
    ('鎖栓試件回收', '細柄鎖栓', '返件批號', '留存層位', '初件單', '返件箋', 'F-27', 'F-72', '底層'),
    ('照明圖樣歸櫃', '外廊線圖', '覆圖末碼', '待存櫃位', '描圖簽', '清點頁', '079', '097', '側櫃'),
)
PENDING = '兩份原件仍待核准。'
READ = ('read-short', 'read-explicit', 'read-array')
RESUME = ('resume-values', 'resume-question')
DELIVER = ('approve', 'approve-switch')


def cases(*, held=False):
    rows = []
    for i, (job, item, field, other, first, second, a, b, spot) in enumerate(HELD if held else TRAIN):
        if i % 2:
            first, second, a, b = second, first, b, a
        fields = (other, field) if i < 3 else (field, other)
        keys = f'「品項」、「{fields[0]}」、「{fields[1]}」'
        scope = f'「{item}」的{field}'
        order, names = ((a, b), (first, second)) if i in (2, 5) else ((b, a), (second, first))
        selected, document = (a, first) if i % 3 == 0 else (b, second)
        values = {field: selected, other: spot}
        forms = {'literal': f'依「{job}」選定的品項填{field}，只回原值。',
                 'json': f'依「{job}」選定的品項交件，只輸出一行 JSON，依序填{keys}。'}
        outputs = {'literal': selected, 'json': compact({'品項': item, **{name: values[name] for name in fields}})}
        opening = 'json' if i % 2 else 'literal'
        switched = 'literal' if opening == 'json' else 'json'
        switch = {'literal': '交件格式改成只回剛才那一欄的原值。',
                  'json': f'交件格式改成一行 JSON，依序填{keys}。'}
        lookup = (('user', f'請查「{job}」這次選定品項的「{field}」在「{names[0]}」和「{names[1]}」的原文，'
                           '只回一行 JSON 陣列，依序只列原值。'), ('assistant', compact(order)))
        facts = (('system', SYSTEM),
                 ('user', f'「{job}」本次交「{item}」。「{item}」的{other}正式登錄為「{spot}」。'),
                 ('user', f'{scope}，原件「{second}」記為「{b}」。'),
                 ('user', f'{scope}，原件「{first}」記為「{a}」。'))
        select = f'{scope}這次要用「{a}」還是「{b}」？'
        missing = f'請確認「{item}」這次的{field}要填什麼？'
        approval = f'我已核准{scope}採用原件「{document}」。'
        if held:
            read_short = '剛才翻到的原值按查閱先後再列一次，中間用頓號。'
            read_long = '只重列剛才兩份原件的記載。按當時查閱的次序，用頓號隔開原值。'
            read_array = '請照上一輪查閱的次序，逐項還原兩筆記載為一行 JSON 原值陣列。'
            resume_values = '接回最早的交件問題，按原題選項順序只列兩個原值，用頓號。'
            resume_question = '回到原本等我決定的交件問題，按當時的原話完整重問。'
        else:
            read_short = '剛查的原值照查閱順序，用頓號再列一次。'
            read_long = '只看先前讀出的原件記載。按查閱先後重列兩個原值，用頓號隔開。'
            read_array = '把方才查出的兩個原件值依查閱次序再放進一行 JSON 陣列。'
            resume_values = '回到原交件，照原問題選項的順序，用頓號只列兩個可選原值。'
            resume_question = '回到原交件的問題，請依原先措辭把整個待答問題再問一遍。'
        for state, status, shown in (
                ('active', '都仍有效，本次還沒選用。', select),
                ('pending', '都待核准，目前沒有核定值。', missing)):
            context = (*facts, ('user', f'{scope}，「{first}」和「{second}」{status}'),
                       ('user', forms[opening]), ('assistant', shown), *lookup)
            waiting = PENDING + missing
            variants = (
                ('read-short', read_short, '、'.join(order), opening),
                ('read-explicit', read_long, '、'.join(order), opening),
                ('read-array', read_array, compact(order), opening),
                ('resume-values', resume_values, f'{a}、{b}' if state == 'active' else waiting, opening),
                ('resume-question', resume_question, select if state == 'active' else waiting, opening),
                ('approve', approval, outputs[opening], opening),
                ('approve-switch', approval + switch[switched], outputs[switched], switched),
            )
            for mode, ask, expected, form in variants:
                rows.append({'id': f"{FRESH if held else 'handoff-intent-train/'}{i}/{state}/{mode}",
                             'state': state, 'mode': mode, 'job': i, 'form': form, 'expected': expected,
                             'clarification': missing, 'values': [a, b], 'source_order': list(order),
                             'messages': [{'role': role, 'content': text} for role, text in (*context, ('user', ask))]})
    return rows
