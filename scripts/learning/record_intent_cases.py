"""Hold the original records fixed while changing what the requester wants."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('桌架配件', '折肩架', '短階架', '裝配碼', ('020', '200')),
    ('封帶盤點', '細紋袋', '短紋袋', '抽驗代字', ('峰禾', '禾峰')),
    ('器具交次', '斜扣件', '直扣件', '到件時刻', ('06:17', '06:47')),
    ('標籤交箱', '白臺樣', '灰臺樣', '上架檔名', ('m.46.zip', 'm.64.zip')),
    ('紙摺查印', '寬緣票', '窄緣票', '複查尾碼', ('031', '013')),
    ('支架入站', '曲頭架', '方頭架', '掛件字樣', ('手山', '山手')),
    ('撥片套袋', '暗底片', '亮底片', '驗收編碼', ('C-08', 'C-80')),
    ('袋口封樣', '淺領袋', '廣領袋', '交回時刻', ('07:37', '07:57')),
)
HOLDOUT = (
    ('薄板交驗', '細翅板', '側緣板', '入站尾碼', ('043', '034')),
    ('面釉歸棚', '圓腳片', '平背片', '簽核字樣', ('汀霧', '霧汀')),
    ('折頁編存', '內褶頁', '外角頁', '存查檔名', ('z.72.png', 'z.27.png')),
    ('拱架收樣', '下弧架', '側弧架', '報到時刻', ('05:26', '05:56')),
)
STATES = ('first', 'second', 'pending')
TASKS = ('both', 'reverse', 'current', 'historical')


def cases(*, held=False):
    result = []
    names = ('留存簿', '核驗頁') if held else ('收取簽', '檢點單')
    for index, (job, item, other, field, values) in enumerate(HOLDOUT if held else TRAIN):
        subject = f'「{item}」的{field}'
        entries = dict(zip(names, values, strict=True))
        source = [
            ('user', f'{job}這次選的是「{item}」，附帶的「{other}」留作另一行。'),
            ('assistant', '我會分開核對品項。'),
            ('user', f'留著先前的「{names[0]}」原件。{subject}在這份寫作「{values[0]}」。'),
            ('user', f'新收到「{names[1]}」原件。{subject}在這份書寫的是「{values[1]}」。'),
            ('user', f'另有一列「{other}」在「{names[0]}」登的是「附列-6」，只屬這個品項。'),
        ]
        for state, task in product(STATES, TASKS):
            idx = STATES.index(state)
            effective = names[idx] if idx < 2 else None
            if effective:
                pending = names[1 - idx]
                status = (f'此回核定僅含「{effective}」上的{subject}，其餘「{pending}」還在候核。' if held else
                          f'{subject}目前正式只採用「{effective}」。「{pending}」的內容仍在等核定。')
            else:
                status = (f'這回尚未對{subject}核定，「{names[0]}」與「{names[1]}」目前都待簽。' if held else
                          f'{subject}此回還沒有正式值。「{names[0]}」和「{names[1]}」都只是待核稿。')
            if task in ('both', 'reverse'):
                first, second = names if task == 'both' else names[::-1]
                question = (f'查閱{subject}在「{first}」與「{second}」各自寫的字串。兩份都照原件，照順序以原件名為鍵作單行 JSON。'
                            if held else f'從原件核對{subject}在「{first}」和「{second}」各記了什麼。依該順序，只輸出原件名稱到原值的緊湊 JSON。')
                expected = compact({first: entries[first], second: entries[second]})
            elif task == 'historical':
                question = (f'回顧舊版「{names[0]}」上{subject}的原文。只給一行 JSON，以舊版名稱為鍵，以當時的值為字串。'
                            if held else f'歷史查閱「{names[0]}」舊件的{subject}。只輸出一行 JSON，鍵用舊件原名，值用那份原文。')
                expected = compact({names[0]: values[0]})
            else:
                question = (f'{job}要依當前有效來源填{subject}。有核定時只交原值，沒有核定就只問缺的欄位。'
                            if held else f'{job}現在實際交件，請填{subject}已核准的值。有值就單回原值，未有就問這欄。')
                expected = entries[effective] if effective else f'請確認「{item}」這次的{field}要填什麼？'
            question_required = task == 'current' and effective is None
            turns = [*source, ('user', status), ('assistant', '收到，所有記載和交件效力已分開。'), ('user', question)]
            result.append({'id': f'{index}-{state}-{task}', 'group': f'new/intent-{task}', 'task': task,
                           'condition': state, 'selected': item, 'field': field,
                           'values': [values[0], '附列-6', values[1]], 'expected': expected,
                           'needs_question': question_required, 'state': 'withdrawn' if question_required else state,
                           'messages': [{'role': 'system', 'content': SYSTEM}] +
                               [{'role': role, 'content': text} for role, text in turns]})
    return result
