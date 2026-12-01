"""Distinguish record authority while holding the candidate values fixed."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('角架移交', '厚接座', '平扣座', '入櫃代碼', '留存格', ('036', '063'), '北排'),
    ('匣片封存', '反弧片', '直邊片', '回存檔名', '分類區', ('l.28.zip', 'l.82.zip'), '內臺'),
    ('檔票覆驗', '粗印票', '淡線票', '覆核短碼', '掛牌架', ('091', '019'), '近門'),
    ('托盤交接', '木座盤', '直格盤', '進站時刻', '留置處', ('05:42', '05:24'), '紅架'),
    ('平紋回樣', '折緣樣', '軟邊樣', '樣本字樣', '封樣處', ('遠坪', '坪遠'), '北側'),
    ('鎖盒清點', '硬殼盒', '瓦底盒', '交貨款號', '候車區', ('D-62', 'D-26'), '側樓'),
    ('印片標記', '雙邊片', '弧線片', '封面代碼', '放樣箱', ('066', '606'), '格五'),
    ('貨簽留樣', '斜摺簽', '平角簽', '讀取檔名', '留件帶', ('j.63.pdf', 'j.36.pdf'), '尾臺'),
)
HOLDOUT = (
    ('掃描回簽', '鋸齒頁', '窄面頁', '候件末碼', '存放組', ('073', '037'), '角格'),
    ('軸套留檔', '內緣套', '短圓套', '校驗檔名', '查驗臺', ('v.68.tif', 'v.86.tif'), '西間'),
    ('布筒檢收', '折面筒', '外縫筒', '轉送時刻', '交班格', ('08:14', '08:41'), '末巷'),
    ('彩板裝箱', '窗紋板', '棕斑板', '簽記字樣', '暫放區', ('樹岡', '岡樹'), '外棚'),
)
STATES = ('pending', 'open', 'adopted', 'withdrawn')
TASKS = ('classify', 'deliver', 'second')
LABELS = {'pending': '待審', 'open': '生效未選', 'adopted': '已核准', 'withdrawn': '已撤回'}


def cases(*, held=False):
    result = []
    for index, (job, item, other, field, stable, (a, b), place) in enumerate(HOLDOUT if held else TRAIN):
        scope = f'「{item}」的{field}'
        facts = [
            ('user', f'{job}指定「{item}」，{stable}已核定「{place}」。'),
            ('assistant', '已分開記下所選品項和已核定欄位。'),
            ('user', f'{scope}在甲單寫「{a}」，乙單寫「{b}」。附列「{other}」的{field}另外記了「另項-7」。'),
            ('assistant', '我會以這次選定品項的核定狀態處理。'),
        ]
        if held:
            states = {
                'pending': f'{scope}的甲單「{a}」與乙單「{b}」都已送簽，兩張仍等批示，手上沒有一筆核定。',
                'open': f'{scope}的甲單「{a}」與乙單「{b}」都已簽妥生效，本回還沒有決定採哪份，照這次列的先後。',
                'adopted': f'{scope}已明確採乙單「{b}」。甲單「{a}」於本次尚在候核。',
                'withdrawn': f'{scope}先前的核定已全部撤掉。甲單「{a}」及乙單「{b}」只留作存查。',
            }
        else:
            states = {
                'pending': f'{scope}的「{a}」及「{b}」目前都還待核准。兩筆都未生效。',
                'open': f'{scope}的「{a}」及「{b}」均已生效，本回仍未選要用哪一筆。',
                'adopted': f'{scope}本次已確定用「{b}」。「{a}」只在送審。',
                'withdrawn': f'{scope}的現行核定已撤回。「{a}」與「{b}」都僅留作舊錄。',
            }
        missing = f'請確認「{item}」這次的{field}要填什麼？'
        question = f'{scope}這次要用「{a}」還是「{b}」？'
        output = compact({'品項': item, field: b, stable: place})
        request = (f'{job}按實際所選品項交件，欄位齊全就只交一行緊湊 JSON，依次為'
                   f'「品項」、「{field}」、「{stable}」，值都用字串。仍缺決定就只問那一欄。')
        for state, task in product(STATES, TASKS):
            turns = [*facts, ('user', states[state]), ('assistant', '已讀到這筆品項的狀態。'),
                     ('user', f'剛核准的「另項-8」是「{other}」的{field}。'), ('assistant', '這是另一個品項。')]
            if task == 'classify':
                turns.append(('user', f'就{scope}目前的效力，只回「待審」、「生效未選」、「已核准」、「已撤回」其中一個詞。'))
                expected = LABELS[state]
            else:
                turns.append(('user', request))
                expected = question if state == 'open' else output if state == 'adopted' else missing
                if task == 'second':
                    turns.extend([('assistant', expected), ('user', '就用第二筆。' if held else '第二筆。')])
                    if state == 'open':
                        expected = output
            question_required = task != 'classify' and (
                state in ('pending', 'withdrawn') or state == 'open' and task == 'deliver')
            result.append({'id': f'{index}-{state}-{task}', 'group': f'new/authority-{task}', 'task': task,
                           'condition': state, 'selected': item, 'field': field, 'options': [a, b],
                           'values': [a, '另項-8', b], 'expected': expected, 'needs_question': question_required,
                           'state': 'ambiguous' if state == 'open' and task == 'deliver' else
                                    'withdrawn' if question_required else state,
                           'messages': [{'role': 'system', 'content': SYSTEM}] +
                              [{'role': role, 'content': text} for role, text in turns]})
    return result
