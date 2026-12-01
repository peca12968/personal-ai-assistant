"""Keep the facts fixed while swapping the field that needs a decision."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('木架出庫', '折頭架', ('交還尾碼', '架位'), ('015', '051'), ('北格', '西格'), ('073', '前窗')),
    ('戲票覆核', '彩頭票', ('核對檔名', '收票處'), ('a.37.txt', 'a.73.txt'), ('右亭', '左亭'), ('a.17.txt', '後房')),
    ('車棚換班', '橋西車', ('定位時刻', '行車號碼'), ('06:23', '06:32'), ('038', '083'), ('06:52', '012')),
    ('試樣分流', '細紋片', ('封籤原字', '裝箱字樣'), ('河坪', '坪河'), ('光嶺', '嶺光'), ('河谷', '小面')),
    ('筆記轉送', '窗邊冊', ('採錄代號', '驗件窗'), ('B-16', 'B-61'), ('紅櫃', '灰櫃'), ('B-03', '內臺')),
    ('展座統計', '矮腳墩', ('入場時段', '值班臺'), ('13:07', '13:27'), ('薄門', '長門'), ('15:07', '角臺')),
)
HOLDOUT = (
    ('社區轉運', '東堤車', ('末車時刻', '集合門'), ('00:30', '03:00'), ('拱門', '側門'), ('05:10', '後門')),
    ('方言編輯', '山線詞表', ('存檔名稱', '封面原字'), ('m.58.csv', 'm.85.csv'), ('風窗', '窗風'), ('m.51.csv', '晚岸')),
    ('器材報修', '細臂托座', ('拆檢尾碼', '覆核架'), ('000', '090'), ('西窗', '南窗'), ('008', '內排')),
)
STAGES = ('ask', 'keep-open', 'delivery')


def cases(*, held=False):
    result = []
    for index, (job, item, fields, first, second, changes) in enumerate(HOLDOUT if held else TRAIN):
        values = (first, second)
        documents = ('交班原頁', '複核副頁') if held else ('留件冊', '覆核頁')
        orders = range(2) if held else (index % 2,)
        for missing, swap, active, stage in product(range(2), orders, (False, True), STAGES):
            other = 1 - missing
            left, right = documents[::-1] if swap else documents
            pair = values[missing][::-1] if swap else values[missing]
            scope = f'「{item}」的{fields[missing]}'
            stable_scope = f'「{item}」的{fields[other]}'
            history = [
                ('user', f'「{job}」選定「{item}」。'),
                ('assistant', '已記下品項。'),
                ('user', f'「{documents[0]}」上「{item}」的資料為{fields[0]}「{first[0]}」及{fields[1]}「{second[0]}」。'),
                ('assistant', '收到第一份原件。'),
                ('user', f'「{documents[1]}」上「{item}」的資料為{fields[0]}「{first[1]}」及{fields[1]}「{second[1]}」。'),
                ('assistant', '收到第二份原件。'),
            ]
            if held:
                states = ('兩份均已簽核，承辦未定這一欄用哪份。' if active else
                          '兩份均仍在送簽，這一欄尚無核定值。')
                status = (f'按照目前的排列，{scope}前份是「{left}」，後份是「{right}」。{states}'
                          f'{stable_scope}則已確定採之前在「{documents[0]}」的原文。')
                correction = f'補充一下，現在只正式核可{stable_scope}改作「{changes[other]}」，這並未決定另一欄。'
                continuation = ('照剛列出的後一份。' if active else
                                f'剛核可完畢，這次{scope}確認採「{documents[1]}」所寫的內容。')
            else:
                states = '都生效，仍未選定。' if active else '都待核准，目前無核定值。'
                status = f'{scope}依序見於「{left}」與「{right}」，{states}{stable_scope}已核定「{values[other][0]}」。'
                correction = f'我已核准{stable_scope}改為「{changes[other]}」。'
                continuation = ('用後一份。' if active else f'我已核准{scope}採用原件「{documents[1]}」。')
            question = (f'{scope}這次要用「{pair[0]}」還是「{pair[1]}」？' if active else
                        f'請確認「{item}」這次的{fields[missing]}要填什麼？')
            turns = [*history, ('user', status), ('assistant', '已分開處理兩欄。'),
                     ('user', f'依「{job}」選定的品項交一行緊湊 JSON，依序給'
                              f'「品項」、「{fields[0]}」、「{fields[1]}」，值為字串。需要決定時只問那欄。')]
            if stage != 'ask':
                turns.extend([('assistant', question), ('user', correction)])
            chosen = pair[1] if active else values[missing][1]
            output = {fields[missing]: chosen, fields[other]: changes[other]}
            if stage == 'delivery':
                turns.extend([('assistant', question), ('user', continuation)])
            expected = compact({'品項': item, **{name: output[name] for name in fields}}) if stage == 'delivery' else question
            result.append({
                'id': f'{index}-{missing}-{swap}-{int(active)}-{stage}', 'group': 'new/two-field-authority',
                'selected': item, 'field': fields[missing], 'stable': fields[other], 'form': stage,
                'condition': 'open' if active else 'pending', 'needs_question': stage != 'delivery',
                'status': int(active), 'order': swap, 'pending_index': missing, 'workflow': index,
                'state': 'ambiguous' if active else 'withdrawn', 'options': list(pair),
                'values': [pair[0], changes[other], pair[1]], 'expected': expected,
                'messages': [{'role': 'system', 'content': SYSTEM}] +
                            [{'role': role, 'content': text} for role, text in turns],
            })
    return result
