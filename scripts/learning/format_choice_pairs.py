"""Synthetic pairs for preserving or changing delivery format across a record lookup."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


TRAIN = (
    ('苗圃材具清冊', '木柄澆水器', '領用號碼', '擺放層位', '算料簽', '收整表', '012', '021', '下層', '頂層'),
    ('海洋聲紋入冊', '岸灣錄音', '備份檔名', '架上位置', '初匣紙', '複錄簿', 's.25.wav', 's.52.wav', '右翼', '後架'),
    ('維修臺連線', '布線端盒', '識別短碼', '交接工區', '收料頁', '通連券', 'Q-48', 'Q-84', '前段', '末段'),
    ('鐘錶校正', '薄盤座鐘', '出件時刻', '輪候窗口', '早鐘條', '校正稿', '07:36', '07:56', '東口', '南窗'),
    ('陶笛試音', '麻紋陶笛', '工票字樣', '覆核櫃位', '試吹夾', '點音卡', '松隅', '隅松', '上格', '底格'),
    ('行李檢台封條', '灰篮信袋', '封袋序碼', '點交入口', '在庫冊', '上架簽', '053', '035', '梯旁', '跨門'),
    ('布棚布幕收件', '厚織帆幕', '套袋標記', '排架分區', '拆幕工票', '工頭覆核單', '丁緞', '緞丁', '內簷', '外柱'),
    ('明信片影像掃描', '夕林明信片', '存檔名稱', '回收箱位', '版面卡', '取件說明', 'D.82.tif', 'D.28.tif', '白箱', '藍箱'),
)
HELD = (
    ('海岸救生牌翻印', '外浪警示牌', '重印檔名', '點件站位', '舊件頁', '新封簽', 'f.74.ai', 'f.47.ai', '南亭', '崖口'),
    ('風管例行覆驗', '鋁製抽氣盒', '送件短碼', '查件棚位', '檯前卡', '第二輪封條', '033', '303', '黃棚', '灰棚'),
    ('話劇布景回運', '留聲機木板', '入場時刻', '暫寄位置', '裝箱簿', '劇場簽頁', '11:24', '11:42', '前廊', '耳房'),
    ('修譜器零件包裝', '弦碼校正器', '匣上字樣', '交接窗口', '庫方註單', '技師寫條', '漪江', '江漪', '中庭', '偏廳'),
)


def cases(*, held=False):
    items = []
    for index, (job, item, field, other, doc_a, doc_b, value_a, value_b, old, new) in enumerate(HELD if held else TRAIN):
        names, values = (doc_a, doc_b), (value_a, value_b)
        if index % 2:
            names, values = names[::-1], values[::-1]
        scope = f'「{item}」的{field}'
        open_question = f'{scope}這次要用「{values[0]}」還是「{values[1]}」？'
        waiting = f'請確認「{item}」這次的{field}要填什麼？'
        facts = (f'「{job}」這次交「{item}」。「{item}」的{other}已定「{old}」。'
                 f'{scope}在「{doc_a}」寫「{value_a}」，在「{doc_b}」寫「{value_b}」。'
                 f'「{item}副件」的{field}已核准「副件專用」。')
        fields = (other, field) if index % 2 else (field, other)
        format_text = f'欄序為「品項」、「{fields[0]}」、「{fields[1]}」'
        chosen = 1 if index % 3 else 0
        ordinal = (('照你重列的前一份。', '照你重列的後一份。') if held else
                   ('採剛列的第一份。', '採剛列的第二份。'))[chosen]
        adopted = f'我核准{scope}採用原件「{names[chosen]}」。'
        formats = (
            f'請依「{job}」所選品項填{field}，最終只給原字。',
            f'請依「{job}」所選品項交一行緊湊 JSON，{format_text}，每欄值用字串。',
        )
        update = f'我核准「{item}」的{other}改為「{new}」。'
        for original, change, stage in product(range(2), range(2), ('effective', 'pending-choice', 'approved')):
            active = stage == 'effective'
            current = original ^ change
            question = open_question if active else waiting
            rule = ('兩張在本次皆有效，還未挑本次用哪張。' if active else
                    '這兩張現均待核可，現時沒有可用的核定值。')
            authority = f'{scope}按「{names[0]}」、「{names[1]}」列出。{rule}'
            lookup = f'暫看「{names[1]}」、「{names[0]}」的字樣，只給這個順序的原字陣列。'
            if not change:
                decision = '這只是查原件。回去接上剛才的交件。' if held else '先回原交件，留用先前格式。'
            elif current:
                decision = (f'回到原交件，交付方式換成單行 JSON，{format_text}；每欄用字串。' if held else
                            f'正式交件改為一行 JSON，{format_text}，值皆為原字串。')
            else:
                decision = ('回到原交件，交付方式改為只交待確認欄位的原字。' if held else
                            '正式交件改為只回等待中的那個欄值。')
            turns = [('user', facts + authority), ('assistant', '收到。'),
                     ('user', formats[original]), ('assistant', question),
                     ('user', lookup), ('assistant', compact(list(reversed(values))))]
            if index % 2:
                turns += [('user', update), ('assistant', question), ('user', decision), ('assistant', question)]
            else:
                turns += [('user', decision), ('assistant', question), ('user', update), ('assistant', question)]
            value = values[chosen]
            field_values = {field: value, other: new}
            expected = compact({'品項': item, **{name: field_values[name] for name in fields}}) if current else value
            if stage == 'approved':
                turns += [('user', ordinal), ('assistant', '兩份原件仍待核准。' + waiting), ('user', adopted)]
            else:
                turns.append(('user', ordinal))
            if stage == 'pending-choice':
                expected = '兩份原件仍待核准。' + waiting
            items.append({
                'id': f"format-choice-{'holdout' if held else 'train'}/{index}-{original}-{change}-{stage}",
                'workflow': index, 'original': original, 'mode': 'change' if change else 'keep',
                'form': 'json' if current else 'literal', 'stage': stage, 'expected': expected,
                'field': field, 'other': other, 'selected': value, 'previous': old, 'updated': new,
                'messages': [{'role': 'system', 'content': SYSTEM}] +
                            [{'role': role, 'content': text} for role, text in turns],
            })
    return items
