"""Matched choices and requests to display the options again."""
from itertools import product

from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.record_binding_cases import compact


FRESH = 'format-choice-holdout/ordinal-intent/'
TRAIN = (
    ('茶樣留藏', '青罐茶樣', '標籤號碼', '寄存櫃位', '採樣簽', '裝匣紙', '013', '031', '低櫃', '角櫃'),
    ('劇本版本登錄', '幕間手稿', '入庫檔名', '書架位置', '排戲本', '留存卡', 'R.26.txt', 'R.62.txt', '臨窗', '靠壁'),
    ('顯微鏡載片交接', '橫放載片', '封匣短碼', '查件入口', '起驗頁', '複核紙', 'F-65', 'F-56', '西廊', '北門'),
    ('傘具回庫', '斜紋折傘', '入庫時刻', '懸掛區域', '離場條', '收件簿', '09:24', '09:42', '中列', '末格'),
    ('木刻試印', '小幅山景', '封面原字', '寄樣盒位', '初印記', '落版章', '溪亭', '亭溪', '白盒', '青箱'),
    ('冷藏箱點收', '雙扣短箱', '回條代碼', '裝運月臺', '首檢說明', '新點收帖', '074', '047', '棚前', '橋口'),
    ('樂譜分頁掃錄', '雙聲部譜', '成品檔名', '回架格位', '分頁紙', '歸檔單', 'P.53.png', 'P.35.png', '外排', '上架'),
    ('陶磚抽樣入冊', '褐釉方磚', '驗收短字', '校對臺位', '質檢紙', '樣磚券', '杉岬', '岬杉', '側桌', '後臺'),
)
HELD = (
    ('梯田導覽圖交接', '南坡圖卡', '採用檔名', '交收棚位', '場勘頁', '再版簽', 'm.46.pdf', 'm.64.pdf', '入口', '山廊'),
    ('織帶編樣點交', '細肋灰帶', '材料尾碼', '存樣位置', '送樣條', '驗印冊', '027', '072', '左匣', '右櫃'),
    ('鐘塔維護抄錄', '頂層齒輪', '登錄字樣', '暫收區位', '拆檢頁', '校正卡', '雁丘', '丘雁', '長臺', '後棧'),
    ('紙燈街景測試', '層紋紙燈', '試燈時刻', '待接插座', '備料夾', '點亮單', '16:25', '16:52', '東壁', '內側'),
    ('石橋圖幅歸檔', '側樑描圖', '收存檔名', '調閱盒位', '草圖袋', '館藏票', 'v.51.svg', 'v.15.svg', '灰盒', '紅袋'),
    ('涼棚百葉覆核', '尖角百葉', '送件序碼', '候檢工區', '採料簽', '施工單', 'C-36', 'C-63', '長廊', '木門'),
    ('彩窗樣片對照', '短弧窗片', '辨識短字', '點收簿位', '描色頁', '回查簿', '川墨', '墨川', '圓窗', '方臺'),
    ('繪圖針筆整備', '方頭細筆', '工具號碼', '配發格位', '操作者簽', '清理頁', '066', '606', '底匣', '木架'),
)


def cases(*, held=False):
    rows = []
    for index, (job, item, field, other, first, second, a, b, old, new) in enumerate(HELD if held else TRAIN):
        names, values = ((second, first), (b, a)) if index % 2 else ((first, second), (a, b))
        chosen = (index // 2) % 2
        form = 'json' if index % 2 else 'literal'
        scope = f'「{item}」的{field}'
        question = f'{scope}這次要用「{values[0]}」還是「{values[1]}」？'
        facts = (f'「{job}」這次交「{item}」。「{item}」的{other}原定「{old}」。'
                 f'{scope}「{first}」記「{a}」，「{second}」記「{b}」。'
                 f'本次依「{names[0]}」、「{names[1]}」列出，兩份都有效，尚未選。')
        request = (f'照所選品項交{field}，最後只回原字。' if form == 'literal' else
                   f'照所選品項交單行 JSON，依序給「品項」、「{other}」、「{field}」，值都用字串。')
        expected = (values[chosen] if form == 'literal' else
                    compact({'品項': item, other: new, field: values[chosen]}))
        history = [('user', facts), ('assistant', '收到。'), ('user', request), ('assistant', question),
                   ('user', f'先按「{names[1]}」和「{names[0]}」查原件，只回原值陣列。'),
                   ('assistant', compact(list(reversed(values))))]
        resume = ('user', '查完，接回原交件。'), ('assistant', question)
        edit = ('user', f'我已核准「{item}」的{other}改用「{new}」。'), ('assistant', question)
        history += [*edit, *resume] if index % 2 else [*resume, *edit]
        relative = ('前一份', '後一份')[chosen]
        numeral = ('第一份', '第二份')[chosen]
        prefix = '就照你剛整理列出的' if held else '照剛剛重列的'
        lines = [
            (f"{prefix if lead else ''}{rank}。", 'choose', ('prefixed-' if lead else 'bare-') + shape, expected)
            for lead, (rank, shape) in product((False, True), ((relative, 'relative'), (numeral, 'numeral')))
        ]
        lines += [
            ('請把兩份再列一次，我還在想。' if held else '請把兩份原件選項重列，我還沒選。', 'relist', 'plain-relist', question),
            (f'{prefix}順序再列一次兩份，我想先確認選項。', 'relist', 'prefixed-relist', question),
        ]
        for last, intent, variant, answer in lines:
            rows.append({
                'id': (FRESH if held else 'ordinal-intent-train/') + f'{index}/{variant}',
                'workflow': index, 'intent': intent, 'variant': variant, 'form': form,
                'field': field, 'other': other, 'selected': values[chosen], 'updated': new,
                'expected': answer, 'question': question,
                'messages': [{'role': 'system', 'content': SYSTEM}] +
                            [{'role': role, 'content': text} for role, text in [*history, ('user', last)]],
            })
    return rows
