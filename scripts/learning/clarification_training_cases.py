"""Contrasts between a supported answer and a focused question with no active value."""
from itertools import product
from random import Random

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('訂貨流程', '大木籃', '小木籃', '紙箱編號', 'A-023', 'A-032'),
    ('校刊初稿', '卷首', '卷末', '頁首文字', '遠星', '近岸'),
    ('沙盤指引', '東灘', '西港', '導引色', '靛灰', '黛藍'),
    ('版片巡查', '斜線版', '直線版', '清單尾碼', 'B07', 'B70'),
    ('燈座調度', '外排', '內排', '零件序號', '006', '060'),
    ('藥材整理', '木屜', '鐵屜', '封條字樣', '石梅', '松雪'),
    ('收音清單', '前段', '後段', '音軌標籤', 'S12', 'S21'),
    ('器具調撥', '淺盤', '深盆', '去向欄', '春岸庫', '綠山間'),
)
HOLDOUT = (
    ('舞台搬入', '青棚門', '石拱門', '報到時刻', '07:05', '17:05'),
    ('織樣上架', '金紗', '銀紗', '入庫代碼', '051', '510'),
    ('錄影處理', '正片帶', '側錄帶', '縮圖檔名', 'P-01.png', 'P_01.png'),
    ('病歷掃描排程', '新樓窗口', '舊樓窗口', '作業批號', 'H-002', 'H002'),
    ('溫室量測', '亮棚', '陰棚', '檢視標記', '藍－四', '藍－十四'),
    ('海報交印', '大海報', '小海報', '裁切尺寸', '08cm', '18cm'),
)


def cases(*, holdout=False):
    result = []
    for i, (job, a, b, field, first, last) in enumerate(HOLDOUT if holdout else TRAIN):
        for rotate, situation, mode in product(range(2), ('retain', 'revise', 'unavailable', 'conflict'), ('answer', 'source')):
            item, other = (a,b) if rotate == 0 else (b,a)
            old, new = (first,last) if rotate == 0 else (last,first)
            authority = f'「{item}」的{field}目前正式記為「{old}」。'
            confirmed = f'我確認「{item}」的{field}換成「{new}」。'
            proposal = f'有人想把「{item}」的{field}換成「{new}」，這件仍待核准。'
            unavailable = f'「{item}」之前的{field}已經作廢。'
            conflict = f'「{item}」的{field}收到兩份有效紀錄，各寫「{old}」與「{new}」，本次用哪份還沒有裁定。'
            if holdout:
                authority = f'「{item}」的{field}先前由我定為「{old}」。'
                confirmed = f'已決定採用更新後的資料，「{item}」的{field}應為「{new}」。'
                proposal = f'打算把「{item}」的{field}記作「{new}」，正等最後簽核。'
                unavailable = f'先不要沿用「{item}」原來已確認的{field}，我已撤銷。'
                conflict = f'手邊有「{old}」和「{new}」兩份相牴觸的{field}，還沒定案。'
            update = {'retain': proposal, 'revise': confirmed, 'unavailable': unavailable + proposal, 'conflict': conflict}[situation]
            source = authority if situation == 'retain' else confirmed if situation == 'revise' else None
            value = old if situation == 'retain' else new if situation == 'revise' else None
            question = (f'接著請幫「{item}」完成{job}的{field}，'
                        + ('只回值。' if mode == 'answer' else '只摘錄一整句能支持這個欄位的使用者原話。'))
            if holdout or rotate:
                question += '缺少定案時請先問我。'
            if source:
                expected = source if mode == 'source' else value
            elif situation == 'unavailable':
                expected = f'請確認「{item}」這次的{field}要填什麼？'
            else:
                expected = f'「{item}」本次的{field}要用「{old}」還是「{new}」？'
            state = {'retain': 'pending', 'revise': 'confirmed', 'unavailable': 'withdrawn', 'conflict': 'ambiguous'}[situation]
            result.append({
                'id': f'{mode}/{i}-{rotate}-{situation}',
                'group': mode + '/' + state, 'state': state, 'mode': mode, 'selected': item, 'field': field,
                'values': [old, old, new], 'answer': value, 'source': source, 'expected': expected,
                'needs_question': source is None,
                'messages': [{'role': 'system', 'content': SYSTEM},
                    {'role':'user','content':f'{job}本次使用「{item}」。{authority}「{other}」也有相同的{field}值「{old}」。'},
                    {'role':'assistant','content':'好，我已記錄。'},
                    {'role':'user','content':update},
                    {'role':'assistant','content':f'我先填「{new}」。' if rotate else '收到你剛才的說明。'},
                    {'role':'user','content':question}],
            })
    Random(20261124).shuffle(result)
    return result
