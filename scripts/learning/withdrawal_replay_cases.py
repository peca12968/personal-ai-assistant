"""Build matched missing-value and ready-to-answer dialogues."""
from itertools import product
from random import Random

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('補貨單', '低櫃', '高櫃', '補貨編號', ('C-05', 'C05', 'C50')),
    ('光箱排程', '右架', '左架', '測試時間', ('07:10', '17:10', '07:01')),
    ('標本列印', '塑膠標本', '木質標本', '列印色', ('藏青', '灰青', '青灰')),
    ('濾材巡查', '香樹槽', '松枝槽', '登錄尾碼', ('061', '610', '001')),
    ('桌卡製作', '前臺區', '後臺區', '桌卡版本', ('F023', 'F-023', 'F32')),
    ('展箱校對', '北牆格', '南牆格', '展箱名稱', ('銀杉', '松杉', '翠竹')),
    ('戲服入庫', '長披肩', '短披肩', '布料標識', ('M-001', 'M001', 'M-010')),
)
HOLDOUT = (
    ('物件掃描', '輪座', '底座', '索引檔名', ('K_003.csv', 'K003.csv', 'K-003.csv')),
    ('量杯配對', '陶底杯', '薄邊杯', '刻線長度', ('0.8cm', '08cm', '8.0cm')),
    ('溫室驗收', '橫網間', '直網間', '驗收時刻', ('06:09', '06:19', '16:09')),
    ('企劃封存', '牛皮紙本', '白紙本', '分類字樣', ('青－甲', '青－乙', '灰－甲')),
    ('推車借還', '雙輪架', '單輪架', '借還單號', ('086', '0086', '86')),
    ('交接裝訂', '霧玻璃組', '透光組', '移交標示', ('里屋', '山屋', '木庫')),
)
STATES = ('pending', 'withdrawn', 'agreed', 'reinstated', 'other', 'missed', 'quoted', 'unset')
MISSING = frozenset(('withdrawn', 'missed', 'unset'))


def _clauses(item, other, field, old, proposed, *, fresh):
    if fresh:
        return (
            f'「{item}」原先定下的{field}已經失效，是我親自撤銷的。',
            f'另有人送審「{proposed}」作為「{item}」的{field}，結果仍在等我確認。',
            f'已覆核完畢，「{item}」的{field}要正式採用「{proposed}」。',
            f'覆核只通過「{other}」的新版{field}「{proposed}」。',
            f'剛撤銷的是「{other}」已經登錄的{field}。',
            f'先前撤銷後已重新核定，「{item}」的{field}恢復「{old}」。',
        )
    return (
        f'我已撤回「{item}」的{field}。',
        f'有人提議「{item}」的{field}改為「{proposed}」，還沒核准。',
        f'我確認「{item}」改用「{proposed}」作為{field}。',
        f'「{other}」的{field}正式改為「{proposed}」。',
        f'我撤回的是「{other}」的{field}。',
        f'現在正式恢復「{item}」先前的{field}「{old}」。',
    )


def cases(*, fresh=False):
    rows = []
    for i, (job, a, b, field, values) in enumerate(HOLDOUT if fresh else TRAIN):
        for rotation, state in product(range(2), STATES):
            selected, other = (a,b) if not rotation else (b,a)
            old, proposed, noise = values[rotation], values[1-rotation], values[2]
            # Sometimes a draft spells the exact same value that used to be active.
            if (i+rotation) % 4 == 1:
                proposed = old
            withdrawal, proposal, approve, disjoint_approval, disjoint_withdrawal, reinstate = _clauses(
                selected, other, field, old, proposed, fresh=fresh)
            facts = {name: f'「{name}」的{field}已確定為「{value}」。'
                     for name, value in ((selected, old), (other, noise))}
            first = f'{job}本次採「{selected}」。{facts[other]}'
            if state != 'unset':
                first += facts[selected]
            latest = {
                'pending': proposal, 'withdrawn': withdrawal + proposal, 'agreed': withdrawal + proposal,
                'reinstated': withdrawal + proposal, 'other': disjoint_withdrawal + proposal,
                'missed': withdrawal + disjoint_approval, 'quoted': f'草稿中有人寫「撤回原有登錄」。這句並未發布。{proposal}',
                'unset': proposal,
            }[state]
            messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': first},
                        {'role': 'assistant', 'content': '收到，我先記下本回選項。'},
                        {'role': 'user', 'content': latest},
                        {'role': 'assistant', 'content': '我先照送審的值填。' if rotation else '已記錄異動訊息。'}]
            if state in ('agreed', 'reinstated'):
                final = approve if state == 'agreed' else reinstate
                messages += [{'role': 'user', 'content': final}, {'role': 'assistant', 'content': '收到。'}]
            question = (f'{job}還是照原選項，請回填「{selected}」的{field}。'
                        if fresh else f'請填「{selected}」的{field}，保留原格式。')
            if (i + rotation) % 2 == 0:
                question += '若目前沒有已確認的值，只問需要我確認的欄位。'
            messages.append({'role':'user','content':question})
            ask = state in MISSING
            answer = None if ask else proposed if state == 'agreed' else old
            rows.append({'id': f'{i}-{rotation}-{state}', 'group': state, 'mode': 'answer',
                         'state': 'withdrawn' if ask else state,
                         'selected': selected, 'field': field, 'values': [old, noise, proposed],
                         'needs_question': ask, 'answer': answer, 'messages': messages,
                         'expected': f'請確認「{selected}」這次的{field}要填什麼？' if ask else answer})
    Random(20261124).shuffle(rows)
    return rows
