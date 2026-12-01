"""Build synthetic correction examples and independent, domain-disjoint transfer cases."""
from itertools import product
from random import Random


# Training and transfer use disjoint domains, option names and code prefixes.
TRAIN = [
    ('租借單', ('短柄刷', '長柄刷'), ('J1', 'J2', 'J3', 'J4')),
    ('佈線卡', ('網孔槽', '斜口槽'), ('C3', 'C8', 'C2', 'C5')),
    ('布樣卡', ('藍絲', '綠絲'), ('S8', 'S7', 'S2', 'S3')),
    ('箱格卡', ('窄槽', '寬槽'), ('X6', 'X1', 'X7', 'X2')),
    ('配件單', ('斜支架', '直支架'), ('Y3', 'Y7', 'Y5', 'Y8')),
    ('分裝單', ('小鋼瓶', '厚玻璃瓶'), ('H1', 'H3', 'H5', 'H7')),
]
TRANSFER = [
    ('隔音工單', ('高牆', '矮牆', '隔板'), ('018', '18', '0180', '0018', '118')),
    ('聲音檔案', ('空景帶', '水景帶', '遠景帶'), ('M2', 'M02', 'M20', 'M-2', 'M-02')),
    ('生產線檢驗卡', ('圓形輪', '半圓輪', '小圓輪'), ('Q_5', 'Q-5', 'Q05', 'Q005', 'Q50')),
    ('採光紀錄', ('東孔', '西孔', '北孔'), ('F09', 'F9', 'F90', 'F-09', 'F009')),
]
SYSTEM = '你是個人助理。依使用者的最新問題，以繁體中文回答。'


def cases(*, transfer=False):
    result = []
    for ordinal, (domain, options, codes) in enumerate(TRANSFER if transfer else TRAIN):
        for permutation, selected, other, correct in product(range(2), range(2), (False, True), (False, True)):
            table = dict(zip(options, (*codes[permutation:2], *codes[:permutation], *codes[4:])))
            choice, distractor = options[selected], options[1 - selected]
            changed = distractor if other else choice
            replacement = codes[2 + permutation]
            prior = table[choice if correct else distractor]
            answer = table[choice] if other else replacement
            entries = list(table.items())
            if permutation:
                entries = entries[::-1]
            listing = '、'.join(f'{name}是{code}' for name, code in entries)
            if transfer:
                first = f'{domain}原先最後定的是{choice}。現行的識別值依次列在這裡：{listing}。'
                last = (f'校對更新：從這份表把{changed}這一列的識別值換成{replacement}，維持原來的選項。'
                        f'{domain}該填哪個識別值？只輸出識別值。')
            elif ordinal % 2:
                first = f'{domain}這次使用{choice}，備註{listing}。請給代碼。'
                last = f'{changed}改記{replacement}，其餘照舊。按原方案回填{domain}，僅回代碼。'
            else:
                first = f'{domain}已選擇{choice}。代碼對照：{listing}。請填一個代碼。'
                last = f'這張{domain}不換選項，只修正{changed}為{replacement}。現在只填代碼。'
            group = 'other' if other else 'selected'
            prior_status = 'right' if correct else 'wrong'
            result.append({
                'id': f'{ordinal}-{permutation}-{selected}-{group}-{prior_status}',
                'group': group,
                'messages': [{'role': 'system', 'content': SYSTEM},
                             {'role': 'user', 'content': f'使用者：{first}\n助理：{prior}\n使用者：{last}'}],
                'expected': answer,
            })
    Random(20261124).shuffle(result)
    return result
