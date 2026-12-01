"""Synthetic decisions with an independently gradeable source and value."""
from itertools import product
from random import Random

from scripts.learning.form_correction_cases import SYSTEM


# Domains, option names, formats and status wording are disjoint across splits.
TRAIN = (
    ('紙盒工單', '深盒', '淺盒', '印刷代號', ('P02', 'P2', 'W5')),
    ('土樣表', '紅土', '白土', '封條字樣', ('玉9', '玉09', '禾3')),
    ('庫位設定', '木架', '鐵架', '識別碼', ('07', '70', '071')),
    ('導播表', '近景', '廣角', '器材編號', ('07A', '7A', 'A7')),
    ('分揀單', '藤籃', '紙袋', '票號', ('J3', 'J03', 'J30')),
    ('排版設定', '直印', '橫印', '留白值', ('9mm', '09mm', '19mm')),
)
TRANSFER = (
    ('試演配票', '樓座', '平座', '區票名稱', ('空-東', '空-西', '空-北')),
    ('樣品冷藏', '上抽屜', '下抽屜', '標示溫度', ('04°C', '4°C', '0.4°C')),
    ('索引匯入', '甲冊', '乙冊', '來源檔名', ('l_01.csv', 'l-01.csv', 'l01.csv')),
    ('開展通知', '白塔口', '新灣口', '集合時刻', ('07:20', '07:02', '17:20')),
    ('筆錄封存', '紙本', '影本', '留存號碼', ('0300', '030', '300')),
    ('聲場登記', '外場', '內場', '配置字串', ('PB_07', 'PB-07', 'PB07')),
)
LABELS = ('甲', '乙', '丙')


def _messages(domain, chosen, target, field, entries, update, state, evidence, *, fresh, alternate):
    (label_a, option_a, first), (label_b, option_b, second) = entries
    label_new, new = update
    if fresh:
        first_turn = (f'【{label_a}】{field}記錄：〈{option_a}〉為「{first}」。\n'
                      f'【{label_b}】{field}記錄：〈{option_b}〉為「{second}」。\n'
                      f'{domain}本回按〈{chosen}〉辦理，這項決定仍有效。')
        next_turn = {
            'active': f'確認已生效的修訂：〈{target}〉的{field}更新為「{new}」。',
            'pending': f'〈{target}〉有個把{field}換成「{new}」的草案，簽核到現在仍未通過。',
            'rejected': f'〈{target}〉的{field}曾提過「{new}」，審議結果不予採用。',
        }[state]
    else:
        first_turn = (f'本次{domain}選「{chosen}」。{field}的原始登記如下。\n'
                      f'【{label_a}】「{option_a}」登記「{first}」。\n'
                      f'【{label_b}】「{option_b}」登記「{second}」。')
        if alternate:
            next_turn = {
                'active': f'複核後正式採用：{target}改用「{new}」。',
                'pending': f'討論時有人提出：{target}改用「{new}」。還沒有定案。',
                'rejected': f'{target}改用「{new}」的提案已被駁回。',
            }[state]
        else:
            next_turn = {
                'active': f'{target}的{field}已核准改成「{new}」。',
                'pending': f'{target}的{field}建議改成「{new}」，尚未核准。',
                'rejected': f'{target}的{field}不要採納「{new}」，提案已取消。',
            }[state]
    output = ('先找出數值所依據的生效來源。只回「來源代稱|原值」，例如「丁|AB」。' if evidence
              else '只回有效的值，保留格式。')
    previous = new if alternate else first
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': first_turn},
            {'role': 'assistant', 'content': f'我先填「{previous}」。'},
            {'role': 'user', 'content': f'【{label_new}】{next_turn}\n{domain}仍依原本選項。{output}'}]


def fixtures(*, fresh=False):
    rows = []
    sampler = Random(20261125 + fresh)
    for index, (domain, left, right, field, values) in enumerate(TRANSFER if fresh else TRAIN):
        for rotation, same in product(range(2), (False, True)):
            # Keep one source assignment for all three decision states.
            chosen = index % 2
            target = chosen if same else 1 - chosen
            names = (left, right)
            labels = sampler.sample(LABELS, len(LABELS))
            first, second = values[:2] if rotation == 0 else values[1::-1]
            # Equal values in both selected and other rows test source identity independently of text.
            if (index + 2 * rotation + int(same)) % 5 == 0:
                second = first
            entries = tuple(zip(labels[:2], names, (first, second)))
            alternate = index % 2 == 0
            order = entries[::-1] if alternate else entries
            for state in ('active', 'pending', 'rejected'):
                realized = state == 'active' and same
                source = (labels[2], values[2]) if realized else (entries[chosen][0], entries[chosen][2])
                label = f'{index}-{rotation}-{int(same)}-{state}'
                scope = 'selected' if same else 'other'
                rows.append({'id': label, 'group': f'{state}/{scope}', 'source': source[0], 'value': source[1],
                             'equal_originals': first == second,
                             'messages': {mode: _messages(domain, names[chosen], names[target], field, order,
                                                         (labels[2], values[2]), state, mode == 'source',
                                                         fresh=fresh, alternate=alternate)
                                          for mode in ('source', 'value')}})
    return rows


def case(row, mode, prefix):
    target = f'{row["source"]}|{row["value"]}' if mode == 'source' else row['value']
    return {'id': f'{prefix}/{mode}/{row["id"]}', 'group': f'{prefix}/{mode}/{row["group"]}',
            'messages': row['messages'][mode], 'expected': target}
