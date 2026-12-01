"""Synthetic same-conversation contrasts for scoped updates and approval status."""
from itertools import product
from random import Random

from scripts.learning.form_correction_cases import SYSTEM


TRAIN = (
    ('鋪設單', '直排', '交錯', '樣式編號', ('S6', 'S8', 'S9')),
    ('園藝表', '梯田', '坡地', '栽植代碼', ('J4', 'J5', 'J6')),
    ('導覽冊', '晨間', '傍晚', '路線編號', ('C3', 'C4', 'C8')),
    ('架設單', '壁架', '落地架', '零件代號', ('T8', 'T9', 'T5')),
    ('拋光單', '細磨', '軟拋', '工序代碼', ('L1', 'L2', 'L3')),
    ('停車登記', '露天', '室內', '票種代碼', ('K9', 'K8', 'K2')),
    ('包裝設定', '直立', '平放', '打包代碼', ('B4', 'B5', 'B1')),
    ('苗圃紀錄', '河岸', '林地', '分區代碼', ('W5', 'W4', 'W2')),
)
HOLDOUT = (
    ('渡口派遣', '淺灘口', '深水口', '出發時間', ('07:10', '17:01', '17:10')),
    ('晶片取樣', '背面孔', '正面孔', '擷取序號', ('020', '02', '0020')),
    ('冷藏記錄', '夾層', '底層', '溫度', ('4.5°C', '5.4°C', '4°C')),
    ('攝影標記', '近焦', '中焦', '檔名', ('p_01.wav', 'p-01.wav', 'p01.wav')),
    ('複檢簿', '短線', '長線', '保留標記', ('紅－甲', '紅－乙', '灰－甲')),
    ('補件清單', '海棠站', '青楓站', '收件識別號', ('R-010', 'R-01', 'R010')),
)


def _phrasing(domain, chosen, changed, field, entries, new, status, *, withheld, index):
    (left, first), (right, second) = entries
    if withheld:
        if index % 2:
            question = f'{domain}已定用「{chosen}」。記錄裡的{field}是〈{left}〉{first}、〈{right}〉{second}。'
            statement = {
                'confirmed': f'已經核可，請將〈{changed}〉的{field}正式更新成 {new}。',
                'pending': f'「把〈{changed}〉的{field}換成 {new}」是草案，目前仍等簽核。',
                'refused': f'剛審完「把〈{changed}〉的{field}換成 {new}」這一案，決議維持舊值。',
            }[status]
        else:
            question = (f'{domain}的{field}登錄為{left}「{first}」、{right}「{second}」。'
                        f'這件採用的是{chosen}。')
            statement = {
                'confirmed': f'經複查，{new} 才是{changed}正式採用的{field}，回填時用修正後的資料。',
                'pending': f'{new} 目前只是建議給{changed}的{field}，核定結果還沒下來。',
                'refused': f'{new} 原先提議填成{changed}的{field}，這次複查已否決。',
            }[status]
        return question, f'{statement} {domain}仍照已選項目辦理。只交付有效的{field}，逐字保留。'
    if index % 2:
        question = f'我已選{chosen}，請看{domain}的{field}。{left}是 {first}，{right}是 {second}。'
        statement = {
            'confirmed': f'{changed}的{field}已確認改為 {new}。',
            'pending': f'有人建議{changed}的{field}改為 {new}，但正等主管核准。',
            'refused': f'不要將{changed}的{field}改為 {new}，該提案已撤回。',
        }[status]
    else:
        question = f'{domain}目前按{chosen}辦。現有{field}對照為{left}={first}、{right}={second}。'
        statement = {
            'confirmed': f'更正生效：{changed}那列應寫 {new}。',
            'pending': f'先記一個未定方案：{changed}那列可以寫 {new}，尚未採用。',
            'refused': f'會議上提到{changed}那列可寫 {new}，已決定不採用該方案。',
        }[status]
    return question, f'{statement} 選項仍照原本決定。只回{domain}這次適用的{field}。'


def cases(*, withheld=False):
    rows = []
    for index, (domain, left, right, field, values) in enumerate(HOLDOUT if withheld else TRAIN):
        for contrast, target, right_prior in product(range(2), range(2), (False, True)):
            selected = index % 2
            names = (left, right)
            current = values[:2] if contrast == 0 else values[1::-1]
            entries = tuple(zip(names, current))
            if (contrast + index) % 2:
                entries = entries[::-1]
            chosen, changed = names[selected], names[target]
            for status in ('confirmed', 'pending', 'refused'):
                first, last = _phrasing(domain, chosen, changed, field, entries, values[2], status,
                                        withheld=withheld, index=index)
                messages = [{'role': 'system', 'content': SYSTEM},
                            {'role': 'user', 'content': first},
                            {'role': 'assistant', 'content': current[selected if right_prior else 1-selected]},
                            {'role': 'user', 'content': last}]
                affected = 'selected' if selected == target else 'other'
                group = status + '/' + affected
                rows.append({'id': f'{index}-{contrast}-{selected}-{target}-{int(right_prior)}-{status}',
                             'group': group, 'messages': messages,
                             'expected': values[2] if status == 'confirmed' and selected == target else current[selected]})
    Random(20261124).shuffle(rows)
    return rows
