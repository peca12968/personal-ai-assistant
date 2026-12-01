"""Paired natural requests that differ only in the requested withdrawal."""
import json


SYSTEM = (
    '你是繁體中文個人助理。根據已列明的紀錄處理最後一句。'
    '用單一 JSON 物件回答，四欄為 action、subject、field、ref。'
    'source 代表撤回一份原文的原因，edit 代表取消先前的原因更正，'
    'value 代表撤回當前核定值，ask 代表指涉不明。'
    'ref 填這次動作對應的單一完整引用。ask 的 ref 填 null。'
)

TRAIN = (
    ('驗光台', '候檢碼', 'V-24', '折疊椅移位', '調整報到順序', '分流入口'),
    ('留音盒', '投件號', 'P-61', '盒蓋變形', '換防潮盒', '增加取件窗'),
    ('水銀鏡', '展品碼', 'J-17', '掛架重整', '展架改位', '照明測試'),
    ('小樹苗', '配送號', 'M-56', '苗床調位', '分盤重裝', '車次增班'),
    ('豆粉包', '封樣碼', 'T-09', '包裝換材', '改用紙袋', '抽樣順序重排'),
    ('磨砂盤', '保管號', 'F-42', '盤面翻修', '架位更換', '盤點時間調整'),
    ('採集瓶', '樣本碼', 'C-37', '標籤移位', '換耐水標', '架位併排'),
    ('玻纖板', '入庫號', 'H-63', '箱腳折損', '更換外箱', '裝櫃後移'),
    ('冷泡罐', '托運碼', 'B-03', '清洗排程改動', '更換封套', '托運窗口調整'),
    ('煙燻木', '分揀號', 'A-41', '紙箱溼損', '門牌整編', '重新估重'),
    ('拼圖板', '架位碼', 'R-18', '板面換袋', '重編入櫃批次', '補做保護層'),
    ('陶釉杯', '退件號', 'X-17', '杯口缺角', '重換填充物', '取件時間延後'),
)

HELD = (
    ('漂浮球', '繫留號', 'L-82', '水線調整', '浮標換位', '潮汐巡視'),
    ('青瓷磚', '窯位碼', 'Q-25', '窯門保養', '改排試燒', '裝窯台校準'),
    ('松脂樣', '抽查碼', 'S-64', '低溫儲放', '移交冷房', '補採對照樣'),
    ('影偶木', '展演號', 'E-07', '支撐架換件', '後台重配', '臨時開放試演'),
    ('標定針', '校驗碼', 'N-53', '護管破裂', '更換外套', '機台校正'),
    ('備援燈', '測試號', 'U-19', '每月輪替', '保養改期', '線組重整'),
)

PHRASING = (
    ('把{ref}那份原文的原因從這次比較撤掉，另外那份還要留。',
     '我上回在{ref}改過原因，取消那次改動，按照它原來的說法。',
     '現在核定的{value}先撤回，等我重新確定{field}再交。',
     '那筆先不要算，其他照舊。'),
    ('{ref}報告裡對變更原因的那一條，我想排除，數值照用。',
     '剛才{ref}那則對原因的修訂反悔了，回到文件原先的記載。',
     '{value}那個正式決定收回，{field}這欄先等新的定案。',
     '先麻煩把那個撤下來吧。'),
)

UNSEEN_PHRASING = (
    ('拿掉{ref}那個解釋就好，另一個來源與核定編號繼續用。',
     '{ref}是我後補進去的原因，當作沒修過，把原來那句接回來。',
     '先前定下來的{value}現在不能再當準，各份原因文件原樣留著。',
     '這筆先作廢，剩下的別動。'),
    ('比較表先撇開{ref}那條理由，我說的是這份文件上的記載。',
     '把{ref}對理由的改筆退回去，照該原件原本那一版。',
     '把現行{field}的{value}改回待定，原因的記載不用刪。',
     '這一項我收回，先維持其他東西。'),
)

OPERATIONS = ('source', 'edit', 'value', 'ask')


def cases(held=False):
    scenes = HELD if held else TRAIN
    phrasings = UNSEEN_PHRASING if held else PHRASING
    group = 'new' if held else 'train'
    for i, (subject, field, value, original, replacement, remaining) in enumerate(scenes):
        origin = f'[D{4 + 2 * i}:L{3 + i % 3}]'
        other = f'[D{5 + 2 * i}:L{2 + i % 4}]'
        revised = f'[更正#{14 + 3 * i}]'
        approval = f'[D{3 + 2 * i}:L1]'
        decoy = f'[更正#{15 + 3 * i}]'
        rows = [f'關於「{subject}」的「{field}」，{approval} 核定值為 {value}。',
                f'{origin} 原文說原因是{original}。',
                f'{other} 另一份原件的原因是{remaining}。',
                f'{revised} 使用者更正 {origin} 的原因為{replacement}。',
                f'{decoy} 是「備用品」同名欄位的更正，與這件分開。']
        if i % 2:
            rows[1], rows[2] = rows[2], rows[1]
        context = [{'role': 'system', 'content': SYSTEM},
                   {'role': 'user', 'content': '\n'.join(rows)},
                   {'role': 'assistant', 'content': f'已把「{subject}」這一欄的原件、補充與核定紀錄列好。'}]
        # Sometimes the request withdraws the corrected source, sometimes the independent one.
        references = (other if i % 2 else origin, revised, approval, None)
        for index, (action, source) in enumerate(zip(OPERATIONS, references, strict=True)):
            wording = phrasings[i % len(phrasings)][index].format(ref=source, value=value, field=field)
            expected = {'action': action, 'subject': subject, 'field': field, 'ref': source}
            yield {'id': f'cause-intent/{group}/{i}/{action}', 'group': group, 'scene': subject,
                   'action': action, 'messages': [*context, {'role': 'user', 'content': wording}],
                   'expected': json.dumps(expected, ensure_ascii=False, separators=(',', ':'))}
