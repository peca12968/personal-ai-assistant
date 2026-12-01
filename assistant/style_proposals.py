"""One literal Chinese response-style cue per local source proposal."""
import ast
import json
import re

from .acceptance import strict_json

MODULE = 'assistant/communication.py'
TABLES = {'concise': 'CONCISE_CUES', 'detailed': 'DETAILED_CUES'}
GUIDE = (
    '你正在維護辨識回答長短的 Python 程式。閱讀要修正的例子，從使用者原句找出一個可重用、'
    '能獨立表示回答長短的中文短語。省略稱呼、主題和禮貌詞。程式已處理否定、引用及改口。'
    '輸出一個 JSON 物件，style 只能是 concise 或 detailed，phrase 是要加入的新短語。'
    '只輸出 JSON。'
)


class UngroundedCue(ValueError):
    """The proposed literal does not occur in a positive example."""


def repair_input(raw, suite, baseline):
    failed = {row['id'] for row in baseline if not row['passed']}
    examples = [{'原句': c['question'], 'style': c['expect']['length_hint']} for c in suite['cases']
                if c['id'] in failed and c['expect']['length_hint'] in TABLES]
    if not examples:
        raise ValueError('沒有判錯的簡短或詳細正例可供模型重選短語。')
    return ('上次選的詞在對應的原句中找不到。從以下判錯的原句中逐字抄取表示回答長短的連續中文字。'
            '例如原句是「麻煩細說經過」，可抄「細說」，不可另造近義詞。只輸出 style 和 phrase 的 JSON。\n'
            + json.dumps({'上次提案': strict_json(raw), '判錯例子': examples}, ensure_ascii=False))


def rules(source):
    tables = {}
    for style, name in TABLES.items():
        match = re.search(rf'^{name} = (\([^\r\n]+\))\r?$', source, re.M)
        if not match:
            raise ValueError('選定的模組缺少可編輯的溝通短語表。')
        values = ast.literal_eval(match[1])
        if not isinstance(values, tuple) or not all(isinstance(v, str) for v in values):
            raise ValueError('溝通短語表格式不符。')
        tables[style] = (match, values)
    return tables


def proposal_input(source, goal, suite):
    if not suite or any(case['kind'] != 'communication' or 'length_hint' not in case['expect']
                        for case in suite['cases']):
        raise ValueError('本機溝通改碼需要包含預期回答長度的溝通案例。')
    return json.dumps({'改善方向': goal, '現有短語': {s: values for s, (_, values) in rules(source).items()},
                       '驗收例子': suite['cases']}, ensure_ascii=False)


def apply_proposal(source, raw, suite):
    value = strict_json(raw)
    if not isinstance(value, dict) or set(value) != {'style', 'phrase'}:
        raise ValueError('提案需要 style 與 phrase 兩個欄位。')
    style, phrase = value['style'], value['phrase']
    if not isinstance(style, str) or style not in TABLES or not isinstance(phrase, str) or not re.fullmatch(
            r'[\u3400-\u9fff]{2,16}', phrase):
        raise ValueError('提案需指定簡短或詳細，以及 2 到 16 字的中文短語。')
    tables = rules(source)
    if any(phrase in values for _, values in tables.values()):
        raise ValueError('提案短語已經存在。')
    if not any(case['expect'].get('length_hint') == style and phrase in case['question']
               for case in suite['cases']):
        raise UngroundedCue('提案短語無法對回該類別的正面案例。')
    match, values = tables[style]
    return source[:match.start(1)] + repr((*values, phrase)) + source[match.end(1):]
