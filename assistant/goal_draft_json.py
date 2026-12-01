"""Verify explicitly requested JSON rows against the current confirmations."""
from collections import defaultdict
import math
import re

from . import goal_chat_fields, goal_draft_gates, goal_draft_rows, goal_guidance_sources, goal_sources
from .acceptance import strict_json


MARK = 'source_draft_json_rows_v1'
_KEYS = (('對象', '欄位', '值', '來源'), ('subject', 'field', 'value', 'source'))
_ARRAY = re.compile(r'JSON\s*(?:陣列|array\b)', re.I)
_ITEM = r'每(?:一)?筆(?:資料)?(?:都|皆|須|必須)?(?:包含|包括|填寫|含|有|使用|列出|的鍵名為|鍵名為|鍵為)\s*[：:]?\s*'
_SEPARATOR = r'\s*(?:[、，,]|與|及|和)\s*'
_TOKEN = re.compile(r'\[(?:D\d+:L\d+(?:(?:-L?\d+)|(?::C\d+-C\d+))?|(?:補充|更正)#\d+)\]')
_FENCE = re.compile(r'\s*```(?:json)?[ \t]*\r?\n(?P<body>.*?)\r?\n```\s*', re.S | re.I)
_NO_ARRAY = re.compile(r'(?:不要|不用|不必|無須|無需)(?:再)?(?:用|採用|輸出|交付)?\s*JSON\s*(?:陣列|array\b)', re.I)
_ARRAY_MODE = re.compile(r'(?:請)?(?:改用|使用|用|輸出|交付|採用)\s*JSON\s*(?:陣列|array)', re.I)
_READ = re.compile(r'(?:請)?(?:先)?完整查讀\s*\[D\d+:L\d+(?:-L\d+)?\]')
_FILE = re.compile(r'定稿檔名為「[^「」]+」')
_LIST = re.compile(r'(?:(?:整理|彙整)(?P<topic>[^，,：:]+)[，,]\s*)?'
                   r'(?:請)?(?:依序)?(?:逐(?:行|列))?列(?:出)?(?P<fields>.+)')
_ADDITIONAL_WORK = re.compile(r'並|同時|另外|摘要|比較|對照|計算|換算|翻譯|分類')
_JOIN = re.compile(r'\s*(?:[、，,]\s*(?:以及|及|和|與)?|以及|及|和|與)\s*')
_LAYOUT_SOURCE = re.compile(r'(?:每(?:一)?|各)(?:行|列)(?:都|皆)?附來源')
_SHARED = re.compile(r'^(?:(?:各班|兩輪|各輪)?(?:共同有效的|共同的)|共用的)(?=\S)')
_PAIR = re.compile(r'(?P<name>[A-Za-z0-9\u3400-\u9fff _-]{1,40})[：:]\s*(?P<value>.+)')


def _item_pattern(keys):
    return re.compile(_ITEM + _SEPARATOR.join(rf'(?:「{key}」|"{key}"|{key})' for key in keys))


def requested(goal, filename):
    if not filename.casefold().endswith('.json'):
        return None
    texts = [goal['objective'], *(row['content'] for row in goal.get('guidance_sources', ()))]
    clauses = [clause for text in texts for _, clause, inquiry in goal_guidance_sources.standalone_clauses(text)
               if not inquiry]
    if not any(_ARRAY.search(clause) for clause in clauses) or any(_NO_ARRAY.search(clause) for clause in clauses):
        return None
    choices = []
    for keys in _KEYS:
        pattern = _item_pattern(keys)
        if any(pattern.fullmatch(clause) for clause in clauses):
            choices.append(keys)
    return choices[0] if len(choices) == 1 else None


def body(raw):
    match = _FENCE.fullmatch(raw)
    return match['body'] if match else raw.strip()


def _record(identity, value, citation, keys):
    return dict(zip(keys, (*identity, value, citation), strict=True))


def current_items(records, keys):
    return [_record((row.get('對象', ''), row['欄位']), row['值'], row['來源'], keys) for row in records]


def _requested_fields(goal, keys, confirmed):
    item_pattern = _item_pattern(keys)
    needed = []
    targets = [goal_draft_gates.Field(row['欄位'], row.get('對象', '')) for row in confirmed]
    notes = [row['content'] for row in goal.get('guidance_sources', ()) if not goal_sources.is_plan_mapping(row['content'])]
    replies = [row['answer'] for row in goal.get('reply_sources', ())]
    for text in (goal['objective'], *notes, *replies):
        clauses = goal_guidance_sources.standalone_clauses(text)
        if not clauses:
            return None
        for _, clause, inquiry in clauses:
            if inquiry:
                return None
            if match := _LIST.fullmatch(clause):
                if _ADDITIONAL_WORK.search(match['topic'] or ''):
                    return None
                needed.append(match['fields'].strip())
            elif (any(pattern.fullmatch(clause) for pattern in (_READ, _FILE, _ARRAY_MODE, item_pattern, _LAYOUT_SOURCE))
                  or tuple(goal_draft_gates._fields([clause]))
                  or any(tuple(field.records(clause, user=True)) for field in targets)):
                continue
            else:
                return None
    return needed[0] if len(needed) == 1 else None


def _selections(text, identities):
    aliases = defaultdict(set)
    groups = defaultdict(set)
    for owner, field in identities:
        for alias in goal_draft_rows._aliases(goal_draft_gates.Field(field, owner)):
            aliases[alias].add(((owner, field),))
        if owner:
            groups[field].add(owner)
    # A directive can name two owners together before the same field.
    for field, owners in groups.items():
        if len(owners) == 2:
            first, second = sorted(owners)
            for left, right in ((first, second), (second, first)):
                for join in ('與', '及', '和', '、'):
                    aliases[f'{left}{join}{right}各自的{field}'].add(((left, field), (right, field)))
    ordered = sorted(aliases, key=lambda name: (-len(name), name))
    chosen = []
    while text:
        text = _SHARED.sub('', text, count=1)
        for alias in ordered:
            if not text.startswith(alias):
                continue
            rest = text[len(alias):]
            separator = _JOIN.match(rest)
            if rest and (not separator or separator.end() == len(rest)):
                continue
            targets = aliases[alias]
            if len(targets) != 1:
                return []
            chosen.extend(next(iter(targets)))
            text = rest[separator.end():] if separator else ''
            break
        else:
            return []
    return chosen if len(set(chosen)) == len(chosen) else []


def literal_report(goal, keys, confirmed, independent):
    fields = _requested_fields(goal, keys, confirmed)
    if not fields:
        return None
    values = defaultdict(set)
    for text, citation, complete in independent:
        match = _PAIR.fullmatch(_SHARED.sub('', text, count=1)) if complete else None
        if match and (value := goal_chat_fields._literal(match['value'].removesuffix('。').strip())) is not None:
            values['', match['name']].add((value, citation))
    for record in confirmed:
        identity = record.get('對象', ''), record['欄位']
        values[identity] = {(record['值'], record['來源'])}
    chosen = _selections(fields, values)
    required = {(row.get('對象', ''), row['欄位']) for row in confirmed}
    if not chosen or not required.issubset(chosen) or any(len(values[identity]) != 1 for identity in chosen):
        return None
    return [_record(identity, *next(iter(values[identity])), keys) for identity in chosen]


def validate(content, records, keys):
    items = strict_json(content)
    label = '、'.join(keys)
    if not isinstance(items, list) or not items:
        raise ValueError(f'請輸出 JSON 陣列，每筆包含 {label}。')
    expected = {(row.get('對象', ''), row['欄位']): row for row in records}
    confirmed_fields = {field for _, field in expected}
    seen = set()
    for item in items:
        if not isinstance(item, dict) or item.keys() != set(keys):
            raise ValueError(f'JSON 每筆的鍵名應為 {label}。')
        subject, field, value, source = (item[key] for key in keys)
        valid_value = (isinstance(value, str) and bool(value.strip()) or type(value) in (bool, int)
                       or isinstance(value, float) and math.isfinite(value))
        if (not isinstance(subject, str) or subject != subject.strip() or not isinstance(field, str)
                or not field.strip() or field != field.strip() or not valid_value
                or not isinstance(source, str) or not _TOKEN.fullmatch(source)):
            raise ValueError('JSON 每筆需有清楚的欄名、原值及單一行號或補答引用。共用欄位的對象用空字串。')
        identity = subject, field
        if identity in seen:
            raise ValueError(f'JSON 重複列出同一對象的欄位「{field}」。')
        seen.add(identity)
        if (record := expected.get(identity)) is not None:
            if value != record['值'] or source != record['來源']:
                raise ValueError(f'請核對 JSON 現行值及來源：{goal_draft_gates.display(record)}')
        elif field in confirmed_fields:
            raise ValueError(f'JSON 欄位「{field}」的對象不符，請用已核定的完整對象。')
    for identity, record in expected.items():
        if identity not in seen:
            raise ValueError(f'JSON 缺少現行欄位：{goal_draft_gates.display(record)}')
    return items
