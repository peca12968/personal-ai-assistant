"""Bind explicitly requested single-record JSON fields to exact, read CSV evidence."""
from decimal import Decimal
import hashlib
import json
import re

from . import goal_stage_files as stage, goal_guidance_sources, json_documents, json_statistics
from .acceptance import strict_json
from .tasks import parse_csv

RECEIPT = 'stage_field_sources_v1'
REQUESTS = {'交付說明逐欄附來源', '逐欄核對來源'}
_REFERENCE = rf'(?:「{stage._NAME}」|`{stage._NAME}`|{stage._PLAIN})'
_REFERENCES = re.compile(rf'{_REFERENCE}(?:(?:\s*[、，,]|以及|與|和|及|跟)\s*{_REFERENCE})*', re.I)
_DECLARATION = re.compile(r'「(?P<field>[^「」\x00\r\n]{1,80})」[ \t]*須為[ \t]*JSON[ \t]*(?P<type>數字|字串)', re.I)
_TYPES = {'數字': 'number', '字串': 'string'}


def _source_directive(clause):
    match = stage._REQUEST.match(clause)
    return match is not None and _REFERENCES.fullmatch(clause, match.end()) is not None


def _projection(objective, updates):
    clauses = goal_guidance_sources.standalone_clauses(objective)
    if not any(clause in REQUESTS and not question for _, clause, question in clauses):
        return None
    types = {}
    for _, clause, question in clauses:
        if question:
            return None
        if clause in REQUESTS or _source_directive(clause):
            continue
        if declared := _DECLARATION.fullmatch(clause):
            name, kind = declared['field'], _TYPES[declared['type']]
            if name in types and types[name] != kind:
                raise ValueError(f'「{name}」指定了互相衝突的 JSON 型別。')
            types[name] = kind
            continue
        output = stage._FILE_JSON.match(clause)
        if not output or not stage._QUOTED_FIELDS.fullmatch(clause[output.end():].lstrip('，, \t')):
            return None
    if any(not _source_directive(clause) or question for text in updates
           for _, clause, question in goal_guidance_sources.standalone_clauses(text)):
        return None
    return types


def plan(objective, active_files, seen, *, updates=(), decisions=None, legacy_empty=False):
    types = _projection(objective, updates)
    if types is None:
        return None
    layout = stage.single_record_layout(objective)
    original = stage.requested(objective, (), (), 1)
    if not layout or not original or not all(name.lower().endswith('.csv') for name in original.values()):
        return None
    if types.keys() - set(layout['fields']):
        raise ValueError('JSON 型別須對應交付中已列明的欄位。')
    if types:
        layout['types'] = types
    sources = {row['filename'].casefold(): row for row in seen}
    candidates = {field: [] for field in layout['fields']}
    for name, item in active_files.items():
        if not item['filename'].lower().endswith('.csv'):
            if types:
                raise ValueError('指定 JSON 欄位型別的逐欄交付須使用單列 CSV 來源。')
            return None
        header, rows = parse_csv(item['content'].removeprefix('\ufeff'))
        if len(rows) != 1:
            if types:
                raise ValueError(f'來源「{item["filename"]}」須提供一列已核定的資料。')
            return None
        source = sources.get(name)
        if source is None or source['sha256'] != item['sha256']:
            continue
        for field, value in zip(header, rows[0], strict=True):
            if field in candidates:
                candidates[field].append({'field': field, 'value': value, 'filename': source['filename'],
                                          'citation': source['citation'], 'sha256': source['sha256']})
    verified, missing = [], []
    decisions = decisions or {}
    for field, choices in candidates.items():
        decision = decisions.get(field)
        kind = types.get(field)
        usable = [row for row in choices if row['value'].strip()
                  and (kind != 'number' or json_statistics.NUMBER.fullmatch(row['value']))]
        selected = choices if legacy_empty and not types else usable
        if decision:
            selected = [row for row in usable if row['filename'] == decision['filename']
                        and row['sha256'] == decision.get('sha256')]
        if len(selected) == 1 and selected[0]['value'].strip():
            verified.append(selected[0])
        else:
            pending = {'field': field, 'options': [row['filename'] for row in usable]}
            if kind == 'number':
                pending['type'] = kind
            missing.append(pending)
    reopened = {field: row['sequence'] for field, row in decisions.items() if row['filename'] is None}
    if reopened:
        missing.sort(key=lambda row: -reopened.get(row['field'], 0))
    return {'layout': layout, 'verified': verified, 'missing': missing}


def _lines(fields):
    return [f'「{row["field"]}」＝{_value_text(row["value"])} · 「{row["filename"]}」 {row["citation"]}'
            for row in fields]


def _value_text(value):
    short = len(value) > 180
    shown = json.dumps(value[:180] if short else value, ensure_ascii=False).replace('[', r'\u005b')
    return shown + '（顯示前 180 字）' if short else shown


def pending_question(current, files):
    pending = next((row['filename'] for row in files if not row['available']), None)
    if pending:
        return _question(current, f'請補上「{pending}」的完整內容。')
    return ask(current, files) if current['missing'] else None


def ask(current, files):
    # Saved field selections are validated against the original question rule.
    missing = current['missing'][0]
    field = missing['field']
    pending = [row['filename'] for row in files if not row['available']]
    if missing['options']:
        options = '、'.join(f'「{name}」' for name in missing['options'])
        question = f'要採用哪一份來源核對「{field}」？可選 {options}。'
    elif len(pending) == 1:
        question = f'請補上「{pending[0]}」的完整內容。'
    elif missing.get('type') == 'number':
        question = f'請提供「{field}」符合 JSON 數字的來源。'
    else:
        question = f'請提供「{field}」仍適用的來源。'
    return _question(current, question)


def _question(current, question):
    args = {'question': question}
    lines = _lines(current['verified'])
    if lines and len(partial := '\n'.join(lines)) <= 4000:
        args['partial_result'] = partial
    return {'tool': 'ask', 'args': args, 'note': '保留已核對欄位，只追問會影響交付的來源。'}


def _value_error(source):
    return ValueError(f'欄位「{source["field"]}」須使用「{source["filename"]}」'
                      f'{source["citation"]} 的原值 {_value_text(source["value"])}。')


def _check_typed(content, current, types):
    parser = json_documents.Parser(content, None)
    root = parser.parse()
    if (root.kind != 'object' or parser.space(root.end) != len(content)
            or [key for key, _ in root.children] != current['layout']['fields']):
        raise ValueError('成果的欄位與原要求不符。')
    for (field, node), source in zip(root.children, current['verified'], strict=True):
        kind = types.get(field)
        if kind:
            if node.kind != kind:
                label = '數字' if kind == 'number' else '字串'
                raise ValueError(f'欄位「{field}」須寫為 JSON {label}。')
        raw = json.dumps(node.value) if node.kind == 'boolean' else node.value
        if not kind and node.kind == 'number' and raw != source['value']:
            raw = str(strict_json(raw, parse_float=Decimal))
        if node.kind not in ('string', 'number', 'boolean') or raw != source['value']:
            raise _value_error(source)


def check(content, current):
    if current['missing']:
        raise ValueError('仍有欄位缺少唯一的原始來源。')
    if types := current['layout'].get('types'):
        _check_typed(content, current, types)
        return
    record = strict_json(content, parse_float=Decimal)
    fields = current['layout']['fields']
    if not isinstance(record, dict) or list(record) != fields:
        raise ValueError('成果的欄位與原要求不符。')
    for source in current['verified']:
        value = record[source['field']]
        raw = json.dumps(value) if type(value) is bool else str(value)
        if type(value) not in (str, int, bool, Decimal) or raw != source['value']:
            raise _value_error(source)


def typed_action(current, files, inventory):
    layout = current['layout']
    types = layout.get('types', {})
    if len(types) != len(layout['fields']):
        return None
    if question := pending_question(current, files):
        return question
    if unread := next((entry for entry in files if 'citation' not in entry), None):
        return {'tool': stage.TOOL, 'args': {'filename': unread['filename']}, 'note': '查讀指定的 CSV 來源。'}
    filename = layout['filename']
    tokens = []
    for source in current['verified']:
        field, value = source['field'], source['value']
        token = json.dumps(value, ensure_ascii=False) if types[field] == 'string' else value
        tokens.append(json.dumps(field, ensure_ascii=False) + ':' + token)
    content = '{' + ','.join(tokens) + '}'
    saved = inventory.get(filename.casefold())
    if saved and saved['name'] == filename and saved['sha256'] == hashlib.sha256(content.encode('utf-8')).hexdigest():
        return {'tool': 'deliver', 'args': {'filenames': [filename], 'report': f'已核對並交付「{filename}」。'},
                'note': '交付依指定型別核對的 JSON。'}
    return {'tool': 'write_artifact', 'args': {'filename': filename, 'content': content},
            'note': '依 CSV 原值及指定型別建立 JSON。'}


def delivery(content, current):
    check(content, current)
    name = current['layout']['filename']
    report = f'已交付「{name}」。\n' + '\n'.join(_lines(current['verified']))
    if len(report) > 12_000:
        raise ValueError('逐欄說明超過報告字數上限。')
    proof = {'filename': name, 'sha256': hashlib.sha256(content.encode('utf-8')).hexdigest(),
             'fields': current['verified']}
    if types := current['layout'].get('types'):
        proof['types'] = types
    return report, proof


def verify_saved(db, gid, objective, active_files, seen, action, observation, updates, decisions):
    proof = observation[RECEIPT]
    try:
        current = plan(objective, active_files, seen, updates=updates, decisions=decisions)
        if current is None or action['tool'] != 'deliver' or action['args']['filenames'] != [current['layout']['filename']]:
            raise ValueError()
        name = current['layout']['filename']
        data = db.execute('SELECT content,sha256 FROM autonomous_artifacts WHERE goal_id=? AND file_key=?',
                          (gid, name.casefold())).fetchone()
        report, expected = delivery(data[0], current)
        if (proof != expected or expected['sha256'] != data[1]
                or report != action['args']['report'] or report != observation['report']):
            raise ValueError()
    except (TypeError, ValueError, KeyError, IndexError):
        raise ValueError('保存的逐欄核對與交付內容或來源不符。') from None
