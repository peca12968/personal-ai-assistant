"""Compare the requested record in two named final delivery files."""
import json
import re

from . import artifacts
from .tasks import parse_csv


_FIELD = r'「[^「」\r\n]{1,80}」'
_START = r'(?:比較|比對|對照)\s*「(?P<work>[^「」\r\n]{2,80})」'
_DELIVERY = r'\s*(?:最後|最終|實際)?交付的?\s*'
_AND = r'\s*(?:和|與|跟|、)\s*'
_TAIL = (
    r'[，,：: \t]*(?:「(?P<row>[^「」\r\n]{1,120})」(?:那|這)?(?:一)?列的?)?'
    rf'(?P<fields>{_FIELD}(?:\s*(?:和|與|跟|、)\s*{_FIELD}){{0,5}})?'
    r'(?:有哪些(?:欄位)?(?:變動|差異|不同)|哪些欄位(?:改了|變了|不同)|有什麼(?:變動|差異|不同))'
    r'[？?。]?(?:\s*請(?:也)?核對(?:兩(?:個|份))?(?:目前的?)?磁碟副本[。！!]?)?')
_QUERY = re.compile(_START + _DELIVERY + r'「(?P<first>[^「」\r\n]{1,64})」' + _AND
                    + r'「(?P<second>[^「」\r\n]{1,64})」' + _TAIL)
_ACROSS_WORKS = re.compile(_START + '(?:' + _AND + r'「(?P<shared>[^「」\r\n]{2,80})」\s*(?:各自|分別)'
                           + '|' + _DELIVERY + r'「(?P<first>[^「」\r\n]{1,64})」' + _AND
                           + r'「(?P<other>[^「」\r\n]{2,80})」)' + _DELIVERY
                           + r'「(?P<last>[^「」\r\n]{1,64})」' + _TAIL)
_SPOKEN = re.compile(
    r'(?:請問|幫我看看|幫我看一下)?\s*(?P<left>[\w -]{2,40}?)\s*(?:和|跟|與)\s*(?P<right>[\w -]{2,40}?)'
    r'(?:的?那兩(?:份|張)|的?這兩(?:份|張)|各自的|的兩(?:份|張))\s*(?P<file>[\w .-]{1,64})[，,]\s*'
    r'(?P<row>[\w -]{1,80}?)(?:那(?:一)?列)?的(?P<field>[\w -]{1,60}?)\s*'
    r'(?P<question>(?:怎麼|為什麼)(?:會)?(?:不一樣|不同|有差異)|(?:相差|差了?)(?:多少|幾個)|有什麼差別)[？?。]?')


def request(text):
    match = _QUERY.fullmatch(text.strip())
    if not match or match['first'].casefold() == match['second'].casefold():
        return None
    fields = re.findall(r'「([^「」]+)」', match['fields'] or '')
    if len(set(fields)) != len(fields):
        return None
    return match['work'], (match['first'], match['second']), match['row'], fields


def cross_work_request(text):
    match = _ACROSS_WORKS.fullmatch(text.strip())
    if not match:
        spoken = _SPOKEN.fullmatch(text.strip())
        if not spoken:
            return None
        work = [spoken[name].strip() for name in ('left', 'right')]
        if any(len(s) < 2 or re.match(r'如果|假設|不要|不是|別把|先別', s) for s in work):
            return None
        reason = spoken['question'].startswith(('怎麼', '為什麼'))
        return ([(s, spoken['file'].strip()) for s in work], spoken['row'].strip(),
                [spoken['field'].strip()], 'reason' if reason else 'difference')
    fields = re.findall(r'「([^「」]+)」', match['fields'] or '')
    if len(set(fields)) != len(fields):
        return None
    pair = [(match['work'], match['first'] or match['last']), (match['other'] or match['shared'], match['last'])]
    return pair, match['row'], fields, None


def _field_changes(left, right, keys, show_values):
    changes = []
    for key in keys:
        entry = {'field': key, 'status': 'unknown'}
        changes.append(entry)
        for side, record in (('left', left), ('right', right)):
            if show_values and record is not None and key in record and artifacts.bounded_scalar(record[key]):
                entry[side] = record[key]
        if left is None or right is None:
            continue
        if key in left and key in right:
            a, b = left[key], right[key]
            try:
                # Preserve JSON types even inside arrays; object key order is immaterial.
                same = json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)
            except (ValueError, RecursionError):
                continue
            entry['status'] = 'same' if same else 'changed'
        elif key in left or key in right:
            entry['status'] = 'added' if key in right else 'removed'
    return changes


def _bounded_keys(keys):
    return len(keys) <= 24 and all(0 < len(k) <= 80 and k.isprintable() for k in keys)


def _table_changes(tables, requested):
    (first_header, first_rows), (second_header, second_rows) = tables
    if first_header[0] != second_header[0]:
        return {'status': 'different_row_keys'}
    keys = requested or list(dict.fromkeys(first_header[1:] + second_header[1:]))
    if not _bounded_keys(keys):
        return {'status': 'choose_fields'}
    groups = []
    for header, rows in tables:
        indexed = {}
        for row in rows:
            indexed.setdefault(row[0], []).append(row)
        groups.append(indexed)
    labels = list(dict.fromkeys([*groups[0], *groups[1]]))
    if len(labels) > 24 or len(labels) * len(keys) > 64 or any(
            not label or len(label) > 120 or not label.isprintable() for label in labels):
        return {'status': 'choose_row', 'row_key': first_header[0]}
    result = []
    for label in labels:
        first, second = [group.get(label, []) for group in groups]
        entry = {'row': label}
        if len(first) > 1 or len(second) > 1:
            entry['status'] = 'row_ambiguous'
        elif not first or not second:
            entry['status'] = 'only_first' if first else 'only_second'
        else:
            entry.update(status='compared', fields=_field_changes(dict(zip(first_header, first[0], strict=True)),
                         dict(zip(second_header, second[0], strict=True)), keys, bool(requested)))
        result.append(entry)
    return {'status': 'compared', 'row_key': first_header[0], 'rows': result}


def compare(store, db, sid, sources, row, requested, *, reason=False):
    result = {'files': [], 'row': row}
    records, tables = [], []
    whole_tables = row is None and all(source['name'].lower().endswith('.csv') for source in sources)
    for source in sources:
        receipt, content = {}, None
        if 'goal_id' in source and 'status' not in source:
            receipt, content = artifacts.read_delivery(store, db, sid, source['goal_id'], source['name'],
                                                      match_stem=bool(source.get('requested_stem')))
        fields = None
        if content is not None:
            if whole_tables:
                tables.append(parse_csv(content.removeprefix('\ufeff')))
                receipt.update(status='table', row_key=tables[-1][0][0])
            else:
                record, fields = artifacts.delivery_record(receipt['name'], content, row)
                receipt.update(record)
        metadata = source if 'work' in source else {'name': source['name']}
        result['files'].append({**metadata, **receipt})
        records.append(fields)
    if reason:
        field = requested[0]
        headers = [field + suffix for suffix in ('差異原因', '變動原因', '更正原因')]
        result['recorded_reasons'] = [
            {key: record[key] for key in headers if record and field in record and isinstance(record.get(key), str)
             and record[key].strip() and artifacts.bounded_scalar(record[key])} for record in records]
    if len(tables) == 2:
        return {**result, **_table_changes(tables, requested)}
    left, right = records
    first_key, second_key = (f.get('row_key') for f in result['files'])
    if left is not None and right is not None and first_key != second_key:
        return {**result, 'status': 'different_row_keys'}
    keys = requested or list(dict.fromkeys([*(left or {}), *(right or {})]))
    if not _bounded_keys(keys):
        return {**result, 'status': 'choose_fields'}
    return {**result, 'status': 'compared' if left is not None and right is not None else 'incomplete',
            'fields': _field_changes(left, right, keys, bool(requested))}


def describe(result):
    if result['status'] == 'selection_stale':
        return '候選工作或另一方的工作已變更。請重新送出原本的比較問題。\n' + result.get('original_request', '')
    lines = []
    for file in result['files']:
        disk = {'matches': '副本相符', 'missing': '副本缺失', 'changed': '副本已變動'}.get(file.get('disk'), '副本未核對')
        state = {'row_missing': '找不到指定列', 'row_ambiguous': '列名重複', 'not_in_delivery': '未列入交付',
                 'select_row': '需要指定資料列', 'not_delivered': '尚未交付', 'record': '已核對交付紀錄',
                 'table': '已核對整表交付紀錄', 'work_missing': '找不到這份工作', 'work_ambiguous': '工作名稱不唯一',
                 'same_work': '兩個名稱指向同一工作'}.get(file['status'], '無法核對')
        title = f"「{file.get('title', file['work'])}」　" if 'work' in file else ''
        lines.append(f"{title}{file['name']}　{state}，{disk}")
        if 'goal_id' in file:
            lines.append(f"工作編號　{file['goal_id']}")
        for option in file.get('candidates', []):
            lines.append(f"  {option['title']}　{option['goal_id']}")
        if file.get('status') == 'select_file':
            lines.append('請指定完整檔名　' + '、'.join(file['names']))
        if 'sha256' in file:
            lines.append(file['sha256'])
    if result['row'] is not None:
        lines.append('資料列　' + result['row'])
    if result['status'] == 'different_row_keys':
        lines.append('兩份表辨認資料列的欄位不同。')
    if result['status'] == 'choose_fields':
        lines.append('請指定要比較的欄位。')
    if result['status'] == 'choose_row':
        lines.append('請依第一欄指定資料列。')
    for row in result.get('rows', []):
        state = {'only_first': '僅第一份有此列', 'only_second': '僅第二份有此列', 'row_ambiguous': '列名重複'}
        lines.append(row['row'] + '　' + state.get(row['status'], ''))
        lines.extend(_describe_fields(row.get('fields', [])))
    lines.extend(_describe_fields(result.get('fields', [])))
    for source, reasons in zip(result['files'], result.get('recorded_reasons', [])):
        for header, value in reasons.items():
            lines.append(f"{source.get('title', source['work'])}　{header}　{value}")
    if 'recorded_reasons' in result and not any(result['recorded_reasons']):
        lines.append('已核對的資料沒有提供該欄位專屬的差異原因。')
    return '\n'.join(lines)


def _describe_fields(fields):
    for field in fields:
        status = {'same': '相同', 'changed': '已變動', 'added': '新增', 'removed': '移除', 'unknown': '無法判定'}[field['status']]
        values = [json.dumps(field[key], ensure_ascii=False) if key in field else '—' for key in ('left', 'right')]
        yield '　'.join([field['field'], status, *values]) if 'left' in field or 'right' in field else field['field'] + '　' + status
