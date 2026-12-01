"""Copy explicitly requested lines from current or compared document versions."""
import hashlib
import re
import unicodedata

from .document_ranges import BATCH_FIELDS, MAX_LINES, MAX_RANGES, READ_CHAR_BUDGET, STATUS_TEXT


MODE = 'local_document_line_copy'
FIELD = 'document_line_copy'
SCHEMA = 'document_line_copy_v1'
BATCH_SCHEMA = 'document_line_copy_v2'
COMPARISON_SCHEMA = 'document_line_copy_from_comparison_v1'
_RANGE = re.compile(r'\[D([0-9]{1,12}):L([0-9]{1,12})(?:-L([0-9]{1,12}))?\]', re.I)
_REQUEST = re.compile(
    r'(?:只根據匯入文件回答[。.!！]\s*)?(?:文件問答[ \t]*:[ \t]*)?'
    r'(?:從比較[ \t]*#(?P<comparison_id>[1-9][0-9]{0,18})[ \t]*[,，][ \t]*)?'
    rf'(?:請\s*)?(?:依序\s*)?逐字(?:重貼|列出|讀取)\s*'
    rf'(?P<ranges>{_RANGE.pattern}(?:\s*[、,，和及與]\s*{_RANGE.pattern}){{0,{MAX_RANGES - 1}}})[。.!！]?', re.I)
_ITEM_FIELDS = {'selection', 'status', 'text', 'text_sha256', 'documents'}
_INVALID = '文件逐字查閱的範圍、原文或保存結果不符。'


def _parse_request(question):
    if not isinstance(question, str):
        return None
    match = _REQUEST.fullmatch(unicodedata.normalize('NFKC', question.strip()))
    if match is None:
        return None
    comparison_id = int(value) if (value := match['comparison_id']) else None
    if comparison_id is not None and comparison_id >= 2**63:
        return None
    return comparison_id, [dict(zip(BATCH_FIELDS, (int(doc), int(first), int(last or first)), strict=True))
                           for doc, first, last in _RANGE.findall(match['ranges'])]


def parse(question):
    parsed = _parse_request(question)
    return parsed[1] if parsed is not None else None


def accepts(engine, question):
    from .engine import IIS_CHAT_INTERFACE
    from scripts.learning.runtime import web_lookup_allowed

    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed()
            and parse(question) is not None)


def unavailable(selection, source):
    start, end = (selection[key] for key in ('start_line', 'end_line'))
    if start < 1 or end < start:
        return 'invalid_range'
    if source is None:
        return 'document_not_attached'
    if end - start + 1 > MAX_LINES:
        return 'range_too_large'
    if end > source['total_lines']:
        return 'line_out_of_bounds'
    return None


def document_snapshot(selection, source, text):
    excerpts = []
    if text is not None:
        lines = '\n'.join(f'L{number}: {line}' for number, line in
                          enumerate(text.splitlines(), selection['start_line']))
        excerpts.append({**selection, 'name': source['name'], 'sha256': source['sha256'], 'text': lines,
                         'partial_line': False, 'matched_query': False, 'requested_range': True})
    return {'catalog': [source] if source is not None else [], 'excerpts': excerpts}


def text_hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest() if text is not None else None


def _read_document(db, sid, document_id):
    document = db.execute('SELECT name,sha256,content FROM documents WHERE session_id=? AND id=?',
                          (sid, document_id)).fetchone()
    if document is None:
        return None, []
    name, sha256, content = document
    return _document_data(document_id, {'name': name, 'sha256': sha256, 'content': content})


def _document_data(document_id, document):
    lines = document['content'].splitlines(keepends=True)
    return {'document_id': document_id, 'name': document['name'], 'sha256': document['sha256'],
            'total_lines': len(lines)}, lines


def _capture_range(selection, source, lines, remaining):
    status, text = unavailable(selection, source), None
    if status is None:
        selected = ''.join(lines[selection['start_line'] - 1:selection['end_line']])
        status = 'character_limit' if len(selected) > remaining else 'provided'
        if status == 'provided':
            text = selected
    return {'selection': selection, 'status': status,
            'text': text, 'text_sha256': text_hash(text), 'documents': document_snapshot(selection, source, text)}


def _combined_documents(items):
    sources, excerpts = {}, []
    for item in items:
        document_id = item['selection']['document_id']
        catalog = item['documents']['catalog']
        source = catalog[0] if catalog else None
        if sources.setdefault(document_id, source) != source:
            raise ValueError(_INVALID)
        excerpts.extend(item['documents']['excerpts'])
    return {'catalog': [source for source in sources.values() if source is not None], 'excerpts': excerpts}


def capture(db, sid, question, *, before):
    parsed = _parse_request(question)
    if parsed is None:
        raise ValueError('文件逐字查閱需要明確的文件編號與行號。')
    comparison_id, selections = parsed
    if comparison_id is None:
        documents = {did: _read_document(db, sid, did) for did in dict.fromkeys(row['document_id'] for row in selections)}
    else:
        from .document_chat_compare import saved_sources
        documents = {row['id']: _document_data(row['id'], row) for row in saved_sources(db, sid, before, comparison_id)}
    remaining, items = READ_CHAR_BUDGET, []
    for selection in selections:
        source, lines = documents.get(selection['document_id'], (None, []))
        item = _capture_range(selection, source, lines, remaining)
        items.append(item)
        remaining -= len(item['text'] or '')
    if comparison_id is not None:
        return {'schema': COMPARISON_SCHEMA, 'request': question, 'comparison_id': comparison_id,
                'comparison_found': bool(documents), 'items': items, 'documents': _combined_documents(items)}
    if len(items) == 1:
        return {'schema': SCHEMA, 'request': question, **items[0]}
    return {'schema': BATCH_SCHEMA, 'request': question, 'items': items, 'documents': _combined_documents(items)}


def label(selection):
    document, start, end = (selection[key] for key in BATCH_FIELDS)
    return f'D{document} 第 {start} 行' if start == end else f'D{document} 第 {start} 至 {end} 行'


def output(plan):
    historical = plan['schema'] == COMPARISON_SCHEMA
    if historical and not plan['comparison_found']:
        return '指定的比較回答沒有可查閱的文件版本。請核對同一對話的回答編號。'
    items = plan.get('items', [plan])
    if len(items) == 1:
        item = items[0]
        return item['text'] if item['status'] == 'provided' else label(item['selection']) + '。' + _status_text(item, historical)
    return '\n\n'.join(label(item['selection']) + '\n' +
                       (item['text'] if item['status'] == 'provided' else _status_text(item, historical))
                       for item in items)


def _status_text(item, historical):
    if historical and item['status'] == 'document_not_attached':
        return '此來源編號不在指定比較的文件版本中。'
    return STATUS_TEXT[item['status']]


def _validate_range(item, selection, remaining):
    if not isinstance(item, dict) or set(item) != _ITEM_FIELDS or selection != item['selection']:
        raise ValueError(_INVALID)
    documents = item['documents']
    if (not isinstance(documents, dict) or not isinstance(catalog := documents.get('catalog'), list) or len(catalog) > 1):
        raise ValueError(_INVALID)
    source = catalog[0] if catalog else None
    if catalog and (not isinstance(source, dict) or set(source) != {'document_id', 'name', 'sha256', 'total_lines'}
                    or source['document_id'] != selection['document_id'] or not isinstance(source['name'], str)
                    or not isinstance(source['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', source['sha256'])
                    or type(source['total_lines']) is not int or source['total_lines'] < 1):
        raise ValueError(_INVALID)
    text, status = item['text'], item['status']
    missing = unavailable(selection, source)
    if status == 'provided':
        if (missing or not isinstance(text, str) or len(text) > remaining
                or len(text.splitlines()) != selection['end_line'] - selection['start_line'] + 1):
            raise ValueError(_INVALID)
    elif status != (missing or 'character_limit') or text is not None:
        raise ValueError(_INVALID)
    if item['text_sha256'] != text_hash(text) or documents != document_snapshot(selection, source, text):
        raise ValueError(_INVALID)
    return len(text or '')


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict) or set(receipt) != {'plan'} or not isinstance(plan := receipt['plan'], dict):
        raise ValueError(_INVALID)
    parsed = _parse_request(question)
    if parsed is None or question != plan.get('request'):
        raise ValueError(_INVALID)
    comparison_id, selections = parsed
    if comparison_id is None and len(selections) == 1:
        if set(plan) != {'schema', 'request'} | _ITEM_FIELDS or plan['schema'] != SCHEMA:
            raise ValueError(_INVALID)
        _validate_range({key: plan[key] for key in _ITEM_FIELDS}, selections[0], READ_CHAR_BUDGET)
    else:
        fields = {'schema', 'request', 'items', 'documents'}
        schema = BATCH_SCHEMA
        if comparison_id is not None:
            fields |= {'comparison_id', 'comparison_found'}
            schema = COMPARISON_SCHEMA
            if (type(plan.get('comparison_id')) is not int or plan['comparison_id'] != comparison_id
                    or type(plan.get('comparison_found')) is not bool):
                raise ValueError(_INVALID)
        if (set(plan) != fields or plan['schema'] != schema
                or not isinstance(items := plan['items'], list) or len(items) != len(selections)):
            raise ValueError(_INVALID)
        remaining = READ_CHAR_BUDGET
        for item, selection in zip(items, selections, strict=True):
            remaining -= _validate_range(item, selection, remaining)
        if plan['documents'] != _combined_documents(items):
            raise ValueError(_INVALID)
        if plan.get('comparison_found') is False and plan['documents']['catalog']:
            raise ValueError(_INVALID)
    if delivered != output(plan):
        raise ValueError(_INVALID)
    return receipt


def validate_origin(db, sid, user_message_id, plan):
    if plan['schema'] == COMPARISON_SCHEMA and capture(db, sid, plan['request'], before=user_message_id) != plan:
        raise ValueError('逐字查閱與指定比較的文件版本不符。')
