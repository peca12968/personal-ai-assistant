"""Resolve a named approval from explicit document events and a scoped code table."""
import re

from . import document_line_copy, document_ranges, local_answer_receipts


MODE = 'local_approval_ledger'
FIELD = 'approval_ledger'
SCHEMA = 'approval_ledger_v1'
DOCUMENT_SCHEMA = 'approval_ledger_documents_v2'
CHOICE_SCHEMA = 'approval_ledger_choice_v3'
FALLBACK_SCHEMA = 'approval_ledger_fallback_v4'
MAX_ROWS = 32
PARENT_CHANGED = '上一則決議選項已變更，請重新載入對話後核對。'
SOURCE_CHANGED = '已核對的文件已變更，請重新送出完整的決議查詢。'
_INVALID = '決議核對與保存的原文或結果不符。'
_LABEL = r'[^「」｜\[\]\x00-\x1f]{1,48}'
_CODE = re.compile(r'[A-Za-z0-9\u3400-\u9fff_-]{1,24}')
_REFERENCE = r'\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}(?:-L[1-9][0-9]{0,11})?\]'
_DOCUMENT = r'\[D(?P<document_id>[1-9][0-9]{0,11})\]'
_CHOICE = re.compile(rf'(?:(?:用|選|選擇|選用|採用|請用|我要用)[ \t]*)?{_DOCUMENT}[。.]?', re.I)
_NAME = r'「(?P<filename>[^「」\r\n\x00-\x1f]{1,255})」'
_DOCUMENT_TOKEN = re.compile(rf'{_DOCUMENT}|{_NAME}', re.I)
_DOCUMENT_SOURCE = r'\[D[1-9][0-9]{0,11}\]|「[^「」\r\n\x00-\x1f]{1,255}」'
_REQUEST = re.compile(rf'決議核對[：:][ \t]*「(?P<batch>{_LABEL})」的「(?P<field>{_LABEL})」[ \t]*依[ \t]*'
                      rf'(?:(?P<ranges>{_REFERENCE}(?:、{_REFERENCE}){{0,7}})|'
                      rf'(?P<documents>(?:{_DOCUMENT_SOURCE})(?:[ \t]*[、和及與][ \t]*(?:{_DOCUMENT_SOURCE})){{0,7}}))'
                      r'(?P<short>[，,]只回代碼)?[。.]?', re.I)
_FALLBACK = re.compile(rf'決議核對[：:][ \t]*「(?P<batch>{_LABEL})」的「(?P<field>{_LABEL})」[ \t]*依[ \t]*'
                       rf'(?P<authority>{_REFERENCE})[，,][ \t]*代碼先讀[ \t]*(?P<primary>{_REFERENCE})'
                       rf'[，,][ \t]*無法查讀時改用[ \t]*(?P<backup>{_REFERENCE})(?P<short>[，,]只回代碼)?[。.]?', re.I)
_AUTHORIZATION = re.compile(rf'代碼來源｜(?P<order>[1-9][0-9]{{0,8}})｜(?P<batch>{_LABEL})｜(?P<field>{_LABEL})｜'
                            r'D(?P<document>[1-9][0-9]{0,11})｜(?P<state>核准|撤回)')
_FALLBACK_ROLES = ('authority', 'primary', 'backup')
_EVENT = re.compile(rf'決議｜(?P<order>[1-9][0-9]{{0,8}})｜(?P<batch>{_LABEL})｜(?P<field>{_LABEL})｜'
                    r'(?P<state>核准|撤回|擬核准|擬撤回)')
_MAPPING = re.compile(rf'代碼｜(?P<batch>{_LABEL})｜(?P<field>{_LABEL})｜(?P<state>有效|撤回)｜(?P<code>{_CODE.pattern})')


def matches(question):
    from . import approval_replenishment

    return isinstance(question, str) and bool(_REQUEST.fullmatch(question) or _FALLBACK.fullmatch(question)
                                              or approval_replenishment.matches(question))


def reply(question):
    match = _CHOICE.fullmatch(question)
    return int(match['document_id']) if match else None


def pending(context):
    receipt = context.get(FIELD)
    if context.get('response_mode') == MODE and isinstance(receipt, dict):
        result = receipt.get('result')
        return (isinstance(result, dict) and result.get('status') == 'unresolved_documents'
                and any(item['candidates'] for item in result['selections']))
    return False


def anchor(db, sid, before=2**63 - 1):
    row = db.execute("""SELECT m.id,m.role,c.payload FROM messages m
        LEFT JOIN answer_contexts c ON c.message_id=m.id WHERE m.session_id=? AND m.id<?
        ORDER BY m.id DESC LIMIT 1""", (sid, before)).fetchone()
    if row is None or row[1] != 'assistant' or row[2] is None:
        return None
    context = local_answer_receipts.load_context(row[2])
    if not isinstance(context, dict) or not pending(context):
        return None
    receipt = local_answer_receipts.checked_row(db, row[0], context, MODE, FIELD, validate, 'literal')
    plan = receipt['plan']
    return row[0], plan['resolved'] if plan['schema'] == CHOICE_SCHEMA else plan


def _request(question):
    parsed = _REQUEST.fullmatch(question) if isinstance(question, str) else None
    if parsed is None or any(parsed[key] != parsed[key].strip() for key in ('batch', 'field')):
        raise ValueError('決議核對需要完整批次、欄位和指定文件來源。')
    if parsed['documents'] is not None:
        return parsed, None
    lookup = '逐字讀取 ' + parsed['ranges'].upper()
    ranges = document_line_copy.parse(lookup)
    document_ranges.validate_batch({'ranges': ranges})
    if any(item['end_line'] < item['start_line'] for item in ranges):
        raise ValueError('決議核對的開始行不得晚於結束行。')
    count = sum(item['end_line'] - item['start_line'] + 1 for item in ranges)
    if count > MAX_ROWS:
        raise ValueError(f'決議核對最多查閱 {MAX_ROWS} 行。')
    positions = {(item['document_id'], number) for item in ranges
                 for number in range(item['start_line'], item['end_line'] + 1)}
    if len(positions) != count:
        raise ValueError('決議核對指定的文件行不可重疊。')
    return parsed, lookup


def _selectors(parsed):
    return [match.groupdict() for match in _DOCUMENT_TOKEN.finditer(parsed['documents'])]


def _find_documents(db, sid, selector):
    if selector['filename'] is not None:
        query, value = 'name=? COLLATE BINARY', selector['filename']
    else:
        query, value = 'id=?', int(selector['document_id'])
    records = db.execute('SELECT id,name,sha256,content FROM documents WHERE session_id=? AND '
                         + query + ' ORDER BY id', (sid, value))
    return [{'document_id': did, 'name': name, 'sha256': digest, 'total_lines': len(text.splitlines())}
            for did, name, digest, text in records]


def _document_choice(selectors, bindings):
    if not isinstance(bindings, list) or len(bindings) != len(selectors):
        raise ValueError(_INVALID)
    unresolved, selected = [], []
    for selector, rows in zip(selectors, bindings, strict=True):
        if not isinstance(rows, list) or len(rows) > document_ranges.MAX_RANGES:
            raise ValueError(_INVALID)
        ids = []
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {'document_id', 'name', 'sha256', 'total_lines'}
                    or type(row['document_id']) is not int or not 1 <= row['document_id'] < 10**12
                    or not isinstance(row['name'], str) or not 1 <= len(row['name']) <= 255
                    or not isinstance(row['sha256'], str) or not re.fullmatch(r'[0-9a-f]{64}', row['sha256'])
                    or type(row['total_lines']) is not int or row['total_lines'] < 0
                    or (selector['filename'] is not None and row['name'] != selector['filename'])
                    or (selector['document_id'] is not None and row['document_id'] != int(selector['document_id']))):
                raise ValueError(_INVALID)
            ids.append(row['document_id'])
        if ids != sorted(set(ids)):
            raise ValueError(_INVALID)
        if len(rows) == 1:
            selected.append(rows[0])
        else:
            label = f'「{selector["filename"]}」' if selector['filename'] is not None else f'[D{selector["document_id"]}]'
            unresolved.append({'selection': label, 'candidates': ids})
    if unresolved:
        return None, None, {'status': 'unresolved_documents', 'selections': unresolved}
    ids = [row['document_id'] for row in selected]
    if len(set(ids)) != len(ids):
        return None, None, {'status': 'duplicate_documents'}
    if any(row['total_lines'] == 0 for row in selected):
        return None, None, {'status': 'empty_documents', 'documents': [row['document_id'] for row in selected
                                                                      if row['total_lines'] == 0]}
    lines = sum(row['total_lines'] for row in selected)
    if lines > MAX_ROWS:
        return None, None, {'status': 'document_limit', 'line_count': lines}
    ranges = [f'[D{row["document_id"]}:L1-L{row["total_lines"]}]' for row in selected]
    return '逐字讀取 ' + '、'.join(ranges), selected, None


def _choice_question(previous, question):
    if not isinstance(previous, dict) or previous.get('schema') != DOCUMENT_SCHEMA:
        raise ValueError(_INVALID)
    parsed, _ = _request(previous['request'])
    _, prior = evaluate(previous)
    selector = reply(question)
    if selector is None or prior['result']['status'] != 'unresolved_documents':
        raise ValueError(_INVALID)
    matches = [(index, row) for index, rows in enumerate(previous['bindings']) if len(rows) > 1
               for row in rows if row['document_id'] == selector]
    if len(matches) != 1:
        raise ValueError('請選用上一則答覆列出的文件編號。')
    pinned = {index: rows[0] for index, rows in enumerate(previous['bindings']) if len(rows) == 1}
    index, selected = matches[0]
    pinned[index] = selected
    begin, end = parsed.span('documents')
    positions = iter(range(len(previous['bindings'])))

    def replace(match):
        row = pinned.get(next(positions))
        return f'[D{row["document_id"]}]' if row else match[0]

    sources = _DOCUMENT_TOKEN.sub(replace, parsed['documents'])
    return parsed[0][:begin] + sources + parsed[0][end:], pinned


def capture(db, sid, question, *, before, expected_parent=None):
    if reply(question) is not None:
        previous = anchor(db, sid, before)
        if previous is None or (expected_parent is not None and previous[0] != expected_parent):
            raise ValueError(PARENT_CHANGED)
        parent, prior_plan = previous
        effective, pinned = _choice_question(prior_plan, question)
        resolved = capture(db, sid, effective, before=before)
        if any(resolved['bindings'][index] != [row] for index, row in pinned.items()):
            raise ValueError(SOURCE_CHANGED)
        return {'schema': CHOICE_SCHEMA, 'request': question, 'parent': parent, 'previous': prior_plan,
                'resolved': resolved, 'documents': resolved['documents']}
    from . import approval_replenishment
    if approval_replenishment.matches(question):
        return approval_replenishment.capture(db, sid, question, before=before)
    if _FALLBACK.fullmatch(question):
        return _capture_fallback(db, sid, question, before)
    parsed, lookup = _request(question)
    schema, bindings = SCHEMA, None
    if lookup is None:
        schema = DOCUMENT_SCHEMA
        selectors = _selectors(parsed)
        bindings = [_find_documents(db, sid, selector) for selector in selectors]
        lookup, _, _ = _document_choice(selectors, bindings)
    source = document_line_copy.capture(db, sid, lookup, before=before) if lookup else None
    documents = source['documents'] if source else {'catalog': [], 'excerpts': []}
    plan = {'schema': schema, 'request': question, 'source': source, 'documents': documents}
    if bindings is not None:
        plan['bindings'] = bindings
    return plan


def _location(location):
    return f'D{location["document_id"]} 第 {location["line"]} 行'


def _records(items, parsed, *, authorizations=None, mappings_only=False):
    decisions, mappings = [], []
    for item in items:
        selection = item['selection']
        for number, raw in enumerate(item['text'].splitlines(), selection['start_line']):
            if not raw.strip():
                continue
            place = {'document_id': selection['document_id'], 'line': number}
            if authorizations is not None and (entry := _AUTHORIZATION.fullmatch(raw)):
                if (entry['batch'], entry['field']) == (parsed['batch'], parsed['field']):
                    authorizations.setdefault(int(entry['document']), []).append(
                        (int(entry['order']), entry['state'], place))
                continue
            event = None if mappings_only else _EVENT.fullmatch(raw)
            mapping = _MAPPING.fullmatch(raw)
            row = event or mapping
            if row is None or any(row[key] != row[key].strip() for key in ('batch', 'field')):
                return None, None, place
            if (row['batch'], row['field']) != (parsed['batch'], parsed['field']):
                continue
            if event and row['state'] in ('核准', '撤回'):
                decisions.append((int(row['order']), '有效' if row['state'] == '核准' else '撤回', place))
            elif mapping:
                mappings.append((row['state'], row['code'], place))
    return decisions, mappings, None


def _resolve(items, parsed):
    missing = [item for item in items if item['status'] != 'provided']
    if missing:
        return {'status': 'missing_source', 'ranges': [item['selection'] for item in missing]}
    decisions, mappings, invalid = _records(items, parsed)
    if invalid:
        return {'status': 'invalid_row', 'row': invalid}
    return _decision(decisions, mappings)


def _decision(decisions, mappings):
    if not decisions:
        return {'status': 'missing_decision', 'decision_lines': []}
    order = max(row[0] for row in decisions)
    final = [row for row in decisions if row[0] == order]
    current = {'status': 'decision_conflict', 'order': order, 'decision_lines': [row[2] for row in final]}
    states = {row[1] for row in final}
    if len(states) != 1:
        return current
    state, = states
    applicable = [row for row in mappings if row[0] == state]
    codes = {row[1] for row in applicable}
    current.update(state=state, code_lines=[row[2] for row in applicable])
    if not codes:
        current['status'] = 'missing_code'
    elif len(codes) != 1:
        current['status'] = 'code_conflict'
    else:
        current['status'] = 'ready'
        current['code'], = codes
    return current


def _fallback_request(question):
    parsed = _FALLBACK.fullmatch(question) if isinstance(question, str) else None
    if parsed is None or any(parsed[key] != parsed[key].strip() for key in ('batch', 'field')):
        raise ValueError(_INVALID)
    lookups = {role: '逐字讀取 ' + parsed[role].upper() for role in _FALLBACK_ROLES}
    _check_lookup_ranges(lookups.values())
    return parsed, lookups


def _check_lookup_ranges(lookups):
    ranges = [document_line_copy.parse(lookup)[0] for lookup in lookups]
    document_ranges.validate_batch({'ranges': ranges})
    if len({row['document_id'] for row in ranges}) != len(ranges):
        raise ValueError('請為決議台帳和各代碼來源指定不同的文件。')
    if any(row['end_line'] < row['start_line'] for row in ranges) or sum(
            row['end_line'] - row['start_line'] + 1 for row in ranges) > MAX_ROWS:
        raise ValueError(f'決議核對請指定有效範圍，合計最多 {MAX_ROWS} 行。')


def _authorization(rows):
    if not rows:
        return 'missing', []
    order = max(row[0] for row in rows)
    latest = [(state, line) for sequence, state, line in rows if sequence == order]
    status = {state for state, _ in latest}
    authorization = 'approved' if status == {'核准'} else 'withdrawn' if status == {'撤回'} else 'conflict'
    return authorization, [line for _, line in latest]


def _resolve_fallback(parsed, read):
    authority = read('authority')
    if authority['status'] != 'provided':
        return {'status': 'authority_missing', 'range': authority['selection']}
    permissions = {}
    decisions, _, invalid = _records([authority], parsed, authorizations=permissions)
    if invalid:
        return {'status': 'invalid_row', 'row': invalid}
    state = _decision(decisions, [])
    if state['status'] != 'missing_code':
        return state

    unavailable = []
    authorization_lines = []
    for role in ('primary', 'backup'):
        lookup = document_line_copy.parse('逐字讀取 ' + parsed[role].upper())[0]
        authorization, lines = _authorization(permissions.get(lookup['document_id'], []))
        authorization_lines.extend(lines)
        evidence = {'decision_lines': state['decision_lines'], 'authorization_lines': authorization_lines}
        if authorization != 'approved':
            return {**evidence, 'status': 'fallback_not_authorized', 'role': role, 'range': lookup,
                    'authorization': authorization, 'unavailable': unavailable}
        source = read(role)
        if source['status'] != 'provided':
            unavailable.append(source['selection'])
            continue
        _, mappings, invalid = _records([source], parsed, mappings_only=True)
        if invalid:
            return {**evidence, 'status': 'invalid_row', 'row': invalid, 'unavailable': unavailable}
        return {**_decision(decisions, mappings), **evidence, 'unavailable': unavailable}
    return {**evidence, 'status': 'fallback_missing', 'unavailable': unavailable}


def _capture_reads(db, sid, before, lookups, resolve):
    reads = {}

    def read(role):
        reads[role] = document_line_copy.capture(db, sid, lookups[role], before=before)
        return reads[role]

    resolve(read)
    return {'reads': reads, 'documents': document_line_copy._combined_documents(reads.values())}


def _capture_fallback(db, sid, question, before):
    parsed, lookups = _fallback_request(question)
    return {'schema': FALLBACK_SCHEMA, 'request': question,
            **_capture_reads(db, sid, before, lookups, lambda read: _resolve_fallback(parsed, read))}


def _fallback_reply(parsed, result):
    status = result['status']
    if status == 'authority_missing':
        return f'請提供決議台帳的{document_line_copy.label(result["range"])}，以核對最新決議與代碼來源。'
    if status == 'fallback_missing':
        ranges = '、'.join(map(document_line_copy.label, result['unavailable']))
        return f'請補上可查讀的代碼對照。已核對決議，缺少的代碼來源為 {ranges}。'
    if status == 'fallback_not_authorized':
        document = f'D{result["range"]["document_id"]}'
        reason = {'withdrawn': f'{document} 的代碼來源核准已撤回。',
                  'conflict': f'{document} 的代碼來源核准與撤回紀錄衝突。',
                  'missing': f'缺少 {document} 的代碼來源核准紀錄。'}[result['authorization']]
        lead = '主要代碼無法查讀。' if result['role'] == 'backup' else ''
        return lead + reason + '請提供可核對的有效代碼來源。'
    return _reply(parsed, result)


def _evaluate_reads(plan, lookups, resolve):
    if not isinstance(plan['reads'], dict):
        raise ValueError(_INVALID)
    checked = {}

    def read(role):
        source = plan['reads'].get(role)
        if not isinstance(source, dict) or source.get('schema') != document_line_copy.SCHEMA:
            raise ValueError(_INVALID)
        document_line_copy.validate({'plan': source}, document_line_copy.output(source), lookups[role])
        checked[role] = source
        return source

    result = resolve(read)
    if checked != plan['reads'] or plan['documents'] != document_line_copy._combined_documents(checked.values()):
        raise ValueError(_INVALID)
    return result


def _evaluate_fallback(plan):
    if set(plan) != {'schema', 'request', 'reads', 'documents'}:
        raise ValueError(_INVALID)
    parsed, lookups = _fallback_request(plan['request'])
    result = _evaluate_reads(plan, lookups, lambda read: _resolve_fallback(parsed, read))
    return _fallback_reply(parsed, result), {'plan': plan, 'result': result}


def _reply(parsed, result):
    scope = f'「{parsed["batch"]}」的「{parsed["field"]}」'
    status = result['status']
    if status == 'unresolved_documents':
        lines = []
        for item in result['selections']:
            label, candidates = item['selection'], item['candidates']
            if candidates:
                choices = '、'.join(f'[D{did}]' for did in candidates)
                lines.append(f'{label}有多份。請將{label}改成要用的文件編號 {choices}。')
            else:
                lines.append(f'請在這個對話匯入 {label}，或核對完整檔名及文件編號。')
        return '\n'.join(lines)
    if status == 'duplicate_documents':
        return '同一文件被指定多次。請讓每份文件只出現一次。'
    if status == 'empty_documents':
        identifiers = '、'.join(f'D{did}' for did in result['documents'])
        return f'請提供 {identifiers} 的完整決議內容。'
    if status == 'document_limit':
        return f'指定文件共有 {result["line_count"]} 行。決議核對最多查閱 {MAX_ROWS} 行，請改用文件行號指定完整的相關紀錄。'
    if status == 'missing_source':
        ranges = '、'.join(map(document_line_copy.label, result['ranges']))
        return f'請提供可完整查讀的決議紀錄和代碼，缺少的範圍為 {ranges}。'
    if status == 'invalid_row':
        return f'請核對 {_location(result["row"])} 的格式，再查詢決議代碼。'
    if status == 'missing_decision':
        return f'請補上{scope}的正式核准或撤回紀錄。'
    if status == 'decision_conflict':
        return f'{scope}在決議第 {result["order"]} 號同時有核准與撤回。請確認哪一項生效。'
    state = '仍有效' if result['state'] == '有效' else '已撤回'
    if status == 'missing_code':
        return f'{scope}目前{state}。請補上這個狀態的代碼。'
    if status == 'code_conflict':
        return f'{scope}目前{state}。對照表有不同代碼，請確認要採用哪一個。'
    if parsed['short']:
        return result['code']
    return f'{scope}目前{state}，適用代碼為「{result["code"]}」。'


def evaluate(plan):
    if not isinstance(plan, dict):
        raise ValueError(_INVALID)
    if plan.get('schema') == FALLBACK_SCHEMA:
        return _evaluate_fallback(plan)
    from . import approval_replenishment
    if plan.get('schema') == approval_replenishment.SCHEMA:
        return approval_replenishment.evaluate(plan)
    if plan.get('schema') == CHOICE_SCHEMA:
        if (set(plan) != {'schema', 'request', 'parent', 'previous', 'resolved', 'documents'}
                or type(plan['parent']) is not int or not 1 <= plan['parent'] < 2**63
                or not isinstance(child := plan['resolved'], dict) or child.get('schema') != DOCUMENT_SCHEMA):
            raise ValueError(_INVALID)
        question, pinned = _choice_question(plan['previous'], plan['request'])
        answer, resolved = evaluate(child)
        if (child['request'] != question or plan['documents'] != child['documents']
                or any(child['bindings'][index] != [row] for index, row in pinned.items())):
            raise ValueError(_INVALID)
        return answer, {'plan': plan, 'result': resolved['result']}
    parsed, lookup = _request(plan.get('request'))
    required = {'schema', 'request', 'source', 'documents'}
    selected, result = None, None
    if lookup is None:
        if set(plan) != required | {'bindings'} or plan['schema'] != DOCUMENT_SCHEMA:
            raise ValueError(_INVALID)
        lookup, selected, result = _document_choice(_selectors(parsed), plan['bindings'])
    elif set(plan) != required or plan['schema'] != SCHEMA:
        raise ValueError(_INVALID)
    source = plan['source']
    if result is not None:
        if source is not None or plan['documents'] != {'catalog': [], 'excerpts': []}:
            raise ValueError(_INVALID)
    else:
        if (not isinstance(source, dict) or source.get('request') != lookup
                or source.get('schema') not in (document_line_copy.SCHEMA, document_line_copy.BATCH_SCHEMA)):
            raise ValueError(_INVALID)
        document_line_copy.validate({'plan': source}, document_line_copy.output(source), lookup)
        if plan['documents'] != source['documents'] or (selected is not None and source['documents']['catalog'] != selected):
            raise ValueError(_INVALID)
        result = _resolve(source.get('items', [source]), parsed)
    return _reply(parsed, result), {'plan': plan, 'result': result}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    answer, expected = evaluate(receipt.get('plan'))
    if expected != receipt or answer != delivered or expected['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def validate_origin(db, sid, uid, plan):
    if capture(db, sid, plan['request'], before=uid) != plan:
        raise ValueError('文件來源已變更，請重新指定決議紀錄。')


def validate_history(db, sid, uid, plan):
    # The initial answer run pins the source even if a newer version is imported later.
    if plan['schema'] == CHOICE_SCHEMA:
        if anchor(db, sid, uid) != (plan['parent'], plan['previous']):
            raise ValueError(_INVALID)
        plan = plan['resolved']
    from . import approval_replenishment
    if plan['schema'] == approval_replenishment.SCHEMA:
        approval_replenishment.validate_parent(db, sid, uid, plan)
    snapshots = plan['reads'].values() if plan['schema'] in (FALLBACK_SCHEMA, approval_replenishment.SCHEMA) else [plan['source']]
    for saved in snapshots:
        if saved is None:
            continue
        current = document_line_copy.capture(db, sid, saved['request'], before=uid)
        for before, after in zip(saved.get('items', [saved]), current.get('items', [current]), strict=True):
            if (before['status'] == after['status'] == 'provided'
                    and before['documents']['catalog'] == after['documents']['catalog'] and before != after):
                raise ValueError(_INVALID)


def sources(receipt):
    if not isinstance(receipt, dict) or not isinstance(result := receipt.get('result'), dict):
        return ''
    rows = result.get('decision_lines', []) + result.get('authorization_lines', []) + result.get('code_lines', [])
    return '、'.join(map(_location, rows))
