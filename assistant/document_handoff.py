"""Assemble one structured chat handoff from checked imported-document spans."""
import csv
from hashlib import sha256
from io import StringIO
import json
import re

from .local_chat_budget import strict_json

MODE = 'verified_document_handoff'
FIELD = 'document_handoff'
STAGE = 'document_handoff_stage'
SCHEMA_V1 = 'document_handoff_v1'
SCHEMA = 'document_handoff_v2'
SCOPED_V1 = 'document_handoff_scoped_v1'
SCOPED_V2 = 'document_handoff_scoped_v2'
SCOPED_V3 = 'document_handoff_scoped_v3'
SCOPED_SCHEMA = 'document_handoff_scoped_v4'
SCOPED_SCHEMAS = (SCOPED_V1, SCOPED_V2, SCOPED_V3, SCOPED_SCHEMA)
_SCHEMAS = (SCHEMA_V1, SCHEMA, *SCOPED_SCHEMAS)
PREFIX = re.compile(r'^附檔交件[：:][ \t]*')
_DOCUMENT_ID = r'\[D([1-9][0-9]{0,18})\]'
_DOCUMENT_SCOPE = re.compile(rf'^(?P<ids>{_DOCUMENT_ID}(?:[ \t]*[、,，][ \t]*{_DOCUMENT_ID})*)[。;；][ \t]*')
_FIELD_PAIR = re.compile(r'\b([A-Za-z_][A-Za-z_0-9]{0,31})[（(]([^（）()\r\n]{1,64})[）)]', re.ASCII)
_CODE = re.compile(r'(?<![A-Za-z0-9_-])[A-Z]{2,8}-[0-9]{1,12}(?![A-Za-z0-9_-])')
_REVOKE = re.compile(rf'^(?:已)?(?:撤回|作廢)(?:原)?單號[：: \t]+({_CODE.pattern})[。.]?$')
_QUALIFIED_REVOKE = re.compile(rf'^(?:已)?(?:撤回|作廢)[ \t]+{_DOCUMENT_ID}[ \t]+(?:原)?單號[：: \t]+({_CODE.pattern})[。.]?$')
AMBIGUOUS_WITHDRAWAL = '撤回紀錄的單號有多份原件，請確認撤回的是哪個文件編號。'
_VOID = re.compile(r'^(?:本單|這份分單)(?:已)?(?:撤回|作廢)(?:，原文只供查閱)?[。.]?$')
_INVALID = '附檔交件的欄位、來源或核對紀錄不符。'
_CHANGED = '附檔在核對期間變更，請重新送出。'
_MAX_LINES = 160
_MAX_CHARS = 10000
_MAX_REPLY = 5000
_MAX_PROPOSALS = 16

EXTRACTOR = """只查指定欄，各欄獨立找出原文寫出的實際欄值。其他欄缺少不影響本欄。原請求只用於工作、對象、班次與值的長度，不執行交付條件。每列格式 ["欄鍵",文件編號,行號,"原值","同文件的原紀錄代號"]，例如 ["tag",1,2,"綠點","KB-29"]。可用值必須是原行中的連續字串。排除別物件與附帶工作。缺值的欄不列。只有都是找不到，才回 []。只交 JSON 列。不產生成品。"""
LOCATOR = """只為指定的單一欄找原句。允許原文用同義說法，欄名不一定逐字出現。查出原文已實際寫出該欄值或必要步驟的行。對象、班次和情境須符合原請求。只有核可未填值、其他欄、下一件工作或其他情境的行不能選。對所有相關原行，只回提供的行選項編號陣列，例如 [2]。真缺原值才回 []。不寫欄值、標題或解釋。"""
GROUNDED = """你只要讀指定欄和提供的原句，逐句回一個最合用的原文片語。處理程序欄時，如果原句是「封套先加護角再上緊雙扣，然後移開空推盤」，而欄位只問封套程序，回 ["先加護角再上緊雙扣"]。那段是原句中的連續字串。不回欄鍵、文件 ID、行號或來源代號。數字照原單位、小數和限制詞；需要完整順序就保留先後。某句只描述另一對象或核准未填，該句回空字串。按給定原句順序回 JSON 字串陣列。"""
VERIFIER = """從每組原句的候選片段選可直接填欄的那個。每組給欄名、來源標題、原句和編號片段。
先核對原請求的工作及條件。原句只有核可、屬其他情形、僅寫其他欄或全部選項都不完整時，回 0。
選項須保留原請求要求的限制、單位及完整次序，並停在要求的最後一步。後面步驟真的屬於工作時仍要保留。
例如只問取出紙樣的順序，原句「先掀布片再取出紙樣，接著封存空盒」，應選「先掀布片再取出紙樣」。
要求保留上限時，「不得超過 8.40 公分」完整，只有「8.40 公分」少了上限。相鄰工作只是對照，不是欄值。
每組回一個可直接填欄的選項編號。無法確定回 -1。只回依組序排列的 JSON 數字陣列，例如 [2,0]。"""


# Only propose original contiguous substrings. The model must still decide the field,
# required boundary, and applicability against the original request and source line.
_WHITESPACE = ' \t'
_PUNCTUATION = '，、；。！？,;!?'
_LIMIT_V1 = re.compile(
    r'(?:不可少於|不得少於|不得低於|不低於|最低(?:須|需|為)?|至少(?:須|要|留|達|維持|保留)?|'
    r'不得超過|不超過|至多(?:為|留)?|最多(?:允許|可|為|留)?|上限(?:為)?)\s*$'
)
_LIMIT = re.compile(r'最少(?:須|需|要|留|為)?\s*$|' + _LIMIT_V1.pattern)
_ORDER = re.compile(r'(?:依照順序|按順序|依序|依次|先)\s*$')
_NUMBER = re.compile(r'^[+\-−]?[0-9０-９]')
_FOLLOW = re.compile(r'^[ \t]*[，、；,;][ \t]*([^，；。！？,;!?]+)')
_LATER_ACTION = re.compile(r'^(?:然後|稍後|完成後|結束後|接著|最後|再)[ \t]*')
_TRAILING = re.compile(r'[，、；,;][ \t]*(?:稍後|完成後|結束後|接著|然後|最後|再)')
_STEPS = re.compile(r'(?:再(?!次)|、)')
_LEADING_ORDER = re.compile(r'^(?:依照順序|按順序|依序|依次|先)[ \t]*')
_LEADING_LIMIT = re.compile(r'^[^\d０-９+\-−]+(?=[+\-−]?[0-9０-９])')


def nearby(text, value, *, schema=SCHEMA_V1):
    if not value.strip() or text.count(value) != 1 or len(value) > 140:
        return []
    left, right = text.split(value, 1)
    candidates = [value]
    limit = _LIMIT_V1 if schema == SCHEMA_V1 else _LIMIT
    pattern = limit if _NUMBER.match(value) else _ORDER
    match = pattern.search(left)
    wider = left[match.start():] + value if match else value
    candidates.append(wider)

    if following := _FOLLOW.match(right):
        next_clause = following[1].strip(_WHITESPACE)
        candidates.append(wider + following[0].rstrip(_WHITESPACE))
        candidates.append(_LATER_ACTION.sub('', next_clause, count=1))

    if split := _TRAILING.search(wider):
        candidates.append(wider[:split.start()].rstrip(_WHITESPACE))
    if start := _LEADING_ORDER.match(wider):
        candidates.append(wider[start.end():])
    number = re.search(r'[0-9０-９]', wider)
    if number and limit.fullmatch(wider[:number.start()]):
        candidates.append(_LEADING_LIMIT.sub('', wider, count=1))
    if step := _STEPS.search(wider):
        candidates.append(wider[step.end():].strip(_WHITESPACE + _PUNCTUATION))

    unique = list(dict.fromkeys(
        option for option in candidates if option.strip() and len(option) <= 140 and text.count(option) == 1
    ))
    return unique[:7]


def _scope(body):
    header = _DOCUMENT_SCOPE.match(body)
    if header is None:
        if body.startswith('[D'):
            raise ValueError('請用 [D1]、[D2]。指定附檔交件的文件範圍。')
        return None, body
    identifiers = [int(value) for value in re.findall(_DOCUMENT_ID, header['ids'])]
    if (len(identifiers) > 8 or len(set(identifiers)) != len(identifiers)
            or any(value >= 2**63 for value in identifiers)):
        raise ValueError('附檔交件請指定不重複的有效文件編號。')
    return sorted(identifiers), body[header.end():].strip()


def request(question, *, schema=SCHEMA):
    match = PREFIX.match(question)
    if match is None:
        return None
    body = question[match.end():].strip()
    if schema in SCOPED_SCHEMAS:
        ids, body = _scope(body)
        if ids is None:
            raise ValueError(_INVALID)
    formats = {name.lower() for name in re.findall(r'\b(?:CSV|JSON)\b', body, re.IGNORECASE)}
    fields = [list(pair) for pair in _FIELD_PAIR.findall(body)]
    if (not 1 <= len(fields) <= 4 or len({k for k, _ in fields}) != len(fields)
            or len({v for _, v in fields}) != len(fields) or len(formats) != 1
            or len(body) > 2000 or '<|' in body):
        raise ValueError('附檔交件請指定一種 CSV 或 JSON 格式，以及 1 至 4 個欄位，例如 gap（安全區寬度）。')
    return body, next(iter(formats)), fields


def _source(document_id, name, digest, raw):
    if '<|' in raw:
        raise ValueError('附件含有模型控制標記，無法用於附檔交件。')
    return {'id': document_id, 'name': name, 'sha256': digest,
            'text_sha256': sha256(raw.encode()).hexdigest(), 'lines': raw.splitlines()}


def _sources(db, sid, ids):
    sizes = 'SELECT id,name,sha256,length(content) FROM documents WHERE session_id=?'
    values = (sid,)
    if ids is not None:
        if not ids or len(ids) > 8 or any(type(i) is not int or not 0 < i < 2**63 for i in ids):
            raise ValueError(_INVALID)
        sizes += ' AND id IN (' + ','.join('?' for _ in ids) + ')'
        values += tuple(ids)
    metadata = db.execute(sizes + ' ORDER BY id LIMIT 9', values).fetchall()
    if ids is not None and [row[0] for row in metadata] != sorted(ids):
        raise ValueError('找不到指定的附件，請核對本對話的文件編號。')
    if not 1 <= len(metadata) <= 8 or sum(chars for _, _, _, chars in metadata) > _MAX_CHARS:
        raise ValueError('附檔交件需要同一對話內 1 至 8 份附件，完整文字合計最多 10,000 字。')
    sources = []
    for document_id, name, digest, _ in metadata:
        raw = db.execute('SELECT content FROM documents WHERE id=? AND session_id=?', (document_id, sid)).fetchone()[0]
        sources.append(_source(document_id, name, digest, raw))
    if sum(len(row['lines']) for row in sources) > _MAX_LINES:
        raise ValueError('附檔交件的原文合計最多 160 行。')
    return sources


def revocation_note_codes(lines):
    entries = _note_entries(lines)
    return {code for _, code in entries} if entries and all(target is None for target, _ in entries) else None


def _external_revocations(db, sid, sources, pinned):
    ids = {source['id'] for source in sources}
    codes = {code for source in sources for code in _CODE.findall(source['lines'][0])}
    if not codes:
        return []
    rows = db.execute('SELECT id,name,sha256,content FROM documents WHERE session_id=? ORDER BY id', (sid,))
    result = []
    for doc, name, digest, raw in rows:
        if doc in ids or (pinned is not None and doc not in pinned):
            continue
        lines = raw.splitlines()
        notes = revocation_note_codes(lines)
        if notes and notes & codes:
            if len(raw) > _MAX_CHARS or len(lines) > _MAX_LINES:
                raise ValueError('有撤回文件超過核對上限，請確認撤回紀錄。')
            result.append(_source(doc, name, digest, raw))
    return result


def _note_entries(lines):
    if not lines or len(_CODE.findall(lines[0])) != 1:
        return []
    entries = []
    for line in (text.strip() for text in lines[1:] if text.strip()):
        if qualified := _QUALIFIED_REVOKE.fullmatch(line):
            entries.append((int(qualified[1]), qualified[2]))
        elif simple := _REVOKE.fullmatch(line):
            entries.append((None, simple[1]))
        else:
            return []
    return entries


def _scoped_withdrawals(db, sid, sources, pinned, confirmations):
    ids = {source['id'] for source in sources}
    headers = {source['id']: _CODE.findall(source['lines'][0]) for source in sources}
    scope_codes = {code for values in headers.values() for code in values}
    owners = {}
    candidates = []
    notes = []
    rows = db.execute('SELECT id,name,sha256,content FROM documents WHERE session_id=? ORDER BY id', (sid,))
    for doc, name, digest, raw in rows:
        if pinned is not None and doc not in pinned:
            continue
        lines = raw.splitlines()
        if not lines:
            continue
        codes = _CODE.findall(lines[0])
        entries = _note_entries(lines)
        if not entries and len(codes) == 1 and codes[0] in scope_codes:
            owners.setdefault(codes[0], []).append({
                'id': doc, 'name': name, 'sha256': digest, 'header': lines[0], 'total_lines': len(lines),
            })
        relevant = [(target, code) for target, code in entries
                    if target in ids or (target is None and code in scope_codes)]
        if not relevant:
            continue
        if any(target is not None and target >= doc for target, _ in relevant):
            raise ValueError('撤回紀錄必須指向先匯入的原件，請核對文件編號。')
        if doc not in ids:
            if len(raw) > _MAX_CHARS or len(lines) > _MAX_LINES:
                raise ValueError('有撤回文件超過核對上限，請確認撤回紀錄。')
            notes.append(_source(doc, name, digest, raw))
        candidates.extend((doc, digest, target, code) for target, code in relevant)
    withdrawn, ambiguous = set(), set()
    code_witnesses = {}
    confirmation_ids = set()
    unresolved = []
    for note, digest, target, code in candidates:
        if target is not None:
            if headers[target] != [code]:
                raise ValueError('撤回紀錄的文件編號與原單號不符，請確認所指的原件。')
            withdrawn.add(target)
            continue
        matches = owners.get(code, [])
        resolution = confirmations.get((note, code)) if confirmations is not None else None
        confirmed = resolution and resolution['note_sha256'] == digest and any(
            item['id'] == resolution['target'] and item['sha256'] == resolution['target_sha256'] for item in matches)
        if confirmed:
            confirmation_ids.add(resolution['user_message_id'])
            if resolution['target'] in ids:
                withdrawn.add(resolution['target'])
        elif len(matches) == 1 and matches[0]['id'] in ids:
            withdrawn.add(matches[0]['id'])
        elif len(matches) > 1:
            affected = [entry['id'] for entry in matches if entry['id'] in ids]
            ambiguous.update(affected)
            if confirmations is not None and affected:
                targets = [entry['id'] for entry in matches if entry['id'] < note]
                if targets:
                    item = {'note': note, 'code': code, 'affected': affected, 'targets': targets}
                    if item not in unresolved:
                        unresolved.append(item)
        for entry in matches:
            if entry['id'] not in ids:
                code_witnesses[entry['id']] = entry
    evidence = {'revocations': notes, 'withdrawn': sorted(withdrawn), 'ambiguous': sorted(ambiguous - withdrawn),
                'code_witnesses': sorted(code_witnesses.values(), key=lambda entry: entry['id'])}
    if confirmations is not None:
        evidence['confirmation_ids'] = sorted(confirmation_ids)
        evidence['unresolved_withdrawals'] = unresolved
    return evidence


def capture(db, sid, question, *, documents=None, schema=None, before=2**63 - 1, confirmation=None, supplements=()):
    match = PREFIX.match(question)
    if match is None:
        raise ValueError(_INVALID)
    scope, _ = _scope(question[match.end():].strip()) if schema is None or schema in SCOPED_SCHEMAS else (None, None)
    if schema is None:
        schema = SCOPED_SCHEMA if scope is not None else SCHEMA
    if schema not in _SCHEMAS or (schema in SCOPED_SCHEMAS and scope is None):
        raise ValueError(_INVALID)
    body, output_format, fields = request(question, schema=schema)
    pinned = [item['id'] for item in documents] if documents is not None else None
    sources = _sources(db, sid, scope if schema in SCOPED_SCHEMAS else pinned)
    plan = {'schema': schema, 'request': question, 'body': body, 'format': output_format,
            'fields': fields, 'sources': sources}
    if schema in SCOPED_SCHEMAS:
        if pinned is not None and not set(scope).union(supplements) <= set(pinned):
            raise ValueError(_INVALID)
        if supplements:
            if schema != SCOPED_SCHEMA or set(supplements).intersection(scope):
                raise ValueError(_INVALID)
            plan['supplement_sources'] = _sources(db, sid, sorted(set(supplements)))
        if schema == SCOPED_V1:
            plan['revocations'] = _external_revocations(db, sid, sources, pinned)
        else:
            confirmations = None
            if schema in (SCOPED_V3, SCOPED_SCHEMA):
                from .document_handoff_choice import confirmed_withdrawals
                confirmations = confirmed_withdrawals(db, sid, before)
                if confirmation:
                    confirmations[confirmation['note'], confirmation['code']] = confirmation
            plan.update(_scoped_withdrawals(db, sid, sources + plan.get('supplement_sources', []), pinned, confirmations))
    return plan


def snapshots(plan):
    return plan['sources'] + plan.get('supplement_sources', []) + plan.get('revocations', [])


def catalog(plan):
    rows = [{'document_id': source['id'], 'name': source['name'], 'sha256': source['sha256'],
             'total_lines': len(source['lines'])} for source in snapshots(plan)]
    ids = {row['document_id'] for row in rows}
    rows.extend({'document_id': item['id'], 'name': item['name'], 'sha256': item['sha256'],
                 'total_lines': item['total_lines']} for item in plan.get('code_witnesses', []) if item['id'] not in ids)
    return rows


def validate_origin(db, sid, uid, plan, *, current=False):
    row = db.execute("SELECT content FROM messages WHERE id=? AND session_id=? AND role='user'", (uid, sid)).fetchone()
    if (row is None or row[0] != plan['request'] or
            capture(db, sid, row[0], documents=None if current else snapshots(plan) + plan.get('code_witnesses', []),
                    schema=plan['schema'], before=uid) != plan):
        raise ValueError(_CHANGED)


def messages(context):
    stage = context[STAGE]
    guide = {'extract': EXTRACTOR, 'locate': LOCATOR, 'ground': GROUNDED, 'review': VERIFIER}[stage['kind']]
    if stage['kind'] == 'review' and any('同一文件的其他原行' in row for row in stage['data']['逐欄選項']):
        guide += '\n同一文件的其他原行可說明業務情境或生效條件。逐筆合讀那些行，欄值仍只能從本組選項採用。'
    return [{'role': 'system', 'content': guide},
            {'role': 'user', 'content': json.dumps(stage['data'], ensure_ascii=False, separators=(',', ':'))}]


def _array(raw, *, flat_row=False):
    if not isinstance(raw, str) or not raw or len(raw) > _MAX_REPLY:
        return None
    try:
        try:
            result = strict_json(raw)
        except ValueError:
            if not flat_row:
                return None
            result = strict_json('[' + raw + ']')
    except (ValueError, RecursionError):
        return None
    if not isinstance(result, list):
        return None
    return [result] if flat_row and result and isinstance(result[0], str) else result


def _index(value, prefix):
    if type(value) is int and value > 0:
        return value
    if isinstance(value, str) and (match := re.fullmatch(prefix + r'([1-9][0-9]{0,11})', value)):
        return int(match[1])
    raise ValueError(_INVALID)


def _withdrawn(sources):
    return {m[1] for source in sources for line in source['lines'] if (m := _REVOKE.fullmatch(line.strip()))}


def _proposal(key, source, line, value, code):
    originals = source['lines']
    identifiers = _CODE.findall(originals[0])
    if (identifiers != [code] or not 1 < line <= len(originals) or not isinstance(value, str) or value == code
            or not value.strip() or len(value) > 140 or originals[line-1].count(value) != 1):
        raise ValueError(_INVALID)
    return {'key': key, 'document': source['id'], 'line': line, 'value': value, 'code': code}


def _extract(raw, fields, sources):
    rows = _array(raw, flat_row=True)
    if rows is None or len(rows) > _MAX_PROPOSALS:
        return None
    parsed = []
    try:
        for key, doc, line, value, code in rows:
            if key not in fields or not isinstance(code, str):
                return None
            try:
                source = sources[_index(doc, 'D')]
            except (ValueError, KeyError):
                matches = [s for s in sources.values() if doc == code and _CODE.findall(s['lines'][0]) == [code]]
                if len(matches) != 1:
                    return None
                source = matches[0]
            item = _proposal(key, source, _index(line, 'L'), value, code)
            if item in parsed:
                return None
            parsed.append(item)
    except (TypeError, ValueError, KeyError):
        return None
    return parsed

_INDEX_CHAR = r'[A-Za-z0-9０-９_.+−-]'
_INDEX_BOUNDARY = re.compile(_INDEX_CHAR)


def _literal_match(value):
    # A value starting with 8.60 must not match 18.60 or -8.60.
    start = rf'(?<!{_INDEX_CHAR})' if _INDEX_BOUNDARY.fullmatch(value[0]) else ''
    end = rf'(?!{_INDEX_CHAR})' if _INDEX_BOUNDARY.fullmatch(value[-1]) else ''
    return re.compile(start + re.escape(value) + end)


def _shared_literal_proposals(candidates, sources, withdrawn):
    """Include other attributable copies of the literal before selecting its source."""
    active = []
    for doc, source in sources.items():
        codes = _CODE.findall(source['lines'][0])
        if len(codes) == 1 and doc not in withdrawn and not any(
                _VOID.fullmatch(line.strip()) for line in source['lines']):
            active.append((doc, source['lines'], codes[0]))

    result = list(candidates)
    seen = {(p['key'], p['document'], p['line']) for p in candidates}
    for p in candidates:
        key, value = p['key'], p['value']
        match = _literal_match(value)
        for doc, lines, code in active:
            for number, line in enumerate(lines[1:], 2):
                identity = key, doc, number
                if identity not in seen and line.count(value) == 1 and match.search(line):
                    result.append({'key': key, 'document': doc, 'line': number, 'value': value, 'code': code})
                    seen.add(identity)
    return result


def evaluate(plan, reply, *, held=None, pending=None):
    """Run or replay the same bounded decisions with a stage response callback."""
    sources = {source['id']: source for source in plan['sources']}
    labels = dict(plan['fields'])
    if plan['schema'] in (SCOPED_V2, SCOPED_V3, SCOPED_SCHEMA):
        withdrawn, ambiguous = set(plan['withdrawn']), set(plan['ambiguous'])
    else:
        codes = _withdrawn(snapshots(plan))
        withdrawn = {doc for doc, source in sources.items() if codes.intersection(_CODE.findall(source['lines'][0]))}
        ambiguous = set()
    lines = [[doc, n, value] for doc, source in sources.items()
             for n, value in enumerate(source['lines'], 1) if value]
    exact_sources, uncertain = [], set()
    body = plan['body']

    def unresolved(proposal):
        if pending is not None and proposal['document'] in ambiguous:
            pending.add((proposal['key'], proposal['document']))
        else:
            uncertain.add(proposal['key'])

    def review(candidates):
        if candidates and plan['schema'] != SCHEMA_V1:
            expanded = _shared_literal_proposals(candidates, sources, withdrawn)
            if len(expanded) > _MAX_PROPOSALS:
                counts = {key: sum(p['key'] == key for p in expanded) for key in labels}
                original = {key: sum(p['key'] == key for p in candidates) for key in labels}
                uncertain.update(key for key in counts if counts[key] > original[key])
                candidates = [p for p in candidates if p['key'] not in uncertain]
            else:
                candidates = expanded
        retained = []
        groups = []
        eligible = []
        for p in candidates:
            source = sources[p['document']]
            if p['document'] in withdrawn or any(_VOID.fullmatch(t.strip()) for t in source['lines']):
                continue
            if held is None and p['document'] in ambiguous:
                uncertain.add(p['key'])
                continue
            text = source['lines'][p['line']-1]
            options = nearby(text, p['value'], schema=plan['schema'])
            if not options:
                unresolved(p)
                continue
            group = {'欄': labels[p['key']], '來源標題': source['lines'][0], '原句': text,
                     '選項': list(enumerate(options, 1))}
            if len(source['lines']) > 2:
                group['同一文件的其他原行'] = [[n, t] for n,t in enumerate(source['lines'], 1)
                                          if t and n not in (1, p['line'])]
            groups.append(group)
            eligible.append((p, options))
        if not groups:
            return retained
        votes = _array(reply('review', {'原請求': body, '逐欄選項': groups}))
        if (votes is None or len(votes) != len(groups) or any(
                type(v) is not int or not -1 <= v <= len(options)
                for v, (_,options) in zip(votes, eligible, strict=True))):
            for p, _ in eligible:
                unresolved(p)
            return retained
        for vote, (p, options) in zip(votes, eligible, strict=True):
            if vote > 0:
                result = {**p, 'value': options[vote-1]}
                if held is not None and p['document'] in ambiguous:
                    if result not in held:
                        held.append(result)
                elif result not in retained:
                    retained.append(result)
            elif vote == -1:
                unresolved(p)
        return retained

    def recover(key, label):
        choices = [[i,*row] for i,row in enumerate(lines, 1)]
        picks = _array(reply('locate', {'原請求': body, '目標欄': [key,label], '行選項': choices}))
        if (picks is None or len(picks) > 8 or any(type(i) is not int or not 0 < i <= len(lines) for i in picks)
                or len(set(picks)) != len(picks)):
            uncertain.add(key)
            return []
        plausible = []
        for index in picks:
            doc, line, text = lines[index-1]
            codes = _CODE.findall(sources[doc]['lines'][0])
            if len(codes) == 1 and doc not in withdrawn and line > 1:
                plausible.append((doc,line,text,codes[0]))
        if not plausible:
            return []
        values = _array(reply('ground', {'工作範圍': body, '指定欄': label,
                                       '原句': [item[2] for item in plausible]}))
        if values == []:
            return []
        if values is None or len(values) != len(plausible):
            uncertain.add(key)
            return []
        try:
            found = [_proposal(key, sources[d], line, value, code)
                     for (d,line,_,code),value in zip(plausible, values, strict=True) if value != '']
        except ValueError:
            uncertain.add(key)
            return []
        return review(found)

    wire = [[doc, '\n'.join(f'L{n}: {text}' for n,text in enumerate(source['lines'],1))]
            for doc,source in sources.items()]
    candidates = _extract(reply('extract', {'原請求': body, '只處理的欄': plan['fields'], '文件': wire}),
                          labels, sources)
    exact_sources.extend(review(candidates or []))
    pending_fields = {key for key, _ in (pending or ())}
    for key, label in plan['fields']:
        if key not in uncertain and key not in pending_fields and not any(p['key'] == key for p in exact_sources + (held or [])):
            exact_sources.extend(recover(key, label))
    return exact_sources, [key for key in labels if key in uncertain]


def output(plan, accepted, uncertain, *, requires_choice=(), field_questions=None):
    chosen, questions = [], []
    for key, label in plan['fields']:
        matches = [p for p in accepted if p['key'] == key]
        if field_questions and key in field_questions:
            questions.append(field_questions[key])
        elif key in uncertain:
            questions.append(f'請核對{label}的原句及來源。')
        elif not matches:
            questions.append(f'請補上{label}的原值與來源。')
        elif len(matches) > 1 or key in requires_choice:
            options = '、'.join(f'{p["value"]}（{p["code"]}，D{p["document"]} 第 {p["line"]} 行）' for p in matches)
            questions.append(f'{label}要採用哪一筆？{options}')
        else:
            chosen.append(matches[0])
    if questions:
        if plan.get('ambiguous') and uncertain:
            questions.insert(0, AMBIGUOUS_WITHDRAWAL)
        return '\n'.join(questions)
    if plan['format'] == 'json':
        return json.dumps({p['key']: {'value': p['value'], 'source': p['code']} for p in chosen},
                          ensure_ascii=False, separators=(',', ':'))
    stream = StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(('field','value','source'))
    writer.writerows((p['key'],p['value'],p['code']) for p in chosen)
    return stream.getvalue().removesuffix('\n')


def withdrawal_questions(plan, documents):
    return [row for row in plan.get('unresolved_withdrawals', ()) if documents.intersection(row['affected'])]


def render_withdrawal_questions(answer, questions):
    if not questions:
        return answer
    references = []
    for row in questions:
        targets = '、'.join(f'[D{target}]' for target in row['targets'])
        references.append(f'撤回紀錄 [D{row["note"]}] 的單號 {row["code"]} 指向哪一份原件？{targets}。')
    return '\n'.join(references) + '\n' + answer.removeprefix(AMBIGUOUS_WITHDRAWAL + '\n')


def produce(plan, reply):
    trace = []

    def recorded(kind, data):
        raw = reply(kind, data)
        if not isinstance(raw, str) or len(raw) > _MAX_REPLY:
            raise ValueError(_INVALID)
        trace.append([kind, raw])
        return raw

    held, pending = [], set()
    new_scope = plan['schema'] == SCOPED_SCHEMA
    accepted, uncertain = evaluate(plan, recorded, held=held, pending=pending) if new_scope else evaluate(plan, recorded)
    receipt = {
        'plan': plan, 'trace': trace, 'accepted': accepted, 'uncertain': uncertain,
    }
    if not new_scope:
        return output(plan, accepted, uncertain), receipt
    receipt.update(held=held, pending_review=[list(row) for row in sorted(pending)])
    held_fields = {row['key'] for row in held} | {key for key, _ in pending}
    documents = {row['document'] for row in held} | {doc for _, doc in pending}
    # Only advertise withdrawal ambiguity that actually affected a proposed field.
    shown = {**plan, 'ambiguous': sorted(documents)}
    answer = output(shown, accepted, set(uncertain) | held_fields)
    return render_withdrawal_questions(answer, withdrawal_questions(plan, documents)), receipt


def validate(receipt, answer, question):
    try:
        plan = receipt['plan']
        if (plan['schema'] not in _SCHEMAS or plan['request'] != question
                or request(question, schema=plan['schema']) != (plan['body'], plan['format'], plan['fields'])
                or len(receipt['trace']) > 14):
            raise ValueError(_INVALID)
        trace = iter(receipt['trace'])

        def replay(kind, _):
            saved_kind, answer = next(trace)
            if saved_kind != kind:
                raise ValueError(_INVALID)
            return answer

        expected, recomputed = produce(plan, replay)
        if next(trace, None) is not None or recomputed != receipt or expected != answer:
            raise ValueError(_INVALID)
        return receipt
    except (TypeError, KeyError, AttributeError, IndexError, StopIteration, RecursionError):
        raise ValueError(_INVALID) from None


def validate_saved(db, mid, context):
    from .answer_runs import ORIGIN_FIELD, USAGE_FIELD, checked_token_usage
    row = db.execute('''SELECT a.content, a.session_id, r.context_json, q.id, q.content
        FROM messages a JOIN answer_runs r ON r.answer_message_id=a.id AND r.session_id=a.session_id
        JOIN messages q ON q.id=r.user_message_id AND q.session_id=a.session_id
        WHERE a.id=? AND a.role='assistant' AND q.role='user' AND r.status='succeeded' LIMIT 2''', (mid,)).fetchall()
    if len(row) != 1:
        raise ValueError(_INVALID)
    answer, sid, raw_initial, uid, question = row[0]
    receipt = validate(context.get(FIELD), answer, question)
    initial = strict_json(raw_initial)
    usage = checked_token_usage(context.get(USAGE_FIELD))
    if (not uid < mid or initial.get(FIELD) != receipt['plan'] or initial.get('context_scope') != MODE
            or initial.get('engine_selection') != context.get('engine_selection')
            or initial.get('current_request') != question or context.get('current_request') != question
            or context.get(ORIGIN_FIELD) != 'model'
            or (USAGE_FIELD in context and (usage is None or usage['model_calls'] != len(receipt['trace'])))):
        raise ValueError(_INVALID)
    validate_origin(db, sid, uid, receipt['plan'])
