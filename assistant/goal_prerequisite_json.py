"""Build a requested approval JSON from the verified current rows."""
import hashlib
import json
import re

from . import artifacts, goal_document_prerequisites as approvals, goal_draft_gates
from . import goal_guidance_sources, goal_prerequisite_layout, goal_reply_sources, goal_required_reads


LEGACY_MARK = 'document_prerequisite_json_v1'
WORDING_MARK = 'document_prerequisite_json_v2'
MARK = 'document_prerequisite_json_v3'
MARKERS = {LEGACY_MARK, WORDING_MARK, MARK}
_FORMAT = '輸出緊湊的一行，無結尾換行'
_ORIGINAL = re.compile(r'\[D([1-9][0-9]*):L([1-9][0-9]*)\]')
_COUNTS = dict(zip('一二三四五六七八九兩123456789', (*range(1, 10), 2, *range(1, 10)), strict=True))
_TARGET = goal_draft_gates._QUOTED
_SCHEMA = re.compile(
    rf'^JSON\s*只含(?:(?P<count>[一二兩三四五六七八九1-9])個)?欄位'
    rf'(?P<fields>{_TARGET}(?:{goal_draft_gates._JOIN}{_TARGET})*)'
    r'，(?:依序)?用完整名稱當鍵，欄內(?:依序)?使用「(?P<first>值|來源)」與「(?P<second>值|來源)」$')
_FIELD_LIST = re.compile(
    rf'^JSON\s*(?:只含|只列|只保留)\s*(?:(?P<count>[一二兩三四五六七八九1-9])\s*個\s*)?欄位\s*[：:]?\s*'
    rf'(?P<fields>{_TARGET}(?:{goal_draft_gates._JOIN}{_TARGET})*)$')
_KEY = re.compile(r'^(?:依序)?(?:用完整名稱當鍵|以完整欄位名稱為鍵|外層鍵使用完整欄位名稱)$')
_PAIR = re.compile(r'^(?:欄內|每欄|每項)(?:依序)?(?:使用|填入)「(?P<first>值|來源)」與「(?P<second>值|來源)」$')
_ORDER = re.compile(r'^(?:欄內|每欄|每項)先(?:放|填)「(?P<first>值|來源)」[，,]?(?:再|後)(?:放|填)「(?P<second>值|來源)」$')
_LITERAL_KEY = r'[^「」\x00-\x1f]{1,80}'
_ROLE = {'原值': '值', '值': '值', '直接引用': '來源', '直接來源': '來源', '來源': '來源'}
_MEMBER_ROLE = '|'.join(_ROLE)
_PUT = r'(?:放|填|存|記錄)'
_MEMBER_MAPPING = re.compile(
    rf'(?:欄內|每欄|每項)(?:先(?:用|以)|(?:依序)?使用)'
    rf'「(?P<first>{_LITERAL_KEY})」{_PUT}(?P<first_role>{_MEMBER_ROLE})'
    rf'(?:[，,]?(?:再|後)(?:用|以)|與)「(?P<second>{_LITERAL_KEY})」{_PUT}(?P<second_role>{_MEMBER_ROLE})')
_NEXT_COMPONENT = re.compile(r'\s*(?:(?:依序)?(?:用|以|外層鍵)|欄內|每欄|每項)')
_COMPACT = {'使用單行緊湊 JSON', '輸出為單行緊湊 JSON', '以緊湊 JSON 輸出成一行'}
_WITHOUT_NEWLINE = {'檔尾不要換行', '檔尾不加換行', '最後不要換行'}
_FULL_FORMATS = {f'{compact}，{ending}' for compact in _COMPACT for ending in _WITHOUT_NEWLINE}


def _notes_match(goal):
    parts = [(row['notes_start'], goal_guidance_sources.note(row['content'], row['steps_seen'], row['recorded_at']))
             for row in goal.get('guidance_sources', ())]
    parts.extend((row['notes_start'], goal_reply_sources.note(row['question'], row['answer']))
                 for row in goal.get('reply_sources', ()))
    offset = 0
    for start, text in sorted(parts):
        if start != offset or not goal['notes'].startswith(text, start):
            return False
        offset += len(text)
    return offset == len(goal['notes'])


def _fields(match):
    fields = tuple(goal_draft_gates.quoted_fields(match['fields']))
    if (not fields or len(fields) != len(set(fields)) or any(not field.subject for field in fields)
            or match['count'] and _COUNTS[match['count']] != len(fields)):
        return None
    return fields


def _layout_parts(clause, version):
    variants = version != LEGACY_MARK
    if match := _SCHEMA.fullmatch(clause):
        return {'fields': _fields(match), 'key': True, 'members': tuple((match[name], match[name]) for name in ('first', 'second'))}
    if clause == _FORMAT or variants and clause in _FULL_FORMATS:
        return {'compact': True, 'no_newline': True}
    if not variants:
        return None
    if clause in _COMPACT:
        return {'compact': True}
    if clause in _WITHOUT_NEWLINE:
        return {'no_newline': True}
    parts = {}
    for _, fragment, inquiry in goal_guidance_sources.standalone_clauses(clause, comma_before=_NEXT_COMPONENT):
        if inquiry:
            return None
        if match := _FIELD_LIST.fullmatch(fragment):
            key, value = 'fields', _fields(match)
        elif _KEY.fullmatch(fragment):
            key, value = 'key', True
        elif match := _PAIR.fullmatch(fragment) or _ORDER.fullmatch(fragment):
            key, value = 'members', tuple((match[name], match[name]) for name in ('first', 'second'))
        elif version == MARK and (match := _MEMBER_MAPPING.fullmatch(fragment)):
            key, value = 'members', tuple((match[name], _ROLE[match[name + '_role']]) for name in ('first', 'second'))
        else:
            return None
        if key in parts:
            return None
        parts[key] = value
    return parts or None


def _schema(goal, manifest, version):
    clauses = goal_guidance_sources.standalone_clauses(goal['objective'], comma_before=approvals._HOLD_WRITES)
    sources, layout = 0, {}
    for _, clause, inquiry in clauses:
        if inquiry:
            return None
        if approvals._CHECK_SOURCES.fullmatch(clause):
            sources += 1
        elif parts := _layout_parts(clause, version):
            if layout.keys() & parts.keys():
                return None
            layout.update(parts)
        elif not (clause in (manifest['events'][0]['quote'], '所有欄位核定後再寫檔')
                  or approvals._HOLD_WRITES.fullmatch(clause) or goal_draft_gates._RULE.fullmatch(clause)):
            return None
    if sources != 1 or layout.keys() != {'fields', 'key', 'members', 'compact', 'no_newline'} or not layout['fields']:
        return None
    names, roles = zip(*layout['members'], strict=True)
    if len(set(names)) == 2 and all(name.strip() for name in names) and set(roles) == {'值', '來源'}:
        return layout['fields'], layout['members']


def prepare(goal, prerequisites, manifest, documents, *, version=MARK):
    if (not prerequisites or prerequisites['missing'] or prerequisites.get('scope_pending')
            or prerequisites.get('scope_read') or prerequisites.get('alternatives') or not manifest
            or not manifest['exclusive'] or len(manifest['filenames']) != 1
            or not manifest['filenames'][0].casefold().endswith('.json')
            or any(row['operation'] != 'rename' for row in manifest['events'][1:])):
        return None
    schema = _schema(goal, manifest, version)
    if not schema or not _notes_match(goal):
        return None
    fields, members = schema
    ranges = approvals.named_source_ranges(goal['objective'], documents)
    if (not ranges or goal_required_reads.progress(goal, documents, required=ranges)
            or not goal_prerequisite_layout.updates_fit(goal, prerequisites, manifest, bound_codes=True)):
        return None
    confirmed = {row['field']: row for row in prerequisites['confirmed']}
    if any(field.label not in confirmed for field in fields):
        return None
    rows = [confirmed[field.label] for field in fields]
    for row in rows:
        if match := _ORIGINAL.fullmatch(row['citation']):
            did, line = map(int, match.groups())
            if not any(did == source and first <= line <= last for source, first, last in ranges):
                return None
    data = {}
    for row in rows:
        slots = {'值': row['value'], '來源': row['citation']}
        data[row['field']] = {name: slots[role] for name, role in members}
    content = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    if len(content) > artifacts.MAX_CHARS:
        return None
    name, = manifest['filenames']
    digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
    writes = [step for step in goal['steps'] if step['action']['tool'] == 'write_artifact'
              and step['action']['args']['filename'].casefold() == name.casefold()]
    if not writes:
        action = {'tool': 'write_artifact', 'args': {'filename': name, 'content': content},
                  'note': '按已核定欄位、來源及指定順序組成 JSON。'}
    elif (len(writes) == 1 and writes[0]['action']['args'] == {'filename': name, 'content': content}
          and writes[0]['observation'].get('artifact', {}).get('sha256') == digest):
        action = {'tool': 'deliver', 'args': {'filenames': [name], 'report': f'已核對並交付「{name}」。'},
                  'note': '交付已按原值與引用核對的 JSON。'}
    else:
        return None
    proof = {'filename': name, 'sha256': digest, 'members': [member for member, _ in members], 'fields': rows}
    if version == MARK:
        proof['member_roles'] = [role for _, role in members]
    return action, proof, content


def verify(db, gid, before, step, prerequisites, manifest, documents):
    observed = step['observation']
    markers = MARKERS & observed.keys()
    if len(markers) != 1:
        raise ValueError('保存的核定 JSON 格式版本不符。')
    marker, = markers
    checked = prepare(before, prerequisites, manifest, documents, version=marker)
    if checked and checked[:2] == (step['action'], observed[marker]):
        action, proof, content = checked
        identity = {'name': proof['filename'], 'sha256': proof['sha256']}
        if action['tool'] == 'write_artifact' and identity.items() <= observed.get('artifact', {}).items():
            return
        if action['tool'] == 'deliver' and any(identity.items() <= item.items() for item in observed.get('artifacts', ())):
            stored = db.execute('SELECT content,sha256 FROM autonomous_artifacts WHERE goal_id=? AND name=?',
                                (gid, proof['filename'])).fetchone()
            if stored and tuple(stored) == (content, proof['sha256']):
                return
    raise ValueError('保存的核定 JSON 與指定欄位、原值、引用或交付檔案不符。')
