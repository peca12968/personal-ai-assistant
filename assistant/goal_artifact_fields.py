"""Attribute a corrected value to the exact cited cell in a saved CSV."""

import re
from fractions import Fraction

from . import document_units, goal_guidance_sources, source_decision
from .tasks import parse_csv


_IDENTITY = {'設備', '品項', '項目', '場次', '方案', '物品', '名稱', '區域'}
_MASS_UNITS = {unit: scale for unit, (dimension, scale) in document_units.SCALES.items() if dimension == 'mass'}
_MASS = '|'.join(re.escape(unit) for unit in sorted(_MASS_UNITS, key=lambda item: (-len(item), item)))
_WEIGHT = re.compile(rf'(?P<scope>每件|單件|每份|每袋|每箱|總|合計)?(?P<unit>重量|{_MASS})')
_WEIGHT_SOURCE = re.compile(
    rf'(?P<scope>每件|單件|每份|每袋|每箱|總|合計)?(?:重量)?\s*[:：為]?\s*'
    rf'(?P<number>[0-9]{{1,20}}(?:\.[0-9]{{1,12}})?)\s*(?P<unit>{_MASS})'
)
_NUMBER = r'(?:[0-9]{1,20}(?:\.[0-9]{1,12})?)'
_VALUE = re.compile(rf'(?P<number>{_NUMBER})\s*(?P<unit>{_MASS}|件|元)?')
_OTHER_SOURCE = re.compile(rf'(?P<label>件數|單價)?\s*[:：為]?\s*(?P<number>{_NUMBER})\s*(?P<unit>件|元)')
_ASSIGNMENT = re.compile(
    r'^(?:(?:請\s*)?正式更正\s*)?「(?P<entity>[^「」\r\n]{1,100})」\s*的\s*'
    r'「(?P<field>[^「」\r\n]{1,60})」\s*(?:(?P<verb>正式改(?:為|成)|正式更正為)|(?:為|是|[:：]))\s*'
    r'(?P<value>[^，,]+?)(?:[，,]\s*(?:件數|其餘資料|其他欄值)(?:不變|維持原值))?$'
)
_CITATION = re.compile(r'\[D([1-9][0-9]{0,10}):L([1-9][0-9]{0,10})\]')
_SCOPED_ASSIGNMENT = re.compile(rf'(?P<lead>(?:請\s*)?正式更正)\s*(?P<origin>{_CITATION.pattern})\s*的\s*(?P<body>「.+)')
_BASE = {('mass', '每件'): '每件重量', ('mass', '每份'): '每份重量',
         ('mass', '每袋'): '每袋重量', ('mass', '每箱'): '每箱重量',
         ('mass', '總'): '總重量', ('mass', ''): '重量',
         ('count', ''): '件數', ('price', ''): '單價'}


def _scope(scope):
    return {'單件': '每件', '合計': '總'}.get(scope or '', scope or '')


def _field(label):
    if match := _WEIGHT.fullmatch(label):
        return ('mass', _scope(match['scope'])), match['unit'] if match['unit'] != '重量' else None
    return {'件數': (('count', ''), '件'), '單價': (('price', ''), '元')}.get(label, (None, None))


def _value(text, kind, default_unit):
    if not (literal := _VALUE.fullmatch(text.strip())):
        return None
    unit = literal['unit'] or default_unit
    if kind == 'mass':
        return Fraction(literal['number']) * _MASS_UNITS[unit] if unit in _MASS_UNITS else None
    if (kind, unit) in (('count', '件'), ('price', '元')):
        return Fraction(literal['number'])
    return None


def _assignments(note, *, scoped):
    clauses = goal_guidance_sources.standalone_clauses(note['content'])
    for _, clause, inquiry in clauses:
        scope = _SCOPED_ASSIGNMENT.fullmatch(clause) if scoped and not inquiry else None
        candidate = f'{scope["lead"]} {scope["body"]}' if scope else clause
        match = _ASSIGNMENT.fullmatch(candidate) if not inquiry else None
        if not match or not (re.match(r'^(?:請\s*)?正式更正', clause) or match['verb']):
            continue
        named, default_unit = _field(match['field'].strip())
        if named is None or (value := _value(match['value'], named[0], default_unit)) is None:
            continue
        origin = scope['origin'] if scope else None
        correction = {
            'entity': match['entity'], 'field': _BASE[named], 'value': str(value),
            'new_text': match['value'].strip(), 'quote': clause, 'citation': note['citation'],
            'source_sha256': note['sha256'], 'steps_seen': note['steps_seen'],
        }
        if origin:
            correction['scope_citation'] = origin
        yield (match['entity'], named, origin), correction


def _latest(notes, *, scoped):
    results = {}
    for note in notes:
        current = {}
        for key, correction in _assignments(note, scoped=scoped):
            current.setdefault(key, []).append(correction)
        for key, choices in current.items():
            # Conflicting values in the same user correction need interpretation.
            if len({item['value'] for item in choices}) == 1:
                results[key] = choices[-1]
    return results


def scoped_assignments(content):
    if not isinstance(content, str):
        return []
    return [(key, row['value']) for key, row in _assignments(
        {'content': content, 'citation': '', 'sha256': '', 'steps_seen': 0}, scoped=True) if key[2] is not None]


def validate_targets(db, sid, sources, assignments):
    index = {item['document_id']: item['sha256'] for item in sources}
    provided = {}
    for (entity, field, origin), new in assignments:
        did, line = map(int, _CITATION.fullmatch(origin).groups())
        doc = db.execute('SELECT sha256,content FROM documents WHERE session_id=? AND id=?', (sid, did)).fetchone()
        lines = doc[1].splitlines() if doc and doc[0] == index.get(did) else []
        if not 1 <= line <= len(lines) or _source_value(lines[line - 1], entity, field) is None:
            raise ValueError(f'{origin} 找不到所指定品項與欄位的原值，請核對選用的文件行。')
        key = entity, field, origin
        if provided.setdefault(key, new) != new:
            raise ValueError(f'{origin} 同一欄位有兩個更正值，請確認要採用哪一個。')


def _for_source(index, origin):
    selected = {}
    for (entity, field, scope), note in index.items():
        if scope is not None and scope != origin:
            continue
        key = entity, field
        chosen = selected.get(key)
        if chosen and _priority(chosen) > _priority(note):
            continue
        selected[key] = note
    return selected


def _priority(note):
    return int(note['citation'][4:-1]), bool(note.get('scope_citation'))


def _source_value(line, entity, field):
    title, *parts = [part.strip() for part in re.split(r'[｜|\t]', line)]
    if title != entity:
        return None
    values = []
    for part in parts:
        if field[0] == 'mass' and (weight := _WEIGHT_SOURCE.fullmatch(part)):
            if _scope(weight['scope']) == field[1]:
                values.append(Fraction(weight['number']) * _MASS_UNITS[weight['unit']])
        elif field[0] != 'mass' and (match := _OTHER_SOURCE.fullmatch(part)):
            if field[0] == 'count' and match['unit'] == '件' and match['label'] in (None, '件數'):
                values.append(Fraction(match['number']))
            elif field[0] == 'price' and match['unit'] == '元' and match['label'] == '單價':
                values.append(Fraction(match['number']))
    return values[0] if len(values) == 1 else None


def _csv_cells(content, edits):
    headers, rows = parse_csv(content.removeprefix('\ufeff'))
    ids = [index for index, column in enumerate(headers) if column in _IDENTITY]
    if not ids:
        return
    fields = [_field(header) for header in headers]
    for row in rows:
        for key, correction in edits.items():
            entity, scope = key
            columns = [index for index, (field, _) in enumerate(fields) if field == scope]
            if len(columns) == 1 and correction and sum(row[index].strip() == entity for index in ids) == 1:
                index = columns[0]
                yield key, headers[index], row, _value(row[index], scope[0], fields[index][1]), correction, row[index]


def _cited_lines(row, write_step, steps, sources):
    matches = {tuple(map(int, found.groups())) for cell in row for found in _CITATION.finditer(cell)}
    validated = ({row['citation'] for row in write_step['observation'].get('citation_checks', ())
                  if row.get('range_valid') is True} if write_step else None)
    wanted = [{'document_id': did, 'start_line': line, 'end_line': line}
              for did, line in sorted(matches) if validated is None or f'[D{did}:L{line}]' in validated]
    if not wanted:
        return []
    _, found = source_decision.gather_lines(wanted, steps, sources)
    return [{'citation': f'[D{doc}:L{line}]', 'read_step': step, 'source_sha256': digest, 'line': text}
            for (doc, line), (step, digest, text) in found.items()]


def _previous_value(row, value, correction, step):
    if not correction or correction['value'] != str(value):
        return None
    if not any(correction['citation'] in cell for cell in row) or not any(
            source['citation'] == correction['citation'] and source['sha256'] == correction['source_sha256']
            for source in step['observation'].get('guidance_citations', ())):
        return None
    return {key: correction[key] for key in ('citation', 'source_sha256', 'quote')}


def provenance(goal, writes, *, scoped=True):
    notes = goal.get('guidance_sources', ())
    latest = _latest(notes, scoped=scoped)
    if not latest:
        return {}
    result = {}
    for key, step in writes.items():
        action = step['action']['args']
        if not action['filename'].lower().endswith('.csv'):
            continue
        sequence = step['sequence']
        current = {key: correction for key, correction in latest.items()
                   if correction and correction['steps_seen'] >= sequence}
        if not current:
            continue
        prior = _latest((note for note in notes if note['steps_seen'] < sequence), scoped=scoped)
        keys = {(entity, field): True for entity, field, _ in current}
        for scope, column, row, value, _, _ in _csv_cells(action['content'], keys):
            if value is None:
                continue
            applicable = [(source, original) for source in _cited_lines(row, step, goal['steps'][:sequence - 1], goal['sources'])
                          if (original := _source_value(source['line'], *scope)) is not None]
            if len(applicable) > 1 and any(key[:2] == scope and key[2] for key in current):
                continue  # The row cannot be tied to a single corrected version.
            origin = applicable[0][0]['citation'] if len(applicable) == 1 else None
            correction = _for_source(current, origin).get(scope)
            if not correction or str(value) == correction['value']:
                continue
            proof = [source for source, original in applicable if original == value]
            if len({original for _, original in applicable}) > 1:
                proof = []
            if not proof and (earlier := _previous_value(row, value, _for_source(prior, origin).get(scope), step)):
                proof = [earlier]
            if origin and correction.get('scope_citation') and applicable[0][0] not in proof:
                proof = [applicable[0][0], *proof] if proof else []
            if proof:
                result.setdefault(key, []).append({**correction, 'csv_column': column,
                                                    'previous_value': str(value), 'previous_sources': proof})
    return result


def has_wrong_current_value(content, records):
    corrections = {(row['entity'], _field(row['field'])[0]): row for row in records}
    return any(str(value) != correction['value']
               or any(not any(citation in cell for cell in row) for citation in correction.get('required_corrections', ()))
               for _, _, row, value, correction, _ in _csv_cells(content, corrections))


def verify_documents(revisions, documents):
    for revision in revisions:
        for source in revision['previous_sources']:
            match = _CITATION.fullmatch(source['citation'])
            if not match:
                continue
            document_id, line = map(int, match.groups())
            document = documents.get(document_id)
            if document and source['source_sha256'] == document['sha256']:
                lines = document['content'].splitlines()
                if not 1 <= line <= len(lines) or lines[line - 1] != source['line']:
                    raise ValueError('更正檔案的核對原行與已保存的文件不符。')
