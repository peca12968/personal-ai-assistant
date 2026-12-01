"""Verify table identifiers when the saved confirmation states a literal value."""

import re

from scripts.daily_identifiers import CODE, QUOTED
from .goal_chat_fields import label_key
from .goal_draft_rows import _CITATION


FIELD = 'confirmed_table_values_v1'
_IDENTIFIER = r'(?:序號|編號|型號|代碼|代號)'
_VALUE = re.compile(_IDENTIFIER)
_SUBJECT = r'(?P<subject>[\u3400-\u9fffA-Za-z0-9]+(?:[ _-][\u3400-\u9fffA-Za-z0-9]+)*)'
_SCOPES = (
    re.compile(rf'(?:請問\s*)?{_SUBJECT}的(?P<field>[\u3400-\u9fff]{{0,10}}?{_IDENTIFIER})'
               r'(?:應登記什麼|要記哪個|是什麼|是多少|為何)?[？?]'),
    re.compile(rf'(?:請問\s*)?{_SUBJECT}(?:使用|要用)哪個(?P<field>{_IDENTIFIER})[？?]'),
)
_SHORT = re.compile(r'^.{1,14}?(?:樣方|支流|課|棚|站|區|班|隊|點|櫃)')
_CODE = re.compile(rf'(?<![A-Za-z0-9_:\-]){CODE}(?![A-Za-z0-9_:\-])')
_PENDING = re.compile(r'待(?:重新)?(?:確認|核對|核定)|尚未(?:確認|核定)|未確認|已撤回|\bpending\b', re.I)


class Mismatch(ValueError):
    code = 'confirmed_source_table_value'


def _binding(question):
    for pattern in _SCOPES:
        if match := pattern.fullmatch(question.strip()):
            return match['subject'], match['field']
    return None


def _confirmed_code(answer, subject, field):
    label = rf'(?:{re.escape(subject)}的?)?'
    carrier = rf'(?:{label}(?:(?:正式|已確認)?(?:登記|使用|改為)|(?:正式)?(?:{re.escape(field)}|{_IDENTIFIER})(?:是|為|[：:])?)\s*)?'
    match = re.fullmatch(rf'{carrier}[「『`]?({CODE})[」』`]?[。.]?', answer.strip())
    if match and len(match[1]) <= 64 and any(char.isdigit() for char in match[1]):
        return match[1]
    return None


def scope_questions(plan):
    if followup := plan.get('followup'):
        return followup['scopes']
    return [entry[2] for entry in plan['corrections']]


def _names(plan, bind):
    return {label_key(binding[0]) for question in scope_questions(plan) if (binding := bind(question))}


def _label(subject, cell, names):
    label = label_key(cell.strip().strip('`*_「」『』'))
    target = label_key(subject)
    if label in names:
        return label == target
    return len(label) >= 2 and {name for name in names if name.startswith(label)} == {target}


def capture(plan, *, task=None):
    """Only bind a literal field when the original work actually named that subject."""
    return _capture(plan, _binding, _VALUE, _confirmed_code, task=task)


def _capture(plan, bind, fields, literal, *, task=None):
    lineage = plan.get('followup', {})
    if lineage:
        original = QUOTED.sub('■', lineage['root_request'])
    else:
        scopes = [binding for question in scope_questions(plan) if (binding := bind(question))]
        labels = {label_key(part) for binding in scopes for part in binding}
        original = QUOTED.sub(lambda match: match[0][1:-1] if label_key(match[0][1:-1]) in labels else '■', task or '')
    if not fields.search(original):
        return []
    original = label_key(original)
    names = _names(plan, bind)

    def requested(subject):
        key = label_key(subject)
        task = original
        for other in sorted(names, key=len, reverse=True):
            if other != key and key in other:
                task = task.replace(other, '■')
        if key in task:
            return True
        short = _SHORT.match(key)
        return bool(short and short[0] in task and _label(subject, short[0], names))

    facts = []
    for _, _, question, answer in plan['corrections']:
        if (binding := bind(question)) is not None:
            subject, field = binding
            if (requested(subject) and (lineage or label_key(field) in original)
                    and (value := literal(answer, subject, field)) is not None):
                facts.append([subject, field, value])
    for question, _ in lineage.get('unavailable', ()):
        if (binding := bind(question)) is not None and requested(binding[0]):
            facts.append([*binding, None])
    return facts


def _codes(text, allow_numeric):
    return {code for code in _CODE.findall(_CITATION.sub('', text))
            if any(char.isdigit() for char in code)
            and (any(char.isalpha() for char in code) or (allow_numeric and code.isdigit()))}


def _code_matches(value, expected, heading):
    if expected is None:
        return _PENDING.search(value) is not None and not _codes(value, bool(heading))
    return not _PENDING.search(value) and _codes(value, expected.isdigit()) == {expected}


def _mismatches(header, rows, facts, names, fields, matches, header_key):
    value_columns = [i for i, cell in enumerate(header) if fields.search(cell)]
    for subject, field, expected in facts:
        candidates = [(i, row) for row in rows for i, cell in enumerate(row)
                      if i not in value_columns and _label(subject, cell, names)]
        if len(candidates) != 1:
            yield subject
            continue
        index, row = candidates[0]
        matching = [i for i in value_columns if header_key(header[i]) == label_key(field)]
        columns = matching or value_columns
        if len(columns) > 1 or index in columns:
            yield subject
            continue
        value = row[columns[0]] if columns else ' '.join(cell for i, cell in enumerate(row) if i != index)
        if not matches(value, expected, header[columns[0]] if columns else ''):
            yield subject


def validate(plan, facts, header, rows):
    mismatches = _validate_layout(plan, facts, header, rows, _binding, _VALUE, _code_matches,
                                  lambda heading: label_key(heading.strip('`*_')))
    if mismatches:
        subjects = '、'.join(dict.fromkeys(mismatches))
        raise Mismatch(f'表格的確認代碼或待確認狀態與來源不符（{subjects}）。可按重試。')


def _validate_layout(plan, facts, header, rows, bind, fields, matches, header_key):
    names = _names(plan, bind)
    mismatches = list(_mismatches(header, rows, facts, names, fields, matches, header_key))
    if not mismatches:
        return []
    alternate, *entries = zip(header, *rows, strict=True)
    transposed = list(_mismatches(alternate, entries, facts, names, fields, matches, header_key))
    return min((mismatches, transposed), key=len)
