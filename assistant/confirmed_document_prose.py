"""Render exact named quantities from the selected source document rows."""

from decimal import Decimal, localcontext
from fractions import Fraction
import re

from . import confirmed_document_table_values as source_values, confirmed_table_quantities as quantities
from .goal_chat_fields import label_key


FIELD = 'confirmed_document_prose_v1'
_ACTION = re.compile(r'(?:(?:請|麻煩)\s*)?(?:(?:分別|逐一)\s*)?(?:回答|列出|核對|查出|提供)\s*')
_CURRENT = re.compile(r'(?:目前|現在|當前|各自)\s*$')
_HOW_MANY = re.compile(r'\s*(?:(?:是|有|為)多少|多少)\s*$')
_JOIN = re.compile(r'\s*(?:以及|與|和|跟|及|、|，|,)\s*')
_QUOTED_NAME = re.compile(r'「([^「」『』\[\]<>\r\n]{2,80})」|『([^「」『』\[\]<>\r\n]{2,80})』')
_IMPLICIT_PREFIX = re.compile(r'^(?:那(?:麼)?\s*)?(?:請問\s*)?')
_QUANTITY_HEADING = re.compile(rf'[\u3400-\u9fff]{{0,24}}(?:{quantities._CURRENT_SYNTAX.fields.pattern})')


def _requested_names(text, names, *, allow_unlisted=False):
    literals = {form: name for name in names for form in (name, f'「{name}」', f'『{name}』')}
    ordered = sorted(literals, key=lambda value: (-len(value), value))
    result = []
    remaining = text.strip()
    while remaining:
        matched = next((form for form in ordered if remaining.startswith(form)), None)
        if matched:
            name = literals[matched]
        elif allow_unlisted and (explicit := _QUOTED_NAME.match(remaining)):
            matched = explicit[0]
            name = (explicit[1] or explicit[2]).strip()
            if len(name) < 2:
                return []
        else:
            return []
        if name in result:
            return []
        result.append(name)
        remaining = remaining[len(matched):].lstrip()
        if not remaining:
            return result
        separator = _JOIN.match(remaining)
        if separator is None or separator.end() == len(remaining):
            return []
        remaining = remaining[separator.end():]
    return []


def _evidence_by_name(plan, task, field, *, include_empty=False):
    return {subject: sources for (subject, column), sources in source_values.evidence(
        plan, task, include_empty=include_empty).items() if column == field}


def _group_values(sources):
    groups = {}
    for citation, value in sources:
        if value is not None:
            _, refs = groups.setdefault(quantities.equivalent_key(value), [value, []])
            if citation not in refs:
                refs.append(citation)
    return list(groups.values())


def _rows_with_missing(names, field, by_name):
    rows = []
    for name in names:
        sources = by_name.get(name, ())
        unresolved = list(dict.fromkeys(citation for citation, value in sources if value is None))
        rows.append([name, field, _group_values(sources), unresolved])
    return {'version': 2, 'rows': rows}


def capture_candidates(plan, names, field):
    task = '核對' + '、'.join(f'「{name}」' for name in names) + f'的{field}'
    return _rows_with_missing(names, field, _evidence_by_name(plan, task, field, include_empty=True))


def unavailable_candidates(plan, names, field):
    task = '、'.join(f'「{name}」' for name in names) + f'的{field}'
    by_name = _evidence_by_name(plan, task, field, include_empty=True)
    rows = []
    for name in names:
        sources = by_name.get(name, ())
        if any(value is not None for _, value in sources):
            return None
        citations = list(dict.fromkeys(citation for citation, _ in sources))
        rows.append([name, field, [], citations])
    return {'version': 4, 'rows': rows}


def requested_quantity(task):
    if not source_values.compares_raw_values(task):
        return None
    text = task.strip().rstrip('。.!！?？')
    action = _ACTION.match(text)
    if action is None:
        return None
    named, separator, field_text = text[action.end():].rpartition('的')
    if not separator or not named or not field_text:
        return None
    field = label_key(_HOW_MANY.sub('', field_text).strip().strip('「」『』'))
    return _CURRENT.sub('', named.rstrip()), field


def implicit_field(task):
    if not source_values.compares_raw_values(task):
        return None
    text = _IMPLICIT_PREFIX.sub('', task.strip().rstrip('。.!！?？'), count=1)
    action = _ACTION.match(text)
    if action:
        text = text[action.end():]
    question = _HOW_MANY.search(text)
    if not action and not question and not text.endswith('呢'):
        return None
    field = label_key(_HOW_MANY.sub('', text.removesuffix('呢')).strip().strip('「」『』'))
    return field if '的' not in field and _QUANTITY_HEADING.fullmatch(field) else None


def capture(plan, task):
    if (request := requested_quantity(task)) is None:
        return None
    selection, field = request
    by_name = _evidence_by_name(plan, task, field)
    names = _requested_names(selection, by_name)
    if names and all(value is not None for name in names for _, value in by_name[name]):
        return {'version': 1, 'rows': [[name, field, _group_values(by_name[name])] for name in names]}
    by_name = _evidence_by_name(plan, task, field, include_empty=True)
    names = _requested_names(selection, by_name, allow_unlisted=True)
    if not names or not any(value is not None for name in names for _, value in by_name.get(name, ())):
        return None
    return _rows_with_missing(names, field, by_name)


def _display(value, citations):
    amount, unit = value
    ratio = Fraction(amount)
    with localcontext() as decimal_context:
        decimal_context.prec = 28
        numeral = format(Decimal(ratio.numerator) / Decimal(ratio.denominator), 'f')
    return f'{numeral} {unit} ' + ' '.join(citations)


def output(receipt):
    if receipt['version'] == 3:
        names = '、'.join(f'「{name}」' for name in receipt['candidates'])
        return f'要核對哪個對象的{receipt["field"]}？候選為{names}。請回覆「核對對象：名稱」。'
    lines = []
    for subject, field, groups, *missing in receipt['rows']:
        claims = [_display(value, citations) for value, citations in groups]
        unresolved = missing[0] if missing else []
        if not claims or unresolved:
            line = f'{subject}的{field}待確認。'
            if claims:
                line += '可核對的記載為 ' + '、'.join(claims) + '。'
            line += '指定文件行未能確認確切數值'
            if unresolved:
                line += ' ' + ' '.join(unresolved)
            lines.append(line + '。')
        elif len(claims) == 1:
            lines.append(f'{subject}的{field}為 {claims[0]}。')
        else:
            lines.append(f'{subject}的{field}待確認。文件分別記載 ' + '、'.join(claims) + '。')
    return '\n'.join(lines)
