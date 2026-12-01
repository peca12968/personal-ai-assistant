"""Check exact, directly confirmed quantities in scoped tables."""

from fractions import Fraction
from functools import partial
import re
from typing import NamedTuple
import unicodedata

from scripts.daily_counts import COUNT, UNITS, number
from . import confirmed_table_values, document_units
from .goal_chat_fields import label_key
from .goal_draft_rows import _CITATION


LEGACY_FIELD = 'confirmed_table_quantities_v1'
PREVIOUS_FIELD = 'confirmed_table_quantities_v2'
FIELD = 'confirmed_table_quantities_v3'
FIELDS = (LEGACY_FIELD, PREVIOUS_FIELD, FIELD)
_KINDS = (
    ('count', r'數量|樣本數|份數|件數|張數|箱數|總數|個數|瓶數|人數'),
    ('mass', r'重量|質量|總重|淨重'),
    ('length', r'長度|寬度|高度|厚度|深度|距離'),
    ('volume', r'容量|體積|用量'),
    ('duration', r'時長|耗時|工時|用時'),
    ('money', r'金額|費用|價格|單價|成本'),
)
_PRIOR_COUNTS = frozenset(UNITS + '份人片台套雙袋')
_COUNTS = _PRIOR_COUNTS | frozenset('箱盒包組籃盤捆')
_EXPANDED_KINDS = (('count', _KINDS[0][1] + '|盒數|包數|組數|籃數|盤數|捆數|袋數'), *_KINDS[1:])
_MONEY = frozenset(('元', '新臺幣元', '新台幣元', '美元', '港元', '歐元', '日圓'))
_NUM = rf'(?:[0-9]{{1,3}}(?:,[0-9]{{3}}){{1,3}}|[0-9]{{1,12}})(?:\.[0-9]{{1,6}})?|{COUNT}'
_BARE = re.compile(rf'(?:{_NUM})')
_WRAPPER = r'''[\s*_`()\[\]「」『』“”"']*'''
_QUALIFIER = (
    r'大約|約莫|約為|約|將近|接近|粗估(?:為)?|估計(?:為)?|預計(?:為)?|暫定(?:為)?|'
    r'至少|至多|超過|不到|不足|不超過|低於|高於|不少於|不低於|'
    r'並非|不是|非|不等於|不為|假設(?:為)?|若(?:為)?|未達|\b(?:not|about|approx\.?|approximately|at least|at most)'
)
_RANGE_MARK = r'[-‐‑‒–—−~〜～]|至|到|或|±'
_AFTER_AMOUNT = re.compile(rf'^{_WRAPPER}(?:以上|以下|以內|以外|左右|上下|起跳|出頭|多於|不到|'
                           rf'(?:約|估算|估計|暫定)(?={_WRAPPER}(?:$|[,。;]))|'
                           rf'或更多|或更少|\bor (?:more|less)\b|(?:{_RANGE_MARK}){_WRAPPER}(?:{_NUM}))', re.I)
_BARE_TRIM = ' \t*_`()[]「」『』“”"\'、，,：:。.;；'


class _Syntax(NamedTuple):
    kinds: tuple
    fields: re.Pattern
    scope: re.Pattern
    units: str
    measured: re.Pattern
    header: re.Pattern
    before_amount: re.Pattern


def _syntax(kinds, counts):
    fields = '|'.join(words for _, words in kinds)
    scope = re.compile(rf'(?:請問\s*)?{confirmed_table_values._SUBJECT}的'
                       rf'(?P<field>[\u3400-\u9fff]{{0,10}}?(?:{fields}))'
                       r'(?:是多少|有多少|是什麼|為何)?[？?]')
    units = '|'.join(map(re.escape, sorted(counts | _MONEY | document_units.SCALES.keys(),
                                             key=lambda unit: (-len(unit), unit))))
    measured = re.compile(rf'(?<![A-Za-z0-9_.,:+\-])(?P<value>{_NUM})\s*(?P<unit>{units})(?![A-Za-z0-9_])')
    header = re.compile(rf'\s*\((?P<unit>{units})\)\s*$')
    before = re.compile(rf'(?:{_QUALIFIER}|[-−~<>≤≥±]|(?:{_NUM})\s*(?:{units})?{_WRAPPER}(?:{_RANGE_MARK}))'
                        rf'{_WRAPPER}$', re.I)
    return _Syntax(kinds, re.compile(fields), scope, units, measured, header, before)


_PRIOR_SYNTAX = _syntax(_KINDS, _PRIOR_COUNTS)
_CURRENT_SYNTAX = _syntax(_EXPANDED_KINDS, _COUNTS)


class Mismatch(ValueError):
    code = 'confirmed_source_table_quantity'


def _binding(question, *, syntax=_CURRENT_SYNTAX):
    if match := syntax.scope.fullmatch(question.strip()):
        return match['subject'], match['field']


def _amount(value):
    return Fraction(value.replace(',', '')) if value.isascii() else Fraction(number(value))


def _scale(unit):
    if unit in _COUNTS:
        return 'count', unit, Fraction(1)
    if unit in _MONEY:
        return 'money', unit, Fraction(1)
    dimension, factor = document_units.SCALES[unit]
    return dimension, '', factor


def _literal(answer, subject, field, *, syntax=_CURRENT_SYNTAX):
    label = rf'(?:{re.escape(subject)}的)?{re.escape(field)}(?:是|為|[：:])?'
    carrier = r'(?:(?:正式|已)?(?:核定|確認)(?:共|為|共計)?|(?:合計|總計|共有?|是|為))'
    match = re.fullmatch(rf'(?:{label}\s*)?(?:{carrier}\s*)?(?P<value>{_NUM})\s*(?P<unit>{syntax.units})[。.]?',
                         unicodedata.normalize('NFKC', answer).strip())
    if match is None:
        return None
    dimension, _, _ = _scale(match['unit'])
    if any(kind == dimension and re.search(rf'(?:{words})$', field) for kind, words in syntax.kinds):
        return [str(_amount(match['value'])), match['unit']]
    return None


def capture(plan, *, task=None, expanded=True):
    syntax = _CURRENT_SYNTAX if expanded else _PRIOR_SYNTAX
    return confirmed_table_values._capture(plan, partial(_binding, syntax=syntax), syntax.fields,
                                           partial(_literal, syntax=syntax), task=task)


def _header_key(heading, *, syntax=_CURRENT_SYNTAX):
    return label_key(syntax.header.sub('', unicodedata.normalize('NFKC', heading.strip('`*_'))))


def document_value(value, subject, heading, *, syntax=_CURRENT_SYNTAX):
    value = unicodedata.normalize('NFKC', value).strip(' *_`')
    declared = syntax.header.search(unicodedata.normalize('NFKC', heading))
    if declared and _BARE.fullmatch(value):
        value += ' ' + declared['unit']
    parsed = _literal(value, subject, _header_key(heading, syntax=syntax), syntax=syntax)
    if parsed and (not declared or _scale(parsed[1]) == _scale(declared['unit'])):
        return parsed
    return None


def equivalent_key(value):
    amount, unit = value
    kind, name, factor = _scale(unit)
    return kind, name, Fraction(amount) * factor


def _matches(value, expected, heading, *, exact, syntax=_CURRENT_SYNTAX):
    value = unicodedata.normalize('NFKC', _CITATION.sub('', value)).strip()
    observed = list(syntax.measured.finditer(value))
    pending = confirmed_table_values._PENDING.search(value) is not None
    if expected is None:
        if exact and heading and any(_BARE.fullmatch(part.strip(_BARE_TRIM))
                                     for part in confirmed_table_values._PENDING.split(value)):
            return False
        return pending and not observed and not (heading and re.search(r'[0-9]', value))
    if pending:
        return False
    required = equivalent_key(expected)
    kind = required[0]
    declared = syntax.header.search(unicodedata.normalize('NFKC', heading.strip('`*_')))
    declared_scale = _scale(declared['unit']) if declared else None
    if not observed and declared_scale and _BARE.fullmatch(value):
        return required == (*declared_scale[:2], _amount(value) * declared_scale[2])
    actual = set()
    for match in observed:
        scale = _scale(match['unit'])
        if declared_scale and declared_scale != scale:
            return False
        if heading or scale[0] == kind:
            if exact and (syntax.before_amount.search(value[:match.start()]) or _AFTER_AMOUNT.match(value[match.end():])):
                return False
            actual.add((*scale[:2], _amount(match['value']) * scale[2]))
    return actual == {required}


def validate(plan, facts, header, rows, *, legacy=False, expanded=True):
    syntax = _CURRENT_SYNTAX if expanded else _PRIOR_SYNTAX

    def matches(value, expected, heading):
        return _matches(value, expected, heading, exact=not legacy, syntax=syntax)

    subjects = confirmed_table_values._validate_layout(plan, facts, header, rows, partial(_binding, syntax=syntax),
                                                        syntax.fields, matches, partial(_header_key, syntax=syntax))
    if subjects:
        labels = '、'.join(dict.fromkeys(subjects))
        raise Mismatch(f'表格的確認數量、單位或待確認狀態與來源不符（{labels}）。可按重試。')
