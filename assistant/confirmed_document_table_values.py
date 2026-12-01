"""Check exact quantities in the complete source tables for a scoped reformat."""

from functools import partial
import re

from . import confirmed_table_citations as citations, confirmed_table_quantities as quantities, confirmed_table_values
from .goal_chat_fields import label_key


LEGACY_FIELD = 'confirmed_document_table_values_v1'
PREVIOUS_FIELD = 'confirmed_document_table_values_v2'
FIELD = 'confirmed_document_table_values_v3'
FIELDS = (LEGACY_FIELD, PREVIOUS_FIELD, FIELD)
_HISTORIC = re.compile(r'歷史|歷來|舊版|前後|改版|不同版本|各份文件|原先|先前')
_DERIVED = re.compile(r'試算|計算|加總|平均|相加|相減|相乘|相除|差額|乘以|除以|加倍|減半|假設|假如')


class Mismatch(ValueError):
    code = 'confirmed_source_document_table_values'


def compares_raw_values(task, *, legacy=False):
    return not (_HISTORIC.search(task) or (not legacy and _DERIVED.search(task)))


def evidence(plan, task, *, expanded=True, include_empty=False):
    syntax = quantities._CURRENT_SYNTAX if expanded else quantities._PRIOR_SYNTAX
    header_key = partial(quantities._header_key, syntax=syntax)
    scopes = (quantities._binding(query, syntax=syntax) for query in confirmed_table_values.scope_questions(plan))
    overridden = {(label_key(subject), header_key(field)) for subject, field in filter(None, scopes)}
    fields = {}
    for citation, subject, heading, raw in citations.document_entries(plan, task, column_key=header_key,
                                                                    include_empty=include_empty):
        field = header_key(heading)
        if (label_key(subject), field) not in overridden:
            value = quantities.document_value(raw, subject, heading, syntax=syntax)
            fields.setdefault((subject, field), []).append((citation, value))
    return fields


def capture(plan, task, *, legacy=False, expanded=True):
    if not compares_raw_values(task, legacy=legacy):
        return []
    results = []
    for (subject, field), sources in evidence(plan, task, expanded=expanded).items():
        if any(value is None for _, value in sources):
            continue
        distinct = {quantities.equivalent_key(value) for _, value in sources}
        if len(distinct) == 1:
            results.append([subject, field, sources[0][1], []])
        else:
            results.append([subject, field, None, list(dict.fromkeys(citation for citation, _ in sources))])
    return results


def validate(plan, values, bindings, facts, header, rows, *, expanded=True):
    if not values:
        return
    checks = [(subject, field, expected) for subject, field, expected, _ in values]
    known = {label_key(subject) for subject, _, _ in facts}
    names = known | {label_key(subject) for subject, _, _, _ in values}
    required = {subject: set(tokens) for subject, tokens in bindings}
    syntax = quantities._CURRENT_SYNTAX if expanded else quantities._PRIOR_SYNTAX
    for subject, _, _, tokens in values:
        if tokens:
            required.setdefault(subject, set()).update(tokens)

    def matches(value, expected, heading):
        return quantities._matches(value, expected, heading, exact=True, syntax=syntax)

    def matches_layout(columns, entries):
        if required and not citations._matches(entries, required, known, plan['documents']['excerpts']):
            return False
        return not list(confirmed_table_values._mismatches(columns, entries, checks, names, syntax.fields,
                                                            matches, partial(quantities._header_key, syntax=syntax)))

    alternate, *entries = zip(header, *rows, strict=True)
    if not (matches_layout(header, rows) or matches_layout(alternate, entries)):
        raise Mismatch('表格的文件數量或待確認狀態與原件不符。來源有衝突時須保留各筆依據。可按重試。')
