"""Bind table references to named fields in the selected source."""

from itertools import groupby
import re

from . import confirmed_table_values, document_ranges, document_table
from .documents import check_citations
from .goal_chat_fields import label_key
from .goal_draft_rows import _visible_lines


LEGACY_FIELD = 'confirmed_table_citation_rows_v1'
FIELD = 'confirmed_table_citation_rows_v2'
FIELDS = (LEGACY_FIELD, FIELD)
_LINE_RANGE = re.compile(document_ranges.BRACKET_RANGE)
_CHAR_RANGE = re.compile(r'\[D(\d{1,12}):L(\d{1,12}):C(\d{1,12})(?:-C(\d{1,12}))?\]')
_CLAUSES = re.compile(r'[。；;！？!?]')
_LIST_MARK = re.compile(r'^(?:[-*•]\s+|[0-9]+[.)、]\s*)')
_SUBJECT_COLUMNS = frozenset(('對象', '品項', '項目', '名稱', '物件', '器材', '設備', '樣本', '站點'))
_METADATA_COLUMNS = frozenset(('來源', '依據', '引用', '備註'))
_NON_VALUE_COLUMNS = _SUBJECT_COLUMNS | _METADATA_COLUMNS
_EMPTY = frozenset(('', '-', '—', '–'))


class Mismatch(ValueError):
    code = 'confirmed_source_table_citation_rows'


def _quoted_lines(citation, lines):
    if match := _LINE_RANGE.fullmatch(citation):
        did, start = int(match[1]), int(match[2])
        end = int(match[3] or match[2])
        if 0 <= end - start < document_ranges.MAX_LINES:
            return [lines.get((did, line), '') for line in range(start, end + 1)]
    if match := _CHAR_RANGE.fullmatch(citation):
        did, line, start = (int(match[n]) for n in (1, 2, 3))
        end = int(match[4] or match[3])
        return [lines.get((did, line), '')[start - 1:end]]
    return []


def _document_entries(lines, *, include_empty=False):
    for markdown, group in groupby(_visible_lines('\n'.join(lines)), lambda line: line.startswith('|')):
        if not markdown:
            continue
        table = document_table._table_rows({'name': 'source.md', 'rows': list(group)})
        if table is None:
            continue
        header, rows, _ = table
        columns = [label_key(cell) for cell in header]
        keys = [index for index, column in enumerate(columns) if column in _SUBJECT_COLUMNS]
        if (len(keys) != 1 or not 2 <= len(columns) <= 80 or not all(columns) or len(set(columns)) != len(columns)
                or any(len(row) != len(columns) for row in rows)):
            continue
        key, = keys
        fields = [(index, column) for index, column in enumerate(columns) if column not in _NON_VALUE_COLUMNS]
        subjects = [row[key].strip() for row in rows]
        if len(set(subjects)) != len(subjects):
            continue
        for subject, row in zip(subjects, rows, strict=True):
            if subject not in _EMPTY and 2 <= len(subject) <= 80:
                for index, column in fields:
                    cell = row[index].strip()
                    if include_empty or cell not in _EMPTY:
                        yield subject, column, cell


def _named(labels, text):
    chosen = set()
    for label in sorted(set(labels), key=lambda value: (-len(value), value)):
        if label in text:
            chosen.add(label)
            text = text.replace(label, '\0')
    return chosen


def _selected_entries(quoted, task, *, column_key=label_key, include_empty=False):
    entries = [(citation, subject, column, value) for citation, lines in quoted.items()
               for subject, column, value in _document_entries(lines, include_empty=include_empty)]
    subjects = _named((subject for _, subject, _, _ in entries), task)
    columns = _named((column_key(column) for _, _, column, _ in entries), label_key(task))
    return [entry for entry in entries if entry[1] in subjects and column_key(entry[2]) in columns]


def document_entries(plan, task, *, column_key=label_key, include_empty=False):
    quoted = {}
    for excerpt in plan['documents']['excerpts']:
        if excerpt.get('partial_line'):
            continue
        start = excerpt['start_line']
        cited = excerpt_citation(excerpt)
        quoted[cited] = [line.removeprefix(f'L{number}: ')
                         for number, line in enumerate(excerpt['text'].split('\n'), start)]
    return _selected_entries(quoted, task, column_key=column_key, include_empty=include_empty)


def excerpt_citation(excerpt):
    did, start, end = (excerpt[key] for key in ('document_id', 'start_line', 'end_line'))
    return f'[D{did}:L{start}' + (f'-L{end}]' if start != end else ']')


def capture(plan, citations, facts, *, task=None, column_key=label_key):
    if not citations or (not facts and task is None):
        return []
    lines = {}
    for excerpt in plan['documents']['excerpts']:
        if excerpt.get('partial_line'):
            continue
        for line, text in enumerate(excerpt['text'].split('\n'), excerpt['start_line']):
            prefix = f'L{line}: '
            if text.startswith(prefix):
                lines[excerpt['document_id'], line] = text[len(prefix):]

    quoted = {citation: _quoted_lines(citation, lines) for citation in citations}
    document_subjects = {}
    if task is not None:
        for citation, subject, _, _ in _selected_entries(quoted, task, column_key=column_key):
            document_subjects.setdefault(citation, []).append(subject)

    references = {subject: [] for subject, _, _ in facts}
    fields = [(subject, re.compile(rf'{re.escape(label_key(subject))}\s*(?:的\s*)?'
                                   rf'{re.escape(label_key(field))}\s*(?:為|是|[:=])\s*\S'))
              for subject, field in dict.fromkeys((subject, field) for subject, field, _ in facts)]
    for citation, excerpt in quoted.items():
        clauses = [_LIST_MARK.sub('', label_key(clause))
                   for line in excerpt for clause in _CLAUSES.split(line)]
        members = document_subjects.get(citation, []) + [subject for subject, pattern in fields
                                                         if any(pattern.match(clause) for clause in clauses)]
        for subject in dict.fromkeys(members):
            references.setdefault(subject, []).append(citation)
    return [[subject, tokens] for subject, tokens in references.items() if tokens]


def _matches(rows, bindings, known, excerpts):
    names = known | {label_key(subject) for subject in bindings}

    def subject_matches(subject, value):
        if label_key(subject) in known:
            return confirmed_table_values._label(subject, value, names)
        return value.strip().strip('`*_「」『』') == subject

    bound = {citation for citations in bindings.values() for citation in citations}
    cited = [{item['citation'] for item in check_citations(' '.join(row), excerpts) if item['range_valid']}
             for row in rows]
    for column in zip(*rows, strict=True):
        positions = [[index for index, cell in enumerate(column) if subject_matches(subject, cell)]
                     for subject in bindings]
        if (all(len(matches) == 1 for matches in positions)
                and len({matches[0] for matches in positions}) == len(bindings)
                and all(cited[matches[0]] & bound == expected
                        for matches, expected in zip(positions, bindings.values(), strict=True))):
            return True
    return False


def validate(plan, facts, bindings, header, rows):
    if not bindings:
        return
    known = {label_key(subject) for subject, _, _ in facts}
    expected = {subject: set(citations) for subject, citations in bindings}
    excerpts = plan['documents']['excerpts']
    if not (_matches(rows, expected, known, excerpts)
            or _matches(list(zip(header, *rows, strict=True))[1:], expected, known, excerpts)):
        raise Mismatch('表格的引用未放在原文對應的對象。可按重試。')
