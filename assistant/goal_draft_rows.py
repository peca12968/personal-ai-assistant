"""Check the value and source together for each verified row in a requested report."""
from collections import defaultdict
from itertools import groupby
import re

from . import document_table, goal_draft_gates, goal_guidance_sources


MARK = 'source_draft_rows_v1'
_LAYOUT = re.compile(r'逐(?:行|列)列(?:出)?|每(?:個)?欄(?:位)?一(?:行|列)|各欄各佔一(?:行|列)|Markdown\s*表格')
_SOURCE = re.compile(r'(?:每(?:一)?|各|逐)(?:行|列)(?:都|皆|須|要|應|各)?(?:附|加上|標示)(?:上|出)?(?:原文)?來源')
_NO_ROWS = re.compile(r'(?:不必|不用|不要|無須|無需)(?:再)?(?:逐(?:行|列)|每(?:行|列)|附來源)')
_CITATION = re.compile(r'\[(?:D\d+[^\]\r\n]{0,80}|(?:補充|更正)#\d+)\]')
_BULLET = re.compile(r'^(?:[-+*]|\d+[.)])\s+')
_STRONG = re.compile(r'\*\*([^*]+)\*\*|__([^_]+)__')
_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
_ROW = re.compile(r'(?P<label>[^:：｜]+)[:：｜]\s*(?P<value>.*)')
_SEPARATOR = r'[ \t]*(?:[，,]|\r?\n)[ \t]*'
_TAGGED = re.compile(rf'(?m)^[ \t]*(?:名稱|欄位|項目)[：:][ \t]*(?P<label>[^，,\r\n]+?)'
                     rf'{_SEPARATOR}(?:值|核定值)[：:][ \t]*(?P<value>[^\r\n]+?)'
                     rf'{_SEPARATOR}(?:來源|依據)[：:][ \t]*(?P<source>[^\r\n]+?)[ \t]*\r?$')


def requested(goal, name):
    if not name.casefold().endswith(('.md', '.txt')):
        return False
    texts = [goal['objective'], *(r['content'] for r in goal.get('guidance_sources', ()))]
    clauses = [clause for text in texts for _, clause, inquiry in goal_guidance_sources.standalone_clauses(text)
               if not inquiry]
    return (any(_LAYOUT.search(clause) for clause in clauses) and any(_SOURCE.search(clause) for clause in clauses)
            and not any(_NO_ROWS.search(clause) for clause in clauses))


def _plain(text):
    return _STRONG.sub(lambda match: match[1] or match[2], text).strip()


def _visible_lines(content):
    fence = ''
    for raw in content.splitlines():
        if match := _FENCE.fullmatch(raw):
            span, rest = match.groups()
            if not fence:
                fence = span
            elif span.startswith(fence) and not rest.strip():
                fence = ''
            yield ''
        elif not fence and not raw.startswith(('    ', '\t')) and not raw.lstrip().startswith('>'):
            yield raw.strip()
        else:
            yield ''


def _table(lines):
    parsed = document_table._table_rows({'name': 'report.md', 'rows': lines})
    if parsed is None:
        return
    header, rows, _ = parsed
    header = [_plain(cell) for cell in header]
    if len(set(header)) != len(header) or not {'欄位', '值', '來源'} <= set(header):
        return
    label, value, source = (header.index(cell) for cell in ('欄位', '值', '來源'))
    subject = header.index('對象') if '對象' in header else None
    for row in rows:
        if len(row) != len(header):
            raise ValueError('逐列核對需要每一列都有完整的欄位、值與來源。')
        name = _plain(row[label]).removeprefix('「').removesuffix('」') if subject is not None else _plain(row[label])
        if subject is not None and row[subject].strip() not in {'', '-', '—'}:
            owner = _plain(row[subject]).removeprefix('「').removesuffix('」')
            name = goal_draft_gates.Field(name, owner).label
        yield name, _plain(row[value]), row[source]


def _rows(content):
    for table, group in groupby(_visible_lines(content), lambda line: line.startswith('|')):
        if table:
            yield from _table(list(group))
        else:
            for line in group:
                if match := _ROW.fullmatch(_plain(_BULLET.sub('', line))):
                    value = match['value']
                    first = _CITATION.search(value)
                    yield match['label'].strip(), value[:first.start()] if first else value, value[first.start():] if first else ''


def _aliases(field):
    if not field.subject:
        return {field.label, field.name}
    combined = {f'{field.subject}{separator}{field.name}' for separator in ('', '的', ' ', '／', '/')}
    return {field.label, *combined, *(f'「{name}」' for name in combined)}


def normalize(content):
    """Compact a complete set of labeled entries into one line per entry."""
    end = 0
    rows = []
    for match in _TAGGED.finditer(content):
        if content[end:match.start()].strip():
            return content
        rows.append(f'{match["label"].strip()}：{match["value"].strip()} {match["source"].strip()}')
        end = match.end()
    if not rows or content[end:].strip():
        return content
    return '\n'.join(rows)


def validate(content, records):
    labels = defaultdict(list)
    for number, record in enumerate(records):
        field = goal_draft_gates.Field(record['欄位'], record.get('對象', ''))
        for alias in _aliases(field):
            labels[alias].append(number)
        if field.subject:
            labels.setdefault(field.name, [])
            labels.setdefault(f'「{field.name}」', [])
    seen = set()
    for name, value, source in _rows(content):
        if name not in labels:
            continue
        choices = labels[name]
        if len(choices) != 1:
            raise ValueError(f'「{name}」必須寫明所屬對象。')
        index, = choices
        record = records[index]
        value = value.strip()
        forms = {value, value.removesuffix('。').removesuffix('.').rstrip()}
        forms.update(candidate[1:-1] for candidate in tuple(forms) if candidate.startswith('「') and candidate.endswith('」'))
        tokens = set(_CITATION.findall(source))
        tail = _CITATION.sub('', source).strip(' \t、，,。.')
        if index in seen or record['值'] not in forms or tokens != {record['來源']} or tail:
            raise ValueError(f'請單獨寫一列並核對現行值與來源：{goal_draft_gates.display(record)}')
        seen.add(index)
    for index, record in enumerate(records):
        if index not in seen:
            raise ValueError(f'缺少可逐列核對的欄位：{goal_draft_gates.display(record)}')
