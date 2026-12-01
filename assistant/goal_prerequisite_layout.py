"""Render explicitly requested approval rows from verified subjects, values and sources."""

import hashlib
import re

from . import goal_artifact_manifest, goal_document_prerequisites as approvals, goal_draft_gates, goal_guidance_sources

RECEIPT = 'document_prerequisite_layout_v1'
REVISED_RECEIPT = 'document_prerequisite_layout_v2'
MARKERS = {RECEIPT, REVISED_RECEIPT}

_COLUMNS = ('完整對象', '值', '來源引用')
_SEPARATOR = '｜'
_SINGLE = re.compile(r'^檔案(?:只有|僅)(?:一|1)行，依序寫(?:核定條件的)?(?P<columns>.+)，用全形直線「｜」分隔$')
_TABLE = re.compile(r'^檔案(?:只有|僅)(?:兩|二|2)行，用「(?P<columns>.+)」逐行呈現，'
                    r'第一行寫(?P<first>[^，]+)，第二行寫(?P<second>[^，]+)$')
_ALTERNATE_ROW = '已核定的任選條件'
_ERROR = '核定檔須依指定欄序逐行填寫已核對的完整對象、值及直接來源。'


def _shape(objective, prerequisites, manifest):
    if (not prerequisites or len(prerequisites.get('alternatives', ())) != 1
            or not manifest or not manifest['exclusive'] or len(manifest['filenames']) != 1
            or not manifest['filenames'][0].casefold().endswith('.txt')):
        return None
    clauses = goal_guidance_sources.standalone_clauses(objective)
    if not clauses or clauses[-1][2]:
        return None
    if not (match := _SINGLE.fullmatch(clauses[-1][1]) or _TABLE.fullmatch(clauses[-1][1])):
        return None
    for _, clause, inquiry in clauses[:-1]:
        if (inquiry or not (clause == manifest['events'][0]['quote'] or approvals._CHECK_SOURCES.fullmatch(clause)
                           or approvals._ALTERNATIVE.fullmatch(clause) or goal_draft_gates._RULE.fullmatch(clause)
                           or approvals._ALTERNATIVE_HOLD.fullmatch(clause))):
            return None

    columns = re.split('[、｜]', match['columns'])
    if len(columns) != len(_COLUMNS) or set(columns) != set(_COLUMNS):
        return None
    alternatives = prerequisites['alternatives'][0]['choices']
    required = tuple(dict.fromkeys(goal_draft_gates._fields([objective])))
    if 'first' in match.groupdict():
        if len(required) != 1 or [match['first'], match['second']].count(_ALTERNATE_ROW) != 1:
            return None
        field, = required
        if any(name != _ALTERNATE_ROW and name not in (field.name, field.label)
               for name in (match['first'], match['second'])):
            return None
        row_choices = [alternatives if role == _ALTERNATE_ROW else [field.label]
                       for role in (match['first'], match['second'])]
    elif required:
        return None
    else:
        row_choices = [alternatives]

    return {'filename': manifest['filenames'][0], 'columns': columns, 'choices': row_choices}


def plan(goal, prerequisites, manifest, *, allow_manifest_updates=True):
    shape = _shape(goal['objective'], prerequisites, manifest)
    if not shape or prerequisites['missing'] or prerequisites.get('scope_pending'):
        return None
    if not updates_fit(goal, prerequisites, manifest, allow_manifest_updates=allow_manifest_updates):
        return None
    rows = []
    for labels in shape['choices']:
        verified = [(field, value, citation) for field, value, citation in prerequisites['active']
                    if field.label in labels]
        if not verified or any(not field.subject or _SEPARATOR in field.subject or _SEPARATOR in value
                               or len(value.splitlines()) != 1 for field, value, _ in verified):
            return None
        rows.append(verified)
    return {'filename': shape['filename'], 'columns': shape['columns'], 'rows': rows}


def updates_fit(goal, prerequisites, manifest, *, allow_manifest_updates=True, bound_codes=False):
    manifest_notes = {(row['citation'], row['quote']) for row in manifest['events'][1:]} if allow_manifest_updates else set()
    fields = prerequisites['fields']
    ordered = {}
    for row in prerequisites.get('ordered_updates', ()):
        ordered.setdefault(row['citation'], set()).update(row['offsets'])
    scope_clauses = prerequisites.get('scope_clauses', {})
    updates = [(row['citation'], row['content']) for row in goal.get('guidance_sources', ())]
    bound_replies = {row['citation'] for row in prerequisites.get('choice_replies', ())
                     if not bound_codes or row.get('choice')}
    questions = {field.question for field in fields} if bound_codes else set()
    updates.extend((row['citation'], row['answer']) for row in goal.get('reply_sources', ())
                   if row['citation'] not in bound_replies
                   and not ((not bound_codes or row['question'] in questions)
                            and approvals._BARE_CODE.fullmatch(row['answer'].strip())))
    for citation, update in updates:
        if citation in scope_clauses and scope_clauses[citation] is None:
            continue
        offsets = ordered.get(citation, set()) | scope_clauses.get(citation, set())
        statements = approvals.ordered_clauses(update) if offsets else goal_guidance_sources.standalone_clauses(update)
        if not statements or any(inquiry or (offset not in offsets and (citation, clause) not in manifest_notes
                                 and not any(tuple(field.records(clause, user=True)) for field in fields))
                                 for offset, clause, inquiry in statements):
            return False
    return True


def _cells(columns, subject, value, citation):
    values = dict(zip(_COLUMNS, (subject, value, citation)))
    return tuple(values[label] for label in columns)


def retired_fields(objective, content, prerequisites):
    # A checked draft keeps its original column and row roles after a file rename
    # or an instruction that takes the current request out of the strict layout.
    original = goal_artifact_manifest.plan({'objective': objective})
    shape = _shape(objective, prerequisites, original)
    lines = content.splitlines()
    if not shape or len(lines) != len(shape['choices']):
        return set()
    columns = shape['columns']
    stale = set()
    for line, labels in zip(lines, shape['choices']):
        row = tuple(line.split(_SEPARATOR))
        if any(field.label in labels and row == _cells(columns, field.subject, value, citation)
               for field, value, citation in prerequisites['active']):
            continue
        stale.update(field.label for field, value, citation in prerequisites['retired']
                     if field.label in labels and row == _cells(columns, field.subject, value, citation))
    return stale


def render(layout, proposal, *, normalize=False):
    lines = proposal.splitlines()
    if len(lines) != len(layout['rows']):
        raise ValueError(_ERROR)
    result = []
    columns = layout['columns']
    index = columns.index('完整對象')
    for line, choices in zip(lines, layout['rows']):
        cells = tuple(item.strip() for item in line.split(_SEPARATOR))
        canonical = set()
        for field, value, citation in choices:
            row = _cells(columns, field.subject, value, citation)
            if cells == row or (normalize and len(cells) == len(row) and
                                cells[:index] == row[:index] and cells[index + 1:] == row[index + 1:] and
                                cells[index] in (f'「{field.subject}」', field.label)):
                canonical.add(_SEPARATOR.join(row))
        if len(canonical) != 1:
            raise ValueError(_ERROR)
        result.append(canonical.pop())
    rendered = '\n'.join(result)
    if not normalize and rendered != proposal:
        raise ValueError(_ERROR)
    return rendered


def receipt_marker(manifest):
    if manifest and any(event['citation'] != '[目標]' for event in manifest['events']):
        return REVISED_RECEIPT
    return RECEIPT


def verify(db, gid, prior, step, prerequisites, manifest):
    markers = MARKERS & step['observation'].keys()
    if len(markers) != 1:
        raise ValueError('核定檔格式的驗證版本不符。')
    marker, = markers
    revised = marker == REVISED_RECEIPT
    if marker != receipt_marker(manifest):
        raise ValueError('核定檔格式的交付清單版本不符。')
    layout = plan(prior, prerequisites, manifest, allow_manifest_updates=revised)
    receipt = step['observation'][marker]
    action = step['action']
    try:
        if layout and action['tool'] == 'write_artifact':
            content = action['args']['content']
            artifact = step['observation']['artifact']
            if (isinstance(receipt, dict) and set(receipt) == {'proposal'}
                    and isinstance(receipt['proposal'], str) and action['args']['filename'] == layout['filename']
                    and artifact['name'] == layout['filename']
                    and hashlib.sha256(content.encode('utf8')).hexdigest() == artifact['sha256']
                    and render(layout, receipt['proposal'], normalize=True) == content):
                return
        if layout and action['tool'] == 'deliver' and action['args']['filenames'] == [layout['filename']]:
            row = db.execute('SELECT content,sha256 FROM autonomous_artifacts WHERE goal_id=? AND name=?',
                             (gid, layout['filename'])).fetchone()
            if (row and receipt == {'sha256': row[1]} and
                    any(item['name'] == layout['filename'] and item['sha256'] == row[1]
                        for item in step['observation'].get('artifacts', ()))):
                render(layout, row[0])
                return
    except (KeyError, TypeError, ValueError):
        pass
    raise ValueError('核定檔格式與保存的原提案或交付證據不符。')
