"""Render a strictly specified handoff from same-session user statements."""
import csv
import io
import json
import re

from . import named_topics, scoped_handoff_reply as handoff, scoped_named_topics
from .goal_guidance_sources import standalone_clauses
from .local_answer_receipts import load_context


FIELD = 'scoped_handoff_table_v1'
UPDATE = 'scoped_handoff_table_update_v1'
RESUME_CHOICES = 'scoped_handoff_table_resume_choices_v1'
REVISION_UNAVAILABLE = '交接版本或更正欄位無法核對。請指定同一對話的最新交付編號與要改的欄位或格式。'
_MAX_UPDATES = 16
_MAX_COMPOUND = 480
_RESUME_INDEX = re.compile(r'(?:請\s*)?(?:接續|繼續)交接\s*#([1-9][0-9]{0,18})[。.]?')
_RESUME_VERB = re.compile(r'^(?:請\s*)?(?:接續|繼續|回到)\s*')
_RESUME_GAP = re.compile(r'(?:還缺什麼|還差什麼|下一步是什麼|還需要補什麼)[？?。.]?$')
_RESUME_REFERENCE = re.compile(
    r'(?:(?:「(?P<title>[^「」\r\n]{2,48})」(?:的|那份)?|(?:剛剛|剛才|之前|先前)(?:的|那份)?|(?:這|那)份)\s*)?'
    r'待確認的?交接')
_MAX_RESUME_ROOTS = 64
_MAX_RESUME_CHOICES = 6
_CORRECTION = re.compile(r'^(?:正式)?(?:更正|修正)[：:]\s*')
_SEAL = re.compile(r'(?P<main>主件)?封條\s*(?P<change>正式(?:改成|改為|更正為)|確認為|核定為)?\s*'
                   rf'(?P<value>{handoff._SHORT_CODE.pattern})')
_COUNT = re.compile(r'(?P<carry>原|仍交|件數仍為|份數仍為|數量仍為)?'
                    r'(?:(?P<change>件數|份數|數量)正式(?:定為|改為|改成))?'
                    r'(?:已(?:核定交?|確定交)|確定交|核定交)?\s*'
                    rf'(?P<value>{handoff._COUNT}\s*[件份])(?P<same>\s*照舊)?')
_PLACE = re.compile(r'(?P<carry>維持|地點仍為)?(?P<change>地點正式(?:定為|改為|改成))?'
                    r'(?P<label>(?:已)?核定(?:地點)?|地點核定|地點)?\s*'
                    rf'(?P<value>{handoff._PLACE.pattern})(?P<same>[ \t]*照舊)?')
_TABLE_FIELDS = r'(?:封條|地點|份數|件數|數量)'
_AMEND = re.compile(rf'^(?:正式)?(?:更正|修正)[：:]\s*「(?P<title>[^「」\r\n]{{2,48}})」\s*的\s*'
                    rf'(?P<field>「{_TABLE_FIELDS}」|{_TABLE_FIELDS})\s*(?P<body>[^\r\n？?]{{2,92}})$')
_UNNAMED_AMEND = re.compile(rf'(?P<field>「{_TABLE_FIELDS}」|{_TABLE_FIELDS})\s*(?P<body>[^\r\n？?]{{2,92}})')
_AMEND_VALUE = re.compile(r'(?:(?:正式)?(?:改為|改成|定為)|確認為|核定為)\s*(?P<value>「[^「」]+」|[^「」]+)')
_AMEND_WITHDRAW = re.compile(r'(?:(?:原定|定案|核定)(?:已)?)?(?:正式)?撤回')
_REVISION = re.compile(r'^\s*(?:正式)?更正交接\s*#([1-9][0-9]{0,18})\s*[：:]\s*(.+)$')
_SPOKEN_AMENDMENT = re.compile(r'(?:請[ \t]*)?(?:剛剛|剛才|先前|前面)?(?:那份|這份)待確認的?交接[，,：:][ \t]*(?:把|將)[ \t]*(.+)')
_AMENDMENT_SELECTION = re.compile(r'套用更正到交接[ \t]*#([1-9][0-9]{0,18})[。.]?')
_IMPLICIT_FORMAT = re.compile(r'(?:把)?(?:這份|剛才(?:那)?份)交接[ \t]*(.+)')
_FORMAT = re.compile(r'(?:只)?(?:改(?:成|為)[ \t]*(?P<json>單行[ \t]*JSON(?:[ \t]*陣列)?)|'
                     r'改回(?P<rows>原(?:本的)?分隔列))[。.]?', re.I)
_FORMAT_JOIN = re.compile(r'[，,][ \t]*並(?:只)?把[ \t]*')
_AMBIGUOUS_VALUE = re.compile(r'^(?:(?:正式)?(?:改為|改成|定為)|確認為|核定為).*(?:或|待定|未定|不確定)')
_WORK_LABEL = re.compile(r'(?:「(?P<quoted>[^「」\r\n]{2,48})」|(?P<plain>[^「」\r\n。；;，,？?]{2,48}))')
_COMPOUND_COMMA = re.compile(r'\s*(?:(?:正式)?(?:更正|修正)|補答)[：:]')
_REPLY_PREFIX = re.compile(r'^補答[：:]\s*')
_MISSING = re.compile(rf'(?P<fields>{_TABLE_FIELDS}(?:\s*(?:及|與|和|、)\s*{_TABLE_FIELDS})*)'
                      r'\s*(?:皆|都)?(?:仍|尚|還)?(?:未(?:確認|定案)|待(?:確認|核定|定案))')
_WITHDRAW = re.compile(rf'(?:(?:已|正式)?撤回(?:原定|原)?(?:的)?)\s*(?P<field>{_TABLE_FIELDS})'
                      r'|封條(?:的)?(?:原)?(?:定案|核定)(?:已經|已|正式)?撤回')
_KEEP_BOTH = re.compile(rf'(?P<place>地點\s*.+?)\s*(?:與|和|及)\s*(?P<count>{handoff._COUNT}\s*[件份])\s*照舊')
_PLACE_DIRECTIVE = re.compile(r'^(?:從|離|到|在|至|非|擬|別|勿|須|移|改|搬|運|撤|取消|排除|考慮|選擇|檢查|核對|備選)'
                              r'|同上|另定|備用或|(?:地點|位置)(?:非|為|在|是|核定)')
_OTHER_INSTRUCTION = re.compile(r'以後|之後|今後|往後|每次|所有|一律|一概|無論|通用|適用於|覆蓋|格式|交件|附件|回覆|輸出|只問')
_CONTEXT_METADATA = {FIELD, 'answer_origin', 'answer_timing'}


def possible_opening(request):
    return (bool(handoff._PIPE.search(request) and handoff._SEQUENTIAL.search(request))
            and named_topics.return_title(request) is not None)


def _location(value):
    if (handoff._value(value, '地點') == value and not _PLACE_DIRECTIVE.search(value)
            and handoff._PLACE_END.search(value.split()[0])):
        return value
    return None


def _quantity(value, field):
    if handoff._value(value, field) != value:
        return None
    return handoff._delivery_value({'target': {'field': field}, 'reply': value}, [field])


def _changes(clause, quantity, first):
    allowed = {'封條', '地點', quantity}
    if missing := _MISSING.fullmatch(clause):
        targets = handoff._FIELD_JOIN.split(missing['fields'])
        if len(targets) == len(set(targets)) and set(targets) <= allowed:
            return [(target, None, 'confirm') for target in targets]
    if withdraw := _WITHDRAW.fullmatch(clause):
        field = withdraw['field'] or '封條'
        if field in allowed:
            return [(field, None, 'withdraw')]
    if same := _KEEP_BOTH.fullmatch(clause):
        left, right = _changes(same['place'] + ' 照舊', quantity, first), _changes(same['count'] + ' 照舊', quantity, first)
        if left and right:
            return left + right
    if seal := _SEAL.fullmatch(clause):
        if not seal['main'] or first:
            return [('封條', seal['value'], 'replace' if seal['change'] and seal['change'].startswith('正式') else 'confirm')]
        return None
    if count := _COUNT.fullmatch(clause):
        label = count['change'] or (count['carry'][:-2] if count['carry'] and count['carry'].endswith('仍為') else quantity)
        if label == quantity and (value := _quantity(count['value'], quantity)) is not None:
            return [(quantity, value, 'same' if count['carry'] or count['same'] else 'replace' if count['change'] else 'confirm')]
        return None
    if place := _PLACE.fullmatch(clause):
        if ((value := _location(place['value'].strip())) is not None
                and (' ' in value or place['label'] or place['carry'] or place['change'] or place['same'])):
            return [('地點', value, 'same' if place['carry'] or place['same'] else 'replace' if place['change'] else 'confirm')]
    return None


def _source_values(topic, quantity, *, first, origins=None):
    values = {}
    for source in topic['sources']:
        text = source['content'].strip()
        if cue := named_topics._cue(text):
            if cue['title'] != topic['title']:
                return None
            text = text[cue.end():]
        text = _CORRECTION.sub('', text).strip()
        if not text:
            continue
        clauses = standalone_clauses(text, comma_before=handoff._ALL_COMMAS)
        if not clauses or handoff._NONCURRENT_NOTE.search(text):
            return None
        seen = set()
        for _, clause, question in clauses:
            if question or (changes := _changes(clause, quantity, first)) is None:
                return None
            for field, value, action in changes:
                if field in seen:
                    return None
                seen.add(field)
                if action == 'same' and (field not in values or values[field] != value):
                    return None
                if action == 'withdraw' and values.get(field) is None:
                    return None
                if action == 'confirm' and values.get(field) is not None and values[field] != value:
                    return None
                values[field] = value
                if origins is not None and action != 'same':
                    origins[field] = [source['message_id']]
    return values


def plan(request, scope):
    if not isinstance(scope, dict) or scope.get('version') != 1:
        return None
    layout = handoff._layout({'current_request': request, scoped_named_topics.FIELD: scope})
    if not layout or not layout[2]:
        return None
    topics, fields, _ = layout
    visible = handoff._instruction_text(request, mask_unclosed=True)
    numeric_fields = handoff._NUMERIC_OUTPUT.findall(visible)
    if (len(fields) != 3 or len(numeric_fields) != 1 or set(fields) != {'封條', '地點', numeric_fields[0]}
            or not handoff._strict_handoff_rows(request, len(topics))
            or not handoff._explicit_sequence_request(request, topics) or scope.get('history_limited')):
        return None
    template = next(text for text in handoff._COLUMNS.findall(request) if handoff._PIPE.search(text))
    separators = set(handoff._PIPE.findall(template))
    if len(separators) != 1 or any(handoff._PIPE.search(title) for title in topics):
        return None
    rows, pending = [], []
    for index, topic in enumerate(scope['topics']):
        values = _source_values(topic, numeric_fields[0], first=index == 0)
        if values is None or set(values) != set(fields):
            return None
        title = topic['title']
        pending.extend({'title': title, 'field': field} for field in fields if values[field] is None)
        rows.append((title, values))
    if len(pending) > handoff._MAX_FIELDS:
        return None
    return fields, rows, separators.pop(), pending


def opening_history(db, sid, before, scope):
    sources = {row['message_id']: row['content'] for topic in scope['topics'] for row in topic['sources']}
    history, limited = named_topics._user_rows(db, sid, before - 1, None)
    if limited:
        return False
    unrelated_topic = False
    for mid, content, truncated in history:
        if mid <= scope.get('after_handoff', 0):
            continue
        if truncated:
            return False
        if mid in sources:
            if sources[mid] != content:
                return False
            unrelated_topic = False
        elif cue := named_topics._cue(content):
            unrelated_topic = bool(cue['open']) and not _OTHER_INSTRUCTION.search(content)
            if not unrelated_topic:
                return False
        elif not unrelated_topic or _OTHER_INSTRUCTION.search(content):
            return False
    return True


def _render(table, updates, *, title_field=None):
    fields, rows, separator, _ = table
    if title_field:
        records = []
        for title, values in rows:
            record = {title_field: title}
            for field in fields:
                value = updates.get((title, field), values[field])
                record[field] = value if field in ('封條', '地點') else int(value)
            records.append(record)
        return json.dumps(records, ensure_ascii=False, separators=(',', ':'))
    return '\n'.join(separator.join([title, *(updates.get((title, field), values[field]) for field in fields)])
                     for title, values in rows)


def verified_value(value, field):
    if not isinstance(value, str):
        return None
    if field == '封條':
        return handoff._value(value, field)
    return _location(value) if field == '地點' else _quantity(value, field)


def _reply_values(snapshot):
    updates = {}
    for record in [*snapshot['previous'], snapshot]:
        target, reply = record['target'], record['reply']
        value = verified_value(reply, target['field'])
        if value is None:
            return None
        updates[target['title'], target['field']] = value
    return updates


def _amendment_match(question):
    text = question.strip().removesuffix('。').removesuffix('.').rstrip()
    return _AMEND.fullmatch(text)


def _amendment(question):
    match = _amendment_match(question)
    if not match:
        return None
    return _field_amendment(match['title'], match['field'], match['body'])


def _spoken_amendment(question):
    if len(question) <= handoff._MAX_NAMED_REPLY and (match := _SPOKEN_AMENDMENT.fullmatch(question)):
        return _amendment('更正：' + match[1])
    return None


def _field_amendment(title, field, body):
    field, body = field.strip('「」'), body.strip()
    if _AMEND_WITHDRAW.fullmatch(body):
        return {'title': title, 'field': field, 'value': None, 'action': 'withdraw'}
    change = _AMEND_VALUE.fullmatch(body)
    if change and (value := verified_value(change['value'].strip('「」'), field)) is not None:
        return {'title': title, 'field': field, 'value': value, 'action': 'amend'}
    return None


def _reply_change(question, target):
    value = handoff._target_value(question, target['title'], target['field'])
    if (value := verified_value(value, target['field'])) is not None:
        return {'title': target['title'], 'field': target['field'], 'value': value, 'action': 'reply'}
    return None


def _compound_clauses(question):
    if len(question) > _MAX_COMPOUND:
        return []
    parts = standalone_clauses(question, comma_before=_COMPOUND_COMMA)
    if 2 <= len(parts) <= 4 and not any(inquiry for _, _, inquiry in parts):
        clauses = [clause for _, clause, _ in parts]
        if any(_amendment_match(clause) for clause in clauses):
            return clauses
    return []


def _compound_changes(clauses, target, values, fields):
    staged, issues = [], []
    replied = False
    for clause in clauses:
        if not (match := _amendment_match(clause)):
            reply = _reply_change(_REPLY_PREFIX.sub('', clause), target)
            if replied or reply is None:
                return None
            replied = True
            staged.append(reply)
            continue
        title, field = match['title'], match['field'].strip('「」')
        choices = [title] if title in values else [name for name in values if name.startswith(title)]
        if not choices or field not in fields:
            return None
        change = _amendment(clause)
        if change is not None and title in values:
            staged.append(change)
        elif change is not None or _AMBIGUOUS_VALUE.match(match['body'].strip()):
            for issue in issues:
                if (title, field) == (issue['title'], issue['field']):
                    issue['proposal'] = None
                    break
            else:
                issues.append({'title': title, 'field': field, 'choices': choices, 'proposal': change})
        else:
            return None
    if not replied:
        return None
    by_field = {}
    uncertain = {(issue['title'], issue['field']) for issue in issues if issue['title'] in issue['choices']}
    for change in staged:
        title, field = change['title'], change['field']
        key = title, field
        if key in uncertain:
            continue
        previous = by_field.get(key)
        if previous and previous['value'] != change['value']:
            issues.append({'title': title, 'field': field, 'choices': [title], 'proposal': None})
            uncertain.add(key)
            by_field.pop(key)
        else:
            by_field[key] = change
    return list(by_field.values()), issues


def _resolve_issue(question, issue):
    if amend := _amendment(question):
        if amend['title'] in issue['choices'] and amend['field'] == issue['field']:
            return amend
    if issue['title'] not in issue['choices']:
        text = question.strip().removesuffix('。').removesuffix('.').rstrip()
        if issue['proposal'] is not None and (match := _WORK_LABEL.fullmatch(text)):
            name = (match['quoted'] or match['plain']).strip()
            if name in issue['choices']:
                return {**issue['proposal'], 'title': name}
        return None
    if reply := _reply_change(question, issue):
        return {**reply, 'action': 'amend'}
    return None


def _verified_changes(changes, values, fields):
    seen = set()
    for change in changes:
        title, field = change['title'], change['field']
        key = title, field
        if (title not in values or field not in fields or key in seen
                or change['action'] == 'withdraw' and values[title][field] is None):
            return False
        seen.add(key)
    return True


def revision_request(question):
    if len(question) <= handoff._MAX_NAMED_REPLY and (match := _REVISION.fullmatch(question)):
        return int(match[1]), match[2]
    return None


def _format_request(question, revision):
    if len(question) > handoff._MAX_NAMED_REPLY:
        return None
    implicit = _IMPLICIT_FORMAT.fullmatch(question) if revision is None else None
    body = revision[1] if revision else implicit[1] if implicit else ''
    parts = _FORMAT_JOIN.split(body, maxsplit=1)
    match = _FORMAT.fullmatch(parts[0].rstrip())
    if not match:
        return None
    change = None
    if len(parts) == 2:
        if parts[0].startswith('只'):
            return None
        change = _amendment('更正：' + parts[1])
        if change is None:
            suffix = parts[1].strip().removesuffix('。').removesuffix('.').rstrip()
            if not (field_only := _UNNAMED_AMEND.fullmatch(suffix)):
                return None
            change = _field_amendment('', field_only['field'], field_only['body'])
            if change is None:
                return None
    return match.lastgroup, change


def is_published_revision(question):
    return revision_request(question) is not None or _format_request(question, None) is not None


def _title_field(db, sid, opening):
    row = db.execute('''SELECT c.payload FROM messages m JOIN answer_contexts c ON m.id=c.message_id
        WHERE m.session_id=? AND m.id=? AND m.role='assistant' ''', (sid, opening)).fetchone()
    context = load_context(row[0]) if row else None
    if isinstance(context, dict):
        template = next((text for text in handoff._COLUMNS.findall(context.get('current_request', ''))
                         if handoff._PIPE.search(text)), None)
        if template:
            return handoff._PIPE.split(template, maxsplit=1)[0].strip()
    return None


def batch_boundary(db, sid, before):
    return db.execute("""SELECT MAX(answer_message_id) FROM answer_runs
        WHERE session_id=? AND status='succeeded' AND answer_message_id<?
          AND json_extract(CASE WHEN json_valid(context_json) THEN context_json END, ?)=1
          AND json_type(CASE WHEN json_valid(context_json) THEN context_json END, ?) IS NULL""",
        (sid, before, f'$.{FIELD}', f'$.{RESUME_CHOICES}')).fetchone()[0]


def _table_state(db, mid, context):
    if prior := context.get(UPDATE):
        return (prior['fields'], prior['rows'], prior['separator'], prior['opening'], prior['steps'])
    if reply := context.get(handoff.FIELD):
        handoff.validate_saved(db, mid, context)
        fields, rows, separator, _ = plan(reply['opening']['request'], reply['scope'])
        replies = _reply_values(reply)
        for title, values in rows:
            values.update({field: value for (name, field), value in replies.items() if name == title})
        return fields, rows, separator, reply['opening']['answer_id'], 0
    scoped_named_topics.validate_saved(db, mid, context)
    fields, rows, separator, _ = plan(context['current_request'], context[scoped_named_topics.FIELD])
    return fields, rows, separator, mid, 0


def resume_request(question):
    if len(question) > 160:
        return None
    if numbered := _RESUME_INDEX.fullmatch(question):
        return int(numbered[1]), None
    if verb := _RESUME_VERB.match(question):
        reference = question[verb.end():].rstrip('。.')
    elif gap := _RESUME_GAP.search(question):
        reference = question[:gap.start()].rstrip('，, ')
    else:
        return None
    if match := _RESUME_REFERENCE.fullmatch(reference):
        return None, match['title']
    return None


def _later_handoff(db, sid, opening, parent, before):
    row = db.execute("""SELECT answer_message_id FROM answer_runs
        WHERE session_id=? AND status='succeeded' AND answer_message_id>? AND answer_message_id<?
          AND CASE WHEN json_valid(context_json) THEN json_extract(context_json, ?) END=1
          AND CASE WHEN json_valid(context_json) THEN
              COALESCE(json_extract(context_json, ?),json_extract(context_json, ?)) END=?
        ORDER BY answer_message_id DESC LIMIT 1""",
        (sid, parent, before, f'$.{FIELD}', f'$.{UPDATE}.opening', f'$.{handoff.FIELD}.opening.answer_id', opening)).fetchone()
    return row[0] if row else None


def _latest_handoffs(db, sid, before):
    rows = db.execute("""WITH saved AS (
        SELECT r.answer_message_id AS id, c.payload AS payload,
               COALESCE(json_extract(r.context_json, ?), json_extract(r.context_json, ?), r.answer_message_id) AS opening
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.status='succeeded' AND r.answer_message_id<?
          AND json_extract(CASE WHEN json_valid(r.context_json) THEN r.context_json END, ?)=1
          AND json_type(CASE WHEN json_valid(r.context_json) THEN r.context_json END, ?) IS NULL
    ), ranked AS (
        SELECT id,payload,ROW_NUMBER() OVER (PARTITION BY opening ORDER BY id DESC) AS position FROM saved
    ) SELECT id,payload FROM ranked WHERE position=1 ORDER BY id DESC LIMIT ?""",
        (f'$.{UPDATE}.opening', f'$.{handoff.FIELD}.opening.answer_id', sid, before,
         f'$.{FIELD}', f'$.{RESUME_CHOICES}', _MAX_RESUME_ROOTS + 1)).fetchall()
    return rows[:_MAX_RESUME_ROOTS], len(rows) > _MAX_RESUME_ROOTS


def _pending_handoffs(db, sid, before, title, *, field=None, depth=0):
    rows, limited = _latest_handoffs(db, sid, before)
    matches = []
    for mid, raw in rows:
        context = load_context(raw)
        if not isinstance(context, dict) or context.get(FIELD) is not True:
            limited = True
            continue
        if not pending_targets(context):
            continue
        validate_saved(db, mid, context, depth=depth + 1)
        state = _table_state(db, mid, context)
        if (title is not None and title not in {name for name, _ in state[1]}) or (field and field not in state[0]):
            continue
        matches.append((mid, context, state))
        if len(matches) > _MAX_RESUME_CHOICES:
            limited = True
            break
    return matches, limited


def _handoff_choices(matches, limited):
    return {RESUME_CHOICES: {'more': limited, 'matches': [
        {'id': mid, 'items': [[name, values['封條']] for name, values in rows], 'pending': pending_target(context)}
        for mid, context, (_, rows, _, _, _) in matches[:_MAX_RESUME_CHOICES]]}}


def _resume_capture(db, sid, before, selection, *, depth=0):
    if depth >= _MAX_UPDATES:
        raise ValueError(REVISION_UNAVAILABLE)
    anchor, title = selection
    if anchor is not None:
        if not 0 < anchor < before:
            raise ValueError('請指定同一對話內已保存的交接答覆。')
        _, context = _export_entry(db, sid, anchor)
        if RESUME_CHOICES in context or not pending_targets(context):
            raise ValueError('指定的答覆目前沒有可接續的待確認交接。')
        validate_saved(db, anchor, context, depth=depth + 1)
        state = _table_state(db, anchor, context)
        if latest := _later_handoff(db, sid, state[3], anchor, before):
            raise ValueError(f'這份交接已有更新，請核對交接 #{latest}。')
        matches = [(anchor, context, state)]
        limited = False
    else:
        matches, limited = _pending_handoffs(db, sid, before, title, depth=depth)
    if len(matches) != 1 or limited:
        return _handoff_choices(matches, limited)
    (mid, context, (fields, rows, separator, opening, steps)), = matches
    if steps >= _MAX_UPDATES:
        raise ValueError('這份交接已達更新上限。')
    prior = context.get(UPDATE, {})
    preserved = {key: prior[key] for key in ('format', 'title_field', 'revision_of', 'bundle') if key in prior}
    return {UPDATE: {**preserved, 'parent': mid, 'opening': opening, 'steps': steps + 1,
                     'fields': fields, 'rows': [[name, values] for name, values in rows],
                     'separator': separator, 'pending': pending_target(context), 'resumed': True}}


def resume_choices(context):
    return context.get(RESUME_CHOICES, {}).get('matches', [])


def _resume_label(choice):
    return '、'.join(f'{name}（封條 {seal}）' if seal else name for name, seal in choice['items'])


def resume_buttons(context):
    action = '套用更正到交接' if context.get(RESUME_CHOICES, {}).get('amendment') else '接續交接'
    return [{'id': str(choice['id']), 'label': f'{action} #{choice["id"]}', 'request': f'{action} #{choice["id"]}。'}
            for choice in resume_choices(context)]


def _capture_spoken_amendment(db, sid, question, before, change, *, depth):
    if depth >= _MAX_UPDATES:
        raise ValueError(REVISION_UNAVAILABLE)
    matches, limited = _pending_handoffs(db, sid, before, change['title'], field=change['field'], depth=depth)
    if len(matches) != 1 or limited:
        choice = _handoff_choices(matches, limited)
        choice[RESUME_CHOICES]['amendment'] = change
        return choice
    update = _capture_update(db, sid, question, before, depth=depth, pinned_change=(matches[0][0], change))
    if update is None:
        raise ValueError('這份交接的指定欄位目前無法更正，請核對最新版的待確認欄位。')
    return {UPDATE: update}


def _capture_amendment_selection(db, sid, question, before, selected, *, depth):
    row = db.execute('''SELECT m.id,c.payload,r.user_message_id FROM messages m
        JOIN answer_contexts c ON c.message_id=m.id
        JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id AND r.status='succeeded'
        WHERE m.session_id=? AND m.role='assistant' AND m.id=(
            SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1)''',
        (sid, sid, before)).fetchone()
    context = load_context(row[1]) if row else None
    choice = context.get(RESUME_CHOICES) if isinstance(context, dict) else None
    if not choice or not (change := choice.get('amendment')) or selected not in {c['id'] for c in choice['matches']}:
        raise ValueError('請從目前這筆更正列出的交接選擇，或重新提出更正。')
    validate_saved(db, row[0], context, depth=depth)
    update = _capture_update(db, sid, question, before, depth=depth, pinned_change=(selected, change))
    if update is None:
        raise ValueError('選定的交接已更新或無法套用這筆更正，請核對最新版。')
    return {UPDATE: {**update, 'amendment_source': row[2]}}


def _capture_reference(db, sid, question, before, *, depth=0):
    if change := _spoken_amendment(question):
        return _capture_spoken_amendment(db, sid, question, before, change, depth=depth)
    if selection := _AMENDMENT_SELECTION.fullmatch(question):
        return _capture_amendment_selection(db, sid, question, before, int(selection[1]), depth=depth)
    if selection := resume_request(question):
        return _resume_capture(db, sid, before, selection, depth=depth)
    return None


def _capture_update(db, sid, question, before, *, depth=0, pinned_change=None):
    if depth >= _MAX_UPDATES:
        return None
    revision = revision_request(question)
    format_request = _format_request(question, revision)
    numbered = revision is not None or pinned_change is not None
    published = numbered or format_request is not None
    anchor = pinned_change[0] if pinned_change else revision[0] if revision else None
    if anchor is not None and anchor >= before:
        return None
    row = db.execute('''SELECT m.id,c.payload FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.role='assistant' AND m.id=COALESCE(?,
            (SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1))
        ''', (sid, anchor, sid, before)).fetchone()
    if not row:
        return None
    mid, raw = row
    context = load_context(raw)
    if not isinstance(context, dict) or context.get(FIELD) is not True or RESUME_CHOICES in context:
        return None
    prior = context.get(UPDATE)
    if pinned_change:
        change = pinned_change[1]
    else:
        change = format_request[1] if format_request else _amendment('更正：' + revision[1] if revision else question)
    compound = _compound_clauses(question) if not published else []
    named_reply = handoff._NAMED_REPLY.fullmatch(question.rstrip('。. ')) if not published else None
    if format_request is None and change is None and (published or not compound and prior is None and not named_reply):
        return None
    validate_saved(db, mid, context, depth=depth + 1)
    target = pending_target(context)
    if target is None and (not published or pinned_change):
        return None
    if target is not None and published and (
            not numbered or format_request or change is None or not can_amend_pending(context)):
        return None
    fields, rows, separator, opening, steps = _table_state(db, mid, context)
    if steps >= _MAX_UPDATES:
        return None
    if published and _later_handoff(db, sid, opening, mid, before):
        return None
    values = dict(rows)
    base = {'parent': mid, 'opening': opening, 'steps': steps + 1, 'fields': fields,
            'rows': [[title, value] for title, value in rows], 'separator': separator}
    published_parent = mid if published and target is None else prior.get('revision_of') if prior else None
    if published_parent is not None:
        base['revision_of'] = published_parent
    if prior and 'format' in prior:
        base.update(format=prior['format'], title_field=prior['title_field'])
    if format_request:
        label = base.get('title_field') or _title_field(db, sid, opening)
        if label is None:
            return None
        base.update(format=format_request[0], title_field=label, format_revision=True)
        if change is None:
            return {**base, 'pending': None}
    stored = prior.get('bundle') if prior else None
    if stored:
        if (confirmed := _resolve_issue(question, stored['issues'][0])) is None:
            return None
        changes, issues = [*stored['staged'], confirmed], stored['issues'][1:]
        target = stored['resume']
    elif compound:
        if (verified := _compound_changes(compound, target, values, fields)) is None:
            return None
        changes, issues = verified
    elif format_request and change['title'] not in values:
        title, field = change['title'], change['field']
        choices = [name for name in values if name.startswith(title)]
        if not choices or field not in fields:
            return None
        changes, issues = [], [{'title': title, 'field': field, 'choices': choices, 'proposal': change}]
    else:
        if change is None and named_reply:
            title, field = named_reply['title'], named_reply['field'].strip('「」')
            if (title, field) != (target['title'], target['field']):
                if title not in values or field not in fields or values[title][field] is not None:
                    return None
                change = _reply_change(question, {'title': title, 'field': field})
        change = change or _reply_change(question, target)
        if prior is None and not published and change is not None and change['action'] == 'reply' and (
                change['title'], change['field']) == (target['title'], target['field']):
            return None  # The established sequential receipt still records replies to the displayed field.
        changes, issues = ([change] if change else []), []
    if (not changes and not issues) or not _verified_changes(changes, values, fields):
        return None
    if issues:
        occupied = {(change['title'], change['field']) for change in changes}
        for issue in issues:
            issue['choices'] = [name for name in issue['choices'] if (name, issue['field']) not in occupied]
            if not issue['choices']:
                return None
        pending = {key: issues[0][key] for key in ('title', 'field')}
        if pending['title'] not in issues[0]['choices'] and issues[0]['proposal'] is not None:
            pending['choices'] = issues[0]['choices']
        return {**base, 'pending': pending, 'bundle': {'resume': target, 'staged': changes, 'issues': issues}}
    for change in changes:
        values[change['title']][change['field']] = change['value']
    pending = target if target and values[target['title']][target['field']] is None else next(
        ({'title': title, 'field': field} for title, values in rows for field in fields if values[field] is None), None)
    result = {'changes': changes} if compound or stored else {'change': changes[0]}
    return {**base, 'pending': pending, **result}


def can_amend_pending(context):
    update = context.get(UPDATE)
    return not update or (not update.get('bundle') and update['steps'] < _MAX_UPDATES)


def pending_targets(context):
    if context.get(FIELD) is not True:
        return []
    if update := context.get(UPDATE):
        first = update['pending']
        if first is None or update.get('bundle'):
            return [first] if first else []
        others = [{'title': title, 'field': field} for title, values in update['rows']
                  for field in update['fields'] if values[field] is None]
        return [first, *(target for target in others if target != first)]
    if snapshot := context.get(handoff.FIELD):
        return snapshot['pending'][len(snapshot['previous']) + 1:] if handoff.next_question(context) else []
    table = plan(context['current_request'], context.get(scoped_named_topics.FIELD))
    return table[3] if table else []


def pending_target(context):
    return next(iter(pending_targets(context)), None)


def answer(context):
    if context.get('image_inputs'):
        return None
    if resume := context.get(RESUME_CHOICES):
        if not resume['matches'] and not resume['more']:
            return '這段對話目前沒有符合的待確認交接。'
        amendment = resume.get('amendment')
        lines = ['請選要套用這筆更正的交接。' if amendment else '請選要接續的交接。']
        if amendment:
            action = '撤回' if amendment['action'] == 'withdraw' else f'改為「{amendment["value"]}」'
            lines.append(f'「{amendment["title"]}」的「{amendment["field"]}」{action}。')
        for choice in resume['matches']:
            target = choice['pending']
            lines.append(f'交接 #{choice["id"]} · {_resume_label(choice)} · 待確認「{target["title"]}」的「{target["field"]}」')
        if resume['more']:
            lines.append('還可能有其他版本。可用「更正交接 #編號」指定其他版本。' if resume.get('amendment')
                         else '還可能有其他版本，可直接指定交接答覆編號。')
        return '\n'.join(lines)
    if update := context.get(UPDATE):
        if bundle := update.get('bundle'):
            issue = bundle['issues'][0]
            title, field = issue['title'], issue['field']
            if title in issue['choices']:
                return f'請確認「{title}」的「{field}」，再一併套用本次補答與更正。'
            options = '、'.join(f'「{name}」' for name in issue['choices'])
            if issue['proposal'] is None:
                return f'請從{options}指定要更正的工作，並確認它的「{field}」。'
            return f'這次「{field}」更正要套用到哪件工作？請從{options}選一件。'
        if update['pending']:
            return handoff._ask(update['pending'])
        title_field = update.get('title_field') if update.get('format') == 'json' else None
        return _render((update['fields'], update['rows'], update['separator'], []), {}, title_field=title_field)
    if snapshot := context.get(handoff.FIELD):
        if not snapshot.get('opening', {}).get(FIELD) or handoff.source_texts(context['current_request'], snapshot) is None:
            return None
        if question := handoff.next_question(context):
            return question
        request = snapshot['opening']['request']
        table = plan(request, snapshot['scope'])
        if table is None or table[3] != snapshot['pending']:
            return None
        return _render(table, updates) if (updates := _reply_values(snapshot)) is not None else None
    from .local_chat_budget import opening_handoff_layout

    if not opening_handoff_layout({key: value for key, value in context.items() if key not in _CONTEXT_METADATA}):
        return None
    table = plan(context['current_request'], context[scoped_named_topics.FIELD])
    if table is not None:
        return handoff._ask(table[3][0]) if table[3] else _render(table, {})
    return None


def validate_origin(db, sid, uid, context, *, depth=0):
    scope = context.get(scoped_named_topics.FIELD)
    if UPDATE in context or RESUME_CHOICES in context:
        user = db.execute("SELECT content FROM messages WHERE id=? AND session_id=? AND role='user'",
                          (uid, sid)).fetchone()
        if user is None or user[0] != context.get('current_request'):
            raise ValueError('交接更正與保存的問題、補答或欄位不符。')
        observed = _capture_reference(db, sid, user[0], uid, depth=depth)
        if observed is None:
            observed = {UPDATE: _capture_update(db, sid, user[0], uid, depth=depth)}
        if observed != {key: context[key] for key in (UPDATE, RESUME_CHOICES) if key in context}:
            raise ValueError('交接更正與保存的問題、補答或欄位不符。')
    if context.get(FIELD) is not True or (scope and not opening_history(db, sid, uid, scope)) or answer(context) is None:
        raise ValueError('交接表格無法逐欄核對使用者原話。')


def validate_saved(db, mid, context, *, depth=0):
    row = db.execute('''SELECT r.session_id,r.user_message_id,r.context_json,m.content
        FROM answer_runs r JOIN messages m ON m.id=r.answer_message_id AND m.session_id=r.session_id
        WHERE r.answer_message_id=? AND r.status='succeeded' AND m.role='assistant' ''', (mid,)).fetchone()
    if (row is None or context.get('answer_origin') != 'local_tool'
            or not isinstance(initial := load_context(row[2]), dict) or initial.get(FIELD) is not True
            or {key: value for key, value in initial.items() if key not in _CONTEXT_METADATA}
            != {key: value for key, value in context.items() if key not in _CONTEXT_METADATA}):
        raise ValueError('保存的本機交接問題或表格與逐欄原話不符。')
    validate_origin(db, row[0], row[1], context, depth=depth)
    if answer(context) != row[3]:
        raise ValueError('保存的本機交接問題或表格與逐欄原話不符。')



def csv_availability(context):
    if context.get(FIELD) is not True:
        return None
    if update := context.get(UPDATE):
        if update.get('bundle') or not any(value is not None for _, values in update['rows'] for value in values.values()):
            return None
    elif handoff.FIELD not in context:
        table = plan(context['current_request'], context.get(scoped_named_topics.FIELD))
        if not table or not any(value is not None for _, values in table[1] for value in values.values()):
            return None
    return 'partial' if pending_target(context) else 'complete'


def _export_entry(db, sid, answer_id):
    row = db.execute("""SELECT r.user_message_id,c.payload
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.answer_message_id=? AND r.status='succeeded'""", (sid, answer_id)).fetchone()
    if row is None or not isinstance(context := load_context(row[1]), dict) or context.get(FIELD) is not True:
        raise ValueError('找不到已核對的本機交接。')
    return row[0], context


def _export_rows(db, sid, answer_id, context):
    revisions = []
    uid, _ = _export_entry(db, sid, answer_id)
    opening = answer_id
    while update := context.get(UPDATE):
        revisions.append((uid, update))
        answer_id = update['parent']
        uid, context = _export_entry(db, sid, answer_id)
    if snapshot := context.get(handoff.FIELD):
        handoff.validate_saved(db, answer_id, context)
        opening = snapshot['opening']['answer_id']
        request, scope = snapshot['opening']['request'], snapshot['scope']
    else:
        scoped_named_topics.validate_saved(db, answer_id, context)
        opening = answer_id
        request, scope = context['current_request'], context[scoped_named_topics.FIELD]
    fields, rows, _, _ = plan(request, scope)
    values, sources = dict(rows), {}
    quantity = next(field for field in fields if field not in ('封條', '地點'))
    for index, topic in enumerate(scope['topics']):
        origins = sources[topic['title']] = {}
        _source_values(topic, quantity, first=index == 0, origins=origins)
    if snapshot:
        replies = [*snapshot['previous'], {**snapshot, 'user_id': uid}]
        for record in replies:
            target = record['target']
            title, field = target['title'], target['field']
            values[title][field] = verified_value(record['reply'], field)
            sources[title][field] = [record['user_id']]
    clarification_sources = []
    for message_id, update in reversed(revisions):
        if update.get('resumed'):
            continue
        if 'bundle' in update:
            clarification_sources.append(message_id)
            continue
        if source := update.get('amendment_source'):
            clarification_sources.append(source)
        changes = update.get('changes', [update['change']] if 'change' in update else [])
        for change in changes:
            title, field = change['title'], change['field']
            values[title][field] = change['value']
            sources[title][field] = [*clarification_sources, message_id]
        clarification_sources.clear()
    return opening, fields, rows, sources


def download_csv(db, sid, answer_id, context, *, historical=False):
    availability = csv_availability(context)
    if not availability or (historical and availability != 'complete'):
        raise ValueError('請先釐清這份交接的補答。')
    validate_saved(db, answer_id, context)
    opening, fields, rows, sources = _export_rows(db, sid, answer_id, context)
    if not historical and _later_handoff(db, sid, opening, answer_id, 2**63 - 1):
        raise ValueError('交接已有較新的版本。請從最新交接下載。')
    if not any(value is not None for _, values in rows for value in values.values()):
        raise ValueError('這份交接還沒有已確認欄位可下載。')
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow((_title_field(db, sid, opening), *fields, '核對狀態', *(f'{field}來源' for field in fields)))
    for title, values in rows:
        # A freely named topic can otherwise become a spreadsheet formula.
        cell_title = "'" + title if title.lstrip().startswith(('=', '+', '-', '@')) or title.startswith(('\t', '\r', '\n')) else title
        missing = [field for field in fields if values[field] is None]
        status = '待確認：' + '、'.join(missing) if missing else '已確認'
        writer.writerow((cell_title, *(values[field] for field in fields), status,
                         *('、'.join(f'訊息 #{mid}' for mid in sources[title].get(field, ())) for field in fields)))
    return stream.getvalue()


def prepare(driver, sid, request, before=None):
    if _SPOKEN_AMENDMENT.fullmatch(request) or _AMENDMENT_SELECTION.fullmatch(request) or resume_request(request):
        from .context import make_context

        with driver.store.connect() as db:
            db.execute('BEGIN')
            reference = _capture_reference(db, sid, request, before or 2**63 - 1)
        if reference is None:
            return None
        context = make_context(request, [], [])
        context.update(reference)
        return context, answer(context), reference.get(UPDATE, {}).get('parent')
    if possible_opening(request):
        context = driver.prepare_context(sid, request, exclude_message_id=before)
        with driver.store.connect() as db:
            db.execute('BEGIN')
            cutoff = before or 2**63 - 1
            if (text := answer(context)) is not None and opening_history(db, sid, cutoff, context[scoped_named_topics.FIELD]):
                return context, text, None
            if boundary := batch_boundary(db, sid, cutoff):
                scope = scoped_named_topics.capture(db, sid, request, cutoff, after_handoff=boundary)
                if scope and opening_history(db, sid, cutoff, scope):
                    context[scoped_named_topics.FIELD] = scope
                    if (text := answer(context)) is not None:
                        return context, text, None
    else:
        revision = is_published_revision(request)
        short = request.removesuffix('。').removesuffix('.').rstrip()
        short_reply = len(request) <= handoff._MAX_NAMED_REPLY and (
            _amendment(request) is not None or handoff._NAMED_REPLY.fullmatch(short)
            or any(handoff._value(request, field) for field in ('件數', '份數', '數量', '地點', '封條')))
        if not (revision or short_reply or _compound_clauses(request) or _WORK_LABEL.fullmatch(short)):
            return None
        with driver.store.connect() as db:
            db.execute('BEGIN')
            if update := _capture_update(db, sid, request, before or 2**63 - 1):
                from .context import make_context

                context = make_context(request, [], [])
                context[UPDATE] = update
                return context, answer(context), update['parent']
            snapshot = handoff.capture(db, sid, request, before or 2**63 - 1) if short_reply and not revision else None
        if snapshot and snapshot.get('opening', {}).get(FIELD):
            from .context import make_context

            context = make_context(request, [], [])
            context[handoff.FIELD] = snapshot
            if (text := answer(context)) is not None:
                return context, text, snapshot['parent']['answer_id']
    return None


def deliver(store, sid, context, text, cancel, draft, retry=None):
    from uuid import uuid4

    from . import answer_runs
    from .engine import EngineError
    from scripts.learning.runtime import chat_timing, report_chat_stage

    run = uuid4().hex
    request = context['current_request']
    context[FIELD] = True
    with answer_runs.lease(store, run):
        if cancel.is_set():
            raise EngineError('已停止這次回答。', 'cancelled')
        uid = answer_runs.begin(store, sid, run, request, context, retry, draft=draft)
        try:
            report_chat_stage('chat_finalizing')
            if cancel.is_set():
                raise EngineError('已停止這次回答。', 'cancelled')
            mid = answer_runs.finish(store, run, text, context, [], origin='local_tool', timing=chat_timing())
        except Exception as exc:
            answer_runs.fail(store, run, getattr(exc, 'code', 'unexpected_error'), timing=chat_timing())
            raise
    return {'id': mid, 'content': text, 'run_id': run, 'user_message_id': uid}
