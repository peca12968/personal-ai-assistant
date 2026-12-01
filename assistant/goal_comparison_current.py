"""Recover scoped user decisions when a pinned comparison is used for current work."""

import csv
import hashlib
from io import StringIO
import json
import re

from . import goal_chat_fields, goal_comparison_handoff as handoff, goal_comparison_prose
from . import goal_conversation, goal_guidance_sources, goal_partials, goal_reply_sources
from . import artifact_names, artifacts
from .acceptance import strict_json


KEY = 'comparison_current_fields'
CHOICE_VERSIONS = (2, 3, 4)
CHOICE_MARK = 'pinned_comparison_choice_v1'
EXPORT_MARK = 'pinned_comparison_object_v1'
CSV_EXPORT_MARK = 'pinned_comparison_csv_v1'
EXPORT_ASK_MARK = 'pinned_comparison_export_withdrawal_v1'
RESOLVED_KEY = 'resolved_current_comparison'
GUIDANCE = (
    'comparison_current_fields 是依目標指定的回答與欄位，查到建立工作時的現行比較資料。'
    'rows 中的 original 是原比較仍適用的欄值，來源為指定回答；confirmed 是使用者後來確認的欄值，'
    'source 的 message_id 與 quote 是實際使用者原文。withdrawn 表示舊值已撤回，須等待重新確認。'
    'conflicted 表示同一則更正有互斥指示。alternatives 保留各值和原話。只針對有衝突的欄位詢問定案。'
    '針對仍缺的項目提問，保留其他有效欄。比較原文中的舊值只供回顧。'
    '本工作開始後使用者已正式補答或更正時，依本工作的較新資料更新相應欄位。'
    'resolved_current_comparison 是已依保存的選擇題核對過的本工作現況。採用已選定的欄值及補充引用，繼續原工作。'
    '來源引用使用實際訊息編號與所核對的欄位。不要把對話來源當成文件來源。'
)
_RAW_QUOTES = '*\x60「」『』“” '
_CHANGE = r'(?:重新|現已|現在)?(?:正式確認|已確認|正式更正)'
_BE = r'(?:為|是|[:：])'
_GROUP_HEADER = re.compile(r'^正式更正\s*(?P<field>.+?)(?:的)?(?:舊比較|比較(?:結果|表)?)$')
_UNCONFIRMED = re.compile(r'^(?:建議|提議|暫定|假設|如果|可能)|(?:的話|尚待確認|待確認|才採用)$'
                          r'|[（(]\s*(?:若|如果|除非|暫定|尚待)')
_DISCARD_OLD = re.compile(r'(?:原本|先前|過去|之前|原先)的(?:位置|欄值|值|紀錄|資料|結果|安排|版本)'
                          r'(?:不可|不能|不得|不要)再(?:用|使用|採用|沿用)')
_ASK_MISSING = re.compile(r'(?:(?:請)?(?:交付|整理|列出)(?:現行|目前)(?:的)?(?:結果|欄值),\s*)?'
                          r'(?:缺的只問缺項|只問(?:缺項|需要確認的欄位)|有衝突(?:時)?先(?:問|詢問|確認))')
_JSON_OBJECT = re.compile(r'(?:請\s*)?(?:輸出|交付)\s*JSON\s*物件[，,]\s*鍵為方案名稱[，,]\s*值為現行欄值', re.I)
_CSV_COLUMNS = ('方案名稱', '現行欄值')
_CSV_LABEL = r'「(?:方案名稱|現行欄值|來源)」'
_CSV_SEPARATOR = r'(?:、|[，,]\s*|與|和)'
_CSV_LAYOUT = re.compile(r'(?:請\s*)?(?:輸出|交付)\s*CSV[，,]\s*欄序(?:為|是)\s*'
                         rf'(?P<columns>{_CSV_LABEL}(?:{_CSV_SEPARATOR}{_CSV_LABEL}){{1,2}})', re.I)
_CURRENT_VALUES = re.compile(r'(?:請\s*)?(?:交付|整理|列出)(?:現行|目前)(?:的)?(?:結果|欄值)')
_CONDITIONAL_VALUE = re.compile(r'(?:若|如果|倘若|除非|等到|待).+(?:才|再)(?:採用|執行|更新|更正|改.+)$')
_CONFIRMED_REPLY = re.compile(r'已確認為「(?P<value>[^「」\r\n]{1,160})」(?:。)?')
_EXPORT_COMMA = re.compile(artifact_names._GUIDANCE_PREFIX.pattern + r'|\s*(?:重新)?正式(?:確認|更正|撤回)', re.I)
_EXPORT_PROPOSAL = re.compile(r'(?:暫定|未採用)?提案[：:]\s*.+[，,]\s*(?:尚待確認|尚未採用)')
_CANCEL_EXPORT_NOTE = re.compile(r'(?:請\s*)?(?:正式)?撤回補充\s*(?P<citation>\[更正#[1-9][0-9]*\])')
_INDEPENDENT_FORMAL = re.compile(r'\s*(?:另外|另行)(?:\s*[，,])?\s*'
                                 r'(?=(?:重新)?正式(?:確認|更正|撤回|改為|改成))')
_LOCAL_PROPOSAL = re.compile(r'這(?:只是|僅是|僅為)(?:提案|草案|假設)')
_COLLECTIVE_QUALIFIER = re.compile(r'\s*(?:(?:以上|以下|上述|前述)(?:兩項|兩筆)?|這兩[項筆]|本次比較)'
                                  r'(?:都|均|皆|全|一律)?(?:只[是供]|僅[是供為]|等|要等|須等|需等|待|須待|尚未)')
_MIXED_COMMA = re.compile(_INDEPENDENT_FORMAL.pattern + '|' + _COLLECTIVE_QUALIFIER.pattern)
_EXPORT_DECISION_COMMA = re.compile(_EXPORT_COMMA.pattern + '|' + _MIXED_COMMA.pattern, re.I)
_CONDITIONAL_OR_EXAMPLE = re.compile(r'^(?:若|如果|假如|倘若|只要|除非|一旦|等到|直到|假設|'
                                     r'例如|譬如|比方說|舉例|範例|示例|(?:請\s*)?(?:引述|引用|照抄)|提議|建議|暫定|可能)')


def _initial_rows(row, names, dimension):
    columns = {}
    for header, data in handoff._table_orientations(row['content']):
        if not handoff._covers_cells(header, data, names, {dimension}):
            continue
        index = [goal_comparison_prose.dimension_key(cell) for cell in header].index(dimension, 1)
        current = {handoff._table_name(cells[0]): (cells[0].strip(_RAW_QUOTES), cells[index].strip())
                   for cells in data if handoff._table_name(cells[0]) in names}
        if columns and columns != current:
            raise ValueError('指定比較對同一欄位提供不同值，請指定要查核的比較。')
        columns = current
    return columns


def _field_patterns(names, dimension):
    patterns = {}
    for name in names:
        subject = handoff._scope_label(name)
        field = handoff._scope_label(dimension)
        scoped = rf'{subject}\s*的\s*{field}'
        patterns[name] = (
            handoff._withdrawal_pattern(name, dimension),
            re.compile(rf'^(?:{_CHANGE}\s*{scoped}\s*{_BE}|{scoped}\s*{_CHANGE}\s*{_BE}|'
                       rf'正式改(?:為|成)\s*{scoped}\s*{_BE})\s*(?P<value>[^，,]+)$', re.I),
            re.compile(rf'^{subject}\s*(?:的)?(?:原本|原先|先前)的(?P<previous>[^，,]+?)(?:取消|撤回)'
                       rf'\s*[，,]\s*正式改(?:為|成)\s*(?P<value>[^，,]+)$', re.I),
        )
    return patterns


def _user_changes(db, sid, after, through):
    return db.execute("""
        SELECT id, content FROM messages
        WHERE session_id=? AND role='user' AND id>? AND id<=? AND length(content)<=?
            AND (instr(content,'撤回') OR instr(content,'確認') OR instr(content,'正式更正')
                 OR instr(content,'正式改為') OR instr(content,'正式改成'))
            AND id NOT IN (SELECT message_id FROM local_memory_messages)
        ORDER BY id
        """, (sid, after, through, goal_conversation.PER_MESSAGE))


def _decision_clauses(text, version, *, comma_before=None):
    clauses = goal_guidance_sources.standalone_clauses(text, comma_before=(comma_before or _MIXED_COMMA) if version >= 3 else None)
    proposals = [(index, goal_chat_fields.label_key(clause)) for index, (_, clause, inquiry) in enumerate(clauses)
                 if not inquiry and handoff._TENTATIVE.match(goal_chat_fields.label_key(clause))]
    if version < 3:
        if not proposals:
            yield from ((clause, clause, inquiry) for _, clause, inquiry in clauses)
        return
    if (any(not _LOCAL_PROPOSAL.fullmatch(clause) for _, clause in proposals)
            or any(not inquiry and _COLLECTIVE_QUALIFIER.match(clause) for _, clause, inquiry in clauses)):
        return
    last_proposal = proposals[-1][0] if proposals else -1
    conditional = False
    end = 0
    for index, (start, clause, inquiry) in enumerate(clauses):
        linked = re.fullmatch(r'\s*[，,]\s*', text[end:start]) is not None
        conditional = (linked and conditional) or bool(_CONDITIONAL_OR_EXAMPLE.match(clause))
        end = start + len(clause)
        independent = _INDEPENDENT_FORMAL.match(clause)
        if conditional or index <= last_proposal or last_proposal >= 0 and independent is None:
            continue
        yield clause, clause[independent.end():] if independent else clause, inquiry


def _apply_message(rows, message_id, text, patterns, dimension, version):
    scope_quote = None
    changes = {}

    def record(name, status, value, source):
        change = {'status': status, 'value': value, 'source': source}
        if version == 1:
            rows[name].update(change)
        else:
            changes.setdefault(name, {}).setdefault((status, value), change)

    for original, clause, inquiry in _decision_clauses(text, version):
        if inquiry or clause.endswith(('嗎', '呢')):
            continue
        normalized = goal_chat_fields.label_key(clause)
        if heading := _GROUP_HEADER.fullmatch(normalized):
            scope_quote = original if goal_comparison_prose.dimension_key(heading['field']) == dimension else None
            continue
        prefix, comma, suffix = normalized.partition(',')
        withdrawal_text = prefix.rstrip() if comma and _DISCARD_OLD.fullmatch(suffix.strip()) else normalized
        for name, (withdrawal, confirmation, group_change) in patterns.items():
            source = {'kind': 'user', 'message_id': message_id, 'quote': original}
            withdrawn = withdrawal.match(normalized) if version == 1 else withdrawal.fullmatch(withdrawal_text)
            if withdrawn:
                record(name, 'withdrawn', None, source)
                continue
            match = confirmation.fullmatch(clause)
            if not match and scope_quote and (grouped := group_change.fullmatch(clause)):
                previous = rows[name]['value']
                if previous is not None and handoff._table_name(grouped['previous']) == handoff._table_name(previous):
                    match = grouped
                    source['scope_quote'] = scope_quote
            if match:
                value = match['value'].strip()
                if handoff._UNFILLED.match(handoff._table_name(value)) or _UNCONFIRMED.search(value):
                    continue
                record(name, 'confirmed', value, source)
    for name, choices in changes.items():
        first, *others = choices.values()
        row = rows[name]
        if others:
            row.update(status='conflicted', value=None, source=first['source'], alternatives=[
                {'value': choice['value'], 'source': choice['source']} for choice in (first, *others)])
        else:
            row.pop('alternatives', None)
            row.update(first)


def capture(db, sid, objective, messages, *, version=None):
    pin = handoff._pinned_answer(objective)
    if not pin or not messages or not any(handoff._CURRENT.match(clause) for clause in handoff._authority_clauses(objective)):
        return None
    names, dimensions = handoff._named_scope(objective, handoff._PINNED, 5)
    if len(names) != 2 or len(dimensions) != 1:
        return None
    if version is None or version >= 4:
        formatted = any(not inquiry and (_JSON_OBJECT.fullmatch(clause) or _CSV_LAYOUT.fullmatch(clause))
                        for _, clause, inquiry in goal_guidance_sources.standalone_clauses(objective))
        if version == 4 and not formatted:
            return None
        if version is None:
            version = 4 if formatted else 3
    completed = handoff._completed(db, sid, pin)
    if not completed:
        return None
    row, context = completed
    through = messages[-1]['message_id']
    if (row['id'] > through or not handoff._reference(row, 5)
            or not handoff._comparison_subjects(row['request']) or handoff._work_fields(db, sid, row, context)):
        return None
    if any(handoff._TENTATIVE.match(clause) for clause in handoff._authority_clauses(row['request'])):
        return None
    dimension, = dimensions
    initial = _initial_rows(row, names, dimension)
    if not initial:
        return None
    rows = {name: {'option': label, 'field': dimension, 'status': 'original', 'value': value,
                   'source': {'kind': 'answer', 'message_id': pin}}
            for name, (label, value) in initial.items()}
    patterns = _field_patterns(names, dimension)
    for message_id, content in _user_changes(db, sid, row['user_id'], through):
        _apply_message(rows, message_id, content, patterns, dimension, version)
    return {'version': version, 'answer_id': pin, 'through_message_id': through, 'rows': list(rows.values())}


def validate(db, sid, objective, messages, saved):
    version = saved.get('version') if isinstance(saved, dict) else None
    verified = capture(db, sid, objective, messages, version=version) if type(version) is int and version in (1, *CHOICE_VERSIONS) else None
    if verified is None or goal_conversation.digest(saved) != goal_conversation.digest(verified):
        raise ValueError('比較現行欄值快照與指定回答或使用者來源不符。')


def choice_question(rows, version):
    statuses = ('conflicted', 'withdrawn') if version >= 4 else ('conflicted',)
    pending = next((row for row in rows if row['status'] in statuses), None)
    if pending is None:
        return None, None
    label = f'「{pending["option"]}」的「{pending["field"]}」'
    if pending['status'] == 'withdrawn':
        question = f'{label}已撤回。請補上目前的正式定案，格式為 已確認為「新值」。'
    else:
        values = [choice['value'] for choice in pending['alternatives']]
        if len(values) != 2 or any(value is None for value in values):
            return None, None
        question = f'{label}請選第一個「{values[0]}」或第二個「{values[1]}」。'
    if len(question) > 800:
        return None, None
    partial = '\n'.join(f'「{row["option"]}」的「{row["field"]}」已核對為「{row["value"]}」。'
                        for row in rows if row['value'] is not None)
    args = {'question': question, **({'partial_result': partial} if 0 < len(partial) <= goal_partials.MAX_CHARS else {})}
    note = '只確認已撤回的比較欄位。' if pending['status'] == 'withdrawn' else '只確認有衝突的比較欄位。'
    return pending, {'tool': 'ask', 'args': args, 'note': note}


def choice_index(answer, options):
    exact = answer.strip()
    index = {'第一個': 0, '第一筆': 0, '前者': 0, '第二個': 1, '第二筆': 1, '後者': 1}.get(exact.rstrip('。'))
    values = {i for i, option in enumerate(options) if option['value'] == exact}
    if index is not None:
        values.add(index)
    return next(iter(values)) if len(values) == 1 else None


def apply_checked_reply(row, reply):
    if row['status'] == 'withdrawn':
        match = _CONFIRMED_REPLY.fullmatch(reply['answer'].strip())
        value = match['value'].strip() if match else ''
        if (not value or _UNCONFIRMED.search(value) or _CONDITIONAL_VALUE.search(value)
                or handoff._UNFILLED.match(handoff._table_name(value))):
            return
        row['value'] = value
    else:
        index = choice_index(reply['answer'], row['alternatives'])
        if index is None:
            return
        row.update(row.pop('alternatives')[index])
    row.update(status='confirmed', resolution={key: reply[key] for key in ('answer', 'ask_sequence', 'citation', 'sha256')})


def nonbinding_export_proposal(text):
    clauses = goal_guidance_sources.standalone_clauses(text)
    return len(clauses) == 1 and not clauses[0][2] and _EXPORT_PROPOSAL.fullmatch(clauses[0][1]) is not None


def explicitly_ask_missing(objective, guidance_sources, *, export=False):
    guidance = (source['content'] for source in guidance_sources)
    if export:
        guidance = (text for text in guidance if not nonbinding_export_proposal(text))
    return (any(_ASK_MISSING.fullmatch(clause) for clause in handoff._authority_clauses(objective))
            and not any('待確認' in clause or '不用問' in clause or '不必問' in clause
                        for text in (objective, *guidance)
                        for clause in handoff._authority_clauses(text)))


def reviewed_choices(snapshot, steps, reply_sources):
    if not snapshot or snapshot['version'] not in CHOICE_VERSIONS:
        if any(CHOICE_MARK in step['observation'] for step in steps):
            raise ValueError('比較欄位提問缺少已核對的比較來源。')
        return None, None, None
    rows = [dict(row) for row in snapshot['rows']]
    answers = {row['ask_sequence']: row for row in reply_sources}
    for step in steps:
        observation = step['observation']
        if CHOICE_MARK not in observation:
            continue
        pending, action = choice_question(rows, snapshot['version'])
        if (action is None or step['action'] != action or observation.get('question') != action['args']['question']
                or observation[CHOICE_MARK] != goal_conversation.digest([snapshot, action])):
            raise ValueError('比較欄位的提問與已核對選項不符。')
        if reply := answers.get(step['sequence']):
            apply_checked_reply(pending, reply)
    _, action = choice_question(rows, snapshot['version'])
    checked = {**snapshot, 'rows': rows} if any('resolution' in row for row in rows) else None
    return checked, action, goal_conversation.digest([snapshot, action]) if action else None


def withdrawal_binding(row):
    return goal_conversation.digest([row['option'], row['field'], row['source']])


def first_export_write(steps):
    return next((step['sequence'] for step in steps if step['action']['tool'] == 'write_artifact'
                 and (EXPORT_MARK in step['observation'] or CSV_EXPORT_MARK in step['observation'])), None)


def has_export_withdrawal(rows, guidance, first_write):
    patterns = [handoff._withdrawal_pattern(row['option'], row['field']) for row in rows]
    return any(pattern.fullmatch(goal_chat_fields.label_key(clause))
               for note in guidance if note['steps_seen'] >= first_write
               for _, clause, inquiry in _decision_clauses(note['content'], 4, comma_before=_EXPORT_DECISION_COMMA) if not inquiry
               for pattern in patterns)


def cancelling_export_note(guidance, unresolved):
    for note in guidance:
        if note['notes_start'] <= unresolved['notes_start']:
            continue
        clauses = goal_guidance_sources.standalone_clauses(note['content'])
        if len(clauses) == 1 and not clauses[0][2] and (match := _CANCEL_EXPORT_NOTE.fullmatch(clauses[0][1])):
            if match['citation'] == unresolved['citation']:
                return note
    return None


def export_updates(rows, filename, extension, guidance, reply_sources, steps, first_write):
    """Apply complete, independent changes to the already bound fields and filename."""
    patterns = _field_patterns([row['option'] for row in rows], rows[0]['field'])
    selected_replies = {row['resolution']['ask_sequence'] for row in rows if 'resolution' in row}
    latest_reply = max((reply['notes_start'] for reply in reply_sources if reply['ask_sequence'] in selected_replies), default=-1)
    questions = {step['sequence']: step['observation'][EXPORT_ASK_MARK] for step in steps
                 if EXPORT_ASK_MARK in step['observation']}
    events = [(note['notes_start'], note, None) for note in guidance]
    events += [(reply['notes_start'], reply, questions[reply['ask_sequence']]) for reply in reply_sources
               if reply['ask_sequence'] in questions]
    name_source = None
    for position, note, binding in sorted(events, key=lambda event: event[0]):
        if binding is not None:
            pending = next((row for row in rows if row['status'] == 'withdrawn'
                            and withdrawal_binding(row) == binding), None)
            if pending is not None:
                apply_checked_reply(pending, note)
            continue
        content = note['content']
        after_write = first_write is not None and note['steps_seen'] >= first_write
        if after_write and nonbinding_export_proposal(content):
            continue
        if position < latest_reply:
            return None, None, note
        standalone = artifact_names.declaration(content, only=True)
        clauses = ([(standalone['start'], standalone['quote'], False)] if standalone else
                   goal_guidance_sources.standalone_clauses(content, comma_before=_EXPORT_COMMA))
        if not 1 <= len(clauses) <= len(rows) + 1:
            return None, None, note
        renamed = False
        updated = set()
        for start, quote, inquiry in clauses:
            if inquiry:
                return None, None, note
            if declaration := standalone or artifact_names.declaration(quote, only=True):
                filename = declaration['filename']
                if renamed or not filename.casefold().endswith(extension):
                    return None, None, note
                renamed = True
                name_source = {'filename': filename, 'quote': quote, 'start': start, 'end': start + len(quote),
                               'citation': note['citation']}
                continue
            found = [(row, match['value'].strip()) for row in rows
                     if (match := patterns[row['option']][1].fullmatch(quote))]
            if after_write:
                normalized = goal_chat_fields.label_key(quote)
                found += [(row, None) for row in rows if patterns[row['option']][0].fullmatch(normalized)]
            if len(found) != 1:
                return None, None, note
            row, value = found[0]
            if row['option'] in updated:
                return None, None, note
            updated.add(row['option'])
            if value is None:
                row.pop('resolution', None)
            elif (not value or _UNCONFIRMED.search(value) or _CONDITIONAL_VALUE.search(value)
                  or handoff._UNFILLED.match(handoff._table_name(value))):
                return None, None, note
            row.update(status='withdrawn' if value is None else 'confirmed', value=value, source={
                       'kind': 'withdrawal' if value is None else 'guidance', 'quote': quote,
                       'citation': note['citation'], 'sha256': note['sha256']})
    return filename, name_source, None


def export_source(row):
    source = row['source']
    if source['kind'] == 'guidance':
        return source['citation']
    if resolution := row.get('resolution'):
        return resolution['citation']
    label = {'answer': '回答', 'user': '使用者訊息'}[source['kind']]
    return f'{label} #{source["message_id"]}'


def export_file(objective, resolved, guidance=(), reply_sources=(), *, steps=()):
    if not resolved or resolved['version'] not in CHOICE_VERSIONS or any(
                              row['status'] not in ('confirmed', 'original') or not row['value']
                              or handoff._UNFILLED.match(handoff._table_name(row['value']))
                              for row in resolved['rows']):
        return None
    clauses = goal_guidance_sources.standalone_clauses(objective)
    if len(clauses) not in (5, 6) or any(inquiry for _, _, inquiry in clauses):
        return None
    carry, scope, *requests, layout, name = (clause for _, clause, _ in clauses)
    focus = handoff._NAMED_FOCUS.match(scope)
    reference = handoff._PINNED.fullmatch(carry)
    declaration = artifact_names.declaration(name, only=True)
    if declaration is None and re.fullmatch(r'交付「[^」]+」', name):
        declaration = artifact_names.declaration('請' + name, only=True)
    if reference is None or int(reference['id']) != resolved['answer_id'] or not focus or not declaration:
        return None
    filename = declaration['filename']
    columns = None
    if _JSON_OBJECT.fullmatch(layout) and filename.casefold().endswith('.json'):
        marker, extension = EXPORT_MARK, '.json'
    elif (csv_layout := _CSV_LAYOUT.fullmatch(layout)) and filename.casefold().endswith('.csv'):
        marker, extension = CSV_EXPORT_MARK, '.csv'
        columns = re.findall(r'「([^」]+)」', csv_layout['columns'])
        expected = set(_CSV_COLUMNS) if len(columns) == 2 else {*_CSV_COLUMNS, '來源'}
        if set(columns) != expected:
            return None
    else:
        return None
    names, field = goal_comparison_prose.quoted_pair_scope(scope[focus.end():])
    if (names != {handoff._table_name(row['option']) for row in resolved['rows']}
            or field != resolved['rows'][0]['field']):
        return None
    current = goal_chat_fields.label_key(requests[0])
    if (not _CURRENT_VALUES.match(current) or not (_CURRENT_VALUES.fullmatch(current) or _ASK_MISSING.fullmatch(current))
            or len(requests) > 1 and not _ASK_MISSING.fullmatch(goal_chat_fields.label_key(requests[1]))):
        return None
    steps = steps if resolved['version'] >= 4 else ()
    first_write = first_export_write(steps)
    active_guidance = guidance
    while True:
        rows = [dict(row) for row in resolved['rows']]
        name, name_source, unresolved = export_updates(rows, filename, extension, active_guidance, reply_sources,
                                                       steps, first_write) if active_guidance else (filename, None, None)
        if unresolved is None:
            filename = name
            break
        if first_write is None or not has_export_withdrawal(rows, active_guidance, first_write):
            return None
        includes_withdrawal = has_export_withdrawal(rows, (unresolved,), first_write)
        cancellation = None if includes_withdrawal else cancelling_export_note(active_guidance, unresolved)
        if cancellation is None:
            citation = unresolved['citation']
            notice = f'比較有欄位已撤回。交付前請核對 {citation}。'
            if not includes_withdrawal:
                notice += f'若要撤回該則補充，請寫「撤回補充 {citation}」。'
            return {'marker': EXPORT_ASK_MARK, 'ask': None, 'notice': notice}
        excluded = {unresolved['citation'], cancellation['citation']}
        active_guidance = [note for note in active_guidance if note['citation'] not in excluded]
    pending, action = choice_question(rows, resolved['version'])
    if pending is not None and pending['status'] == 'withdrawn':
        ask = action if explicitly_ask_missing(objective, active_guidance, export=True) else None
        return {'marker': EXPORT_ASK_MARK, 'source': withdrawal_binding(pending), 'ask': ask}
    if columns:
        output = StringIO(newline='')
        writer = csv.writer(output)
        writer.writerow(columns)
        for row in rows:
            cells = dict(zip(_CSV_COLUMNS, (row['option'], row['value']), strict=True))
            if '來源' in columns:
                cells['來源'] = export_source(row)
            writer.writerow([cells[column] for column in columns])
        content = output.getvalue()
    else:
        content = json.dumps({row['option']: row['value'] for row in rows}, ensure_ascii=False, indent=2) + '\n'
    data = artifacts.payload(filename, content)
    evidence = [objective, {**resolved, 'rows': rows}, filename, content]
    if guidance:
        evidence.append([row['sha256'] for row in guidance])
    return {'filename': filename, 'content': content, 'sha256': hashlib.sha256(data).hexdigest(), 'name_source': name_source,
            'marker': marker,
            'has_reply': any('resolution' in row for row in rows), 'source': goal_conversation.digest(evidence)}


def export_action(export, steps):
    if export['marker'] == EXPORT_ASK_MARK:
        return export['ask']
    name = export['filename']
    if any(step['action']['tool'] == 'write_artifact' and step['observation'].get(export['marker']) == export['source']
           for step in steps):
        return {'tool': 'deliver', 'args': {'filenames': [name], 'report': f'已核對現行欄值並交付「{name}」。'},
                'note': '交付已核對的現行比較。'}
    note = ('依已核對的比較欄值建立 CSV。' if export['marker'] == CSV_EXPORT_MARK else
            '依比較欄值及補答原文建立 JSON。' if export['has_reply'] else '依已核對的比較欄值建立 JSON。')
    return {'tool': 'write_artifact', 'args': {'filename': name, 'content': export['content']}, 'note': note}


def validate_steps(db, gid, objective, snapshot):
    marked = list(db.execute('''SELECT sequence, action_json, observation_json FROM autonomous_steps
        WHERE goal_id=? AND (json_type(observation_json,?) IS NOT NULL OR json_type(observation_json,?) IS NOT NULL
                            OR json_type(observation_json,?) IS NOT NULL OR json_type(observation_json,?) IS NOT NULL)
        ORDER BY sequence''', (gid, '$.' + CHOICE_MARK, '$.' + EXPORT_MARK, '$.' + CSV_EXPORT_MARK, '$.' + EXPORT_ASK_MARK)))
    if not marked:
        return
    notes, = db.execute('SELECT notes FROM autonomous_goals WHERE id=?', (gid,)).fetchone()
    replies = goal_reply_sources.read(db, gid, notes, include_positions=True)
    steps = [{'sequence': sequence, 'action': strict_json(action), 'observation': strict_json(obs)}
             for sequence, action, obs in marked]
    reviewed_choices(snapshot, steps, replies)
    guidance = ()
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='autonomous_guidance_sources'").fetchone():
        count, = db.execute('SELECT count(*) FROM autonomous_steps WHERE goal_id=?', (gid,)).fetchone()
        guidance = goal_guidance_sources.read(db, gid, notes, count)
    for index, step in enumerate(steps):
        observation = step['observation']
        formats = {marker for marker in (EXPORT_MARK, CSV_EXPORT_MARK, EXPORT_ASK_MARK) if marker in observation}
        if not formats:
            continue
        prior = steps[:index]
        resolved, _, _ = reviewed_choices(snapshot, prior, replies)
        available = goal_guidance_sources.prior_sources(guidance, step['sequence'])
        export = export_file(objective, resolved or snapshot, available, replies, steps=prior)
        action = step['action']
        if formats == {EXPORT_ASK_MARK}:
            if (not export or export['marker'] != EXPORT_ASK_MARK or not export['ask']
                    or action != export_action(export, prior)
                    or observation.get('question') != action['args']['question']
                    or observation[EXPORT_ASK_MARK] != export['source']):
                raise ValueError('撤回比較欄位的提問與已核對原文不符。')
            continue
        label = 'CSV' if formats == {CSV_EXPORT_MARK} else 'JSON'
        if (export is None or formats != {export['marker']} or observation[export['marker']] != export['source']
                or action != export_action(export, prior)):
            raise ValueError(f'比較 {label} 與已核對的現行欄值或交付順序不符。')
        actual = [observation.get('artifact')] if action['tool'] == 'write_artifact' else observation.get('artifacts', [])
        saved = db.execute('SELECT name,content,sha256 FROM autonomous_artifacts WHERE goal_id=? AND file_key=?',
                           (gid, export['filename'].casefold())).fetchone()
        if (len(actual) != 1 or not isinstance(entry := actual[0], dict)
                or (entry.get('name'), entry.get('sha256')) != (export['filename'], export['sha256'])
                or saved is None or tuple(saved) != (export['filename'], export['content'], export['sha256'])):
            raise ValueError(f'比較 {label} 的保存位元組與核對結果不一致。')


def describe(saved):
    lines = [f'現行比較 · 以回答 #{saved["answer_id"]} 的欄位為範圍。']
    for row in saved['rows']:
        value = row['value']
        if row['status'] == 'conflicted':
            values = '、'.join(choice['value'] if choice['value'] is not None else '撤回' for choice in row['alternatives'])
            value = f'更正有衝突，待確認（{values}）'
        elif value is None:
            value = '已撤回，待確認'
        lines.append(f'{row["option"]} · {row["field"]} · {value}（來源 #{row["source"]["message_id"]}）')
    return '\n'.join(lines)
