"""One-line handoffs from explicit formal records in the same conversation."""

import re

from . import current_chat_field, line_handoff_speech as speech, local_answer_receipts, withdrawn_choice as records


_LAYOUT_LEAD = (
    r'(?:請)?(?:(?:幫我)?留|(?:幫|給|替|為)(?:接班|值班|輪值)(?:的人|的同事|人員|同事|人)留|'
    r'(?:只)?(?:交|回|列出|輸出))'
)
_LAYOUT_BODY = (
    r'一行[ \t]*「(?P<layout>[^「」。，；？！\r\n]{6,240})」。[ \t]*'
    r'(?:如果|若)(?P<missing>[^「」。，；？！\r\n]{2,24}?)'
    r'(?:尚未確認|還沒確認|未確認|未定案|仍待確認)[，,][ \t]*(?:就)?只問'
    r'「(?P<question>[^「」\r\n]{2,100}[？?])」[。.]?'
)
LAYOUT = re.compile(_LAYOUT_LEAD + _LAYOUT_BODY)
SHORT_LAYOUT = re.compile(rf'(?:{_LAYOUT_LEAD}|(?:請)?給(?:印務|場務|庫務|總務|承辦人|值班台)留){_LAYOUT_BODY}')
SCOPE = r'(?P<item>[^「」｜／|/\r\n\x00-\x1f]{1,48})'
FIELD = r'(?P<field>[\u3400-\u9fff]{2,20}?)'
VALUE = r'(?P<value>[^「」｜／|/\r\n\x00-\x1f]{1,100})'
FIELD_PREFIX = rf'「{SCOPE}」的{FIELD}'
RETAIN = re.compile(rf'{FIELD_PREFIX}(?:維持原值|照舊|照原)[。.]')
REAFFIRM = re.compile(rf'{FIELD_PREFIX}(?:仍採用|仍使用)「{VALUE}」[。.]')
POLICY = 'current_chat_line_delivery_v1'
SPEECH_POLICY = 'current_chat_line_delivery_v2'
SHORTHAND_POLICY = 'current_chat_line_delivery_v3'
CHOICE_POLICY = 'current_chat_line_delivery_v4'
CHOICE_REPLY_POLICY = 'current_chat_line_choice_reply_v1'
MULTI_CHOICE_POLICY = 'current_chat_line_delivery_v5'
MULTI_CHOICE_REPLY_POLICY = 'current_chat_line_choice_reply_v2'
REAPPROVAL_POLICY = 'current_chat_line_delivery_v6'
VALUE_REAPPROVAL_POLICY = 'current_chat_line_delivery_v7'
REPLY_POLICIES = (CHOICE_REPLY_POLICY, MULTI_CHOICE_REPLY_POLICY)
CHOICE_POLICIES = (CHOICE_POLICY, MULTI_CHOICE_POLICY, MULTI_CHOICE_REPLY_POLICY)
OPENING_POLICIES = (POLICY, SPEECH_POLICY, SHORTHAND_POLICY, CHOICE_POLICY, MULTI_CHOICE_POLICY,
                    REAPPROVAL_POLICY, VALUE_REAPPROVAL_POLICY)
POLICIES = (*OPENING_POLICIES, *REPLY_POLICIES)
STATEMENTS = (records._REGISTERED, records._CONFIRMED_CHANGE, records._PROPOSAL,
              records._WITHDRAWAL, records._UNDECIDED, RETAIN, REAFFIRM)
CONFLICTS = (records._CONFLICT, records._JOB_LIVE_PAIR)
FORMAL_ACTIONS = dict(zip(STATEMENTS, ('register', 'replace', 'proposal', 'withdraw', 'undecided', 'retain', 'reaffirm'),
                          strict=True))
SEPARATORS = '｜／|/'
MAX_MESSAGES = 48
MAX_BYTES = 16_384
MAX_CHOICE_REPLIES = current_chat_field.MAX_FOLLOWUPS
ERROR = '單行交接的內容或對話來源不符。'
PARENT_CHANGED = '單行交接的選項已變更，請重新核對目前的待答問題。'


def contract(question, *, policy=POLICY):
    layout = SHORT_LAYOUT if policy in (SHORTHAND_POLICY, *CHOICE_POLICIES, REAPPROVAL_POLICY,
                                       VALUE_REAPPROVAL_POLICY) else LAYOUT
    match = layout.fullmatch(question) if isinstance(question, str) else None
    if not match:
        return None
    layout = match['layout']
    separators = [separator for separator in SEPARATORS if separator in layout]
    if len(separators) != 1:
        return None
    separator, = separators
    subject, *fields = layout.split(separator)
    if (not 2 <= len(fields) <= 5 or len(set(fields)) != len(fields) or
            not re.fullmatch(SCOPE, subject) or not subject.strip() or
            any(not re.fullmatch(FIELD, field) for field in fields) or match['missing'] not in fields):
        return None
    return subject, fields, separator, match['missing'], match['question']


def _usable_value(value):
    return isinstance(value, str) and bool(value.strip()) and not any(char in value for char in SEPARATORS + '\x85\u2028\u2029')


def _formal_statement(clause):
    groups = clause.groupdict()
    if clause.re in CONFLICTS:
        return speech.Statement(clause['item'], clause['field'], 'conflict', None, clause[0],
                                (clause['value'], clause['other']))
    return speech.Statement(clause['item'], clause['field'], FORMAL_ACTIONS[clause.re],
                            groups.get('value'), clause[0])


def _choice_question(scope, field, options):
    subject, _, _, missing, ask = scope
    if field == missing:
        return ask
    first, second = options
    return f'「{subject}」的「{field}」要用第 1 個「{first}」還是第 2 個「{second}」？'


def _next_choice_field(scope, fields):
    _, order, _, requested, _ = scope
    if fields[requested]['state'] == 'conflict':
        return requested
    return next((name for name in order if fields[name]['state'] == 'conflict'), None)


def choice_scope(plan):
    if plan['policy'] not in (MULTI_CHOICE_POLICY, MULTI_CHOICE_REPLY_POLICY):
        return None
    subject, fields, _, _, _ = contract(plan.get('opening', plan['request']), policy=plan['policy'])
    return {'item': subject, 'fields': fields}


def fact(clause, mid):
    evidence = {'id': mid, 'quote': clause.quote}
    if clause.action in ('register', 'replace'):
        value = clause.value
        if not _usable_value(value):
            return None
        return {'state': 'active', 'value': value, 'original': evidence, 'confirmations': []}
    if clause.action in ('withdraw', 'undecided'):
        return {'state': 'withdrawn' if clause.action == 'withdraw' else 'undecided',
                'value': None, 'original': evidence, 'confirmations': []}
    return None


def project(question, history, *, policy=POLICY):
    """A receipt contains original value quotes and later operative references."""
    declared = contract(question, policy=policy)
    if declared is None:
        return None
    subject, fields, separator, missing, ask = declared
    if (any(type(row.get('message_id')) is not int or row['message_id'] <= 0 for row in history)
            or any(a['message_id'] >= b['message_id'] for a, b in zip(history, history[1:]))):
        return None
    current = {}
    names = set()
    source_fields = fields
    value_reapproval = policy == VALUE_REAPPROVAL_POLICY
    shorthand = policy in (SHORTHAND_POLICY, CHOICE_POLICY, MULTI_CHOICE_POLICY,
                           REAPPROVAL_POLICY, VALUE_REAPPROVAL_POLICY)
    patterns = (*STATEMENTS, *CONFLICTS) if policy in (CHOICE_POLICY, MULTI_CHOICE_POLICY) else STATEMENTS
    if shorthand:
        extras = set()
        for row in history:
            text = row.get('content')
            if row.get('role') != 'user' or row.get('truncated') is not False or not isinstance(text, str):
                continue
            extras.update(speech.observed_fields(text, subject))
            if formal := records._job_clauses(text.strip(), patterns):
                extras.update(clause['field'] for clause in formal if clause['item'] == subject)
        source_fields = [*fields, *sorted(extras.difference(fields))]
    for row in history:
        if row.get('role') == 'assistant':
            continue
        if row.get('role') != 'user':
            return None
        text, mid = row.get('content'), row['message_id']
        if row.get('truncated') is not False or not isinstance(text, str):
            current.clear()
            names.clear()
            continue
        if (prior := contract(text.strip(), policy=policy)) and prior[0] == subject:
            continue
        if formal := records._job_clauses(text.strip(), patterns):
            statements = [_formal_statement(clause) for clause in formal]
            names.update(clause.item for clause in statements)
        elif policy == SPEECH_POLICY or shorthand:
            statements = speech.statements(text.strip(), subject, names, source_fields, shorthand=shorthand,
                                           reapproval=policy == REAPPROVAL_POLICY, value_reapproval=value_reapproval)
        else:
            statements = None
        if statements is None:
            # Fully scoped later statements can restore individual fields after an unverified turn.
            current.clear()
            names.clear()
            continue
        withdrawn_place = None
        for clause in statements:
            previous_place, withdrawn_place = withdrawn_place, None
            field = clause.field
            if clause.item != subject:
                continue
            if clause.action == 'reapprove_withdrawn_value':
                if previous_place is None or not clause.quote.startswith(previous_place[1]):
                    current.clear()
                    continue
                field, _, old_source = previous_place
                approved = speech.Statement(subject, field, 'replace', clause.value, clause.quote)
                current[field] = {**fact(approved, mid), 'previous_place': old_source}
                continue
            if clause.action == 'withdraw_value':
                matching = [name for name, entry in current.items()
                            if entry['state'] == 'active' and entry['value'] == clause.value]
                if (len(matching) != 1 or len(current) != len(source_fields)
                        or any(entry['state'] in ('ambiguous', 'conflict') for entry in current.values())):
                    current.clear()
                    continue
                field, = matching
                if value_reapproval and speech.is_place_field(field):
                    withdrawn_place = field, clause.quote, current[field]['original']
                current[field] = fact(speech.Statement(subject, field, 'withdraw', None, clause.quote), mid)
                continue
            if field not in source_fields or clause.action == 'proposal':
                continue
            if clause.action == 'conflict':
                first, second = clause.options
                if first == second or not all(_usable_value(value) for value in clause.options):
                    current[field] = {'state': 'ambiguous'}
                else:
                    current[field] = {'state': 'conflict', 'value': None, 'confirmations': [],
                                      'original': {'id': mid, 'quote': clause.quote}, 'choices': list(clause.options)}
                continue
            if clause.action in ('retain', 'reaffirm'):
                prior = current.get(field)
                if prior and prior['state'] == 'active':
                    if clause.action == 'reaffirm' and clause.value != prior['value']:
                        current[field] = {'state': 'ambiguous'}
                        continue
                    prior['confirmations'].append({'id': mid, 'quote': clause.quote,
                                                    'includes_value': clause.action == 'reaffirm'})
                continue
            if entry := fact(clause, mid):
                previous = current.get(field)
                if clause.action == 'register' and previous:
                    if previous['state'] == 'active' and previous['value'] != entry['value']:
                        current[field] = {'state': 'ambiguous'}
                    continue
                current[field] = entry
            else:
                current.pop(field, None)

    trigger = current.get(missing)
    if trigger and trigger['state'] in ('withdrawn', 'undecided'):
        return {'branch': 'question', 'answer': ask, 'fields': {missing: trigger}}
    if policy in (CHOICE_POLICY, MULTI_CHOICE_POLICY) and all(
            field in current and current[field]['state'] in ('active', 'conflict') for field in fields):
        conflicts = [field for field in fields if current[field]['state'] == 'conflict']
        if (len(conflicts) == 1 if policy == CHOICE_POLICY else len(conflicts) > 1):
            field = _next_choice_field(declared, current)
            return {'branch': 'choice', 'answer': _choice_question(declared, field, current[field]['choices']),
                    'fields': {name: current[name] for name in fields}}
    if any(field not in current or current[field]['state'] != 'active' for field in fields):
        return None
    return {'branch': 'delivery', 'answer': separator.join((subject, *(current[name]['value'] for name in fields))),
            'fields': {name: current[name] for name in fields}}


def capture(db, sid, question, before, *, policy=None, remaining=MAX_CHOICE_REPLIES):
    if policy in (None, *REPLY_POLICIES) and continuation_request(question) and remaining > 0:
        plan = _capture_reply(db, sid, question, before, remaining=remaining)
        return plan if policy is None or (plan and plan['policy'] == policy) else None
    if policy in REPLY_POLICIES:
        return None
    if contract(question, policy=SHORTHAND_POLICY if policy is None else policy) is None:
        return None
    rows = db.execute('''SELECT id, CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
                         FROM messages WHERE session_id=? AND role='user' AND id<?
                         AND id NOT IN (SELECT message_id FROM local_memory_messages)
                         ORDER BY id DESC LIMIT ?''', (MAX_BYTES, sid, before, MAX_MESSAGES)).fetchall()
    history = [{'message_id': mid, 'role': 'user', 'content': text, 'truncated': text is None}
               for mid, text in reversed(rows)]
    for candidate in OPENING_POLICIES if policy is None else (policy,):
        if plan := project(question, history, policy=candidate):
            return {'policy': candidate, 'request': question, **plan}
    return None


def accepts(store, sid, question, before):
    if (store is None or sid is None
            or (contract(question, policy=SHORTHAND_POLICY) is None and not continuation_request(question))):
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        return capture(db, sid, question, before) is not None


_BARE_ORDINAL = re.compile(r'第[ \t]*(?P<position>[一二12])[ \t]*(?:個|筆|項)[。.]?')


def reply_request(question):
    if match := current_chat_field.json_reply(question):
        return match['field'], match['value'], match['position']
    if isinstance(question, str) and (match := _BARE_ORDINAL.fullmatch(question)):
        return None, None, match['position']
    return None


def _correction_request(question):
    if not isinstance(question, str):
        return None
    return current_chat_field.json_revision(question if question.endswith(('。', '.')) else question + '。')


def continuation_request(question):
    return bool(reply_request(question) or _correction_request(question))


def pending_choice(db, sid, before=2**63 - 1, *, request=None, remaining=MAX_CHOICE_REPLIES):
    from . import confirmed_answer_read as lookup

    if remaining < 0:
        return None
    row = db.execute('''SELECT m.id,c.payload FROM messages m
                        LEFT JOIN answer_contexts c ON c.message_id=m.id AND m.role='assistant'
                        WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 1''', (sid, before)).fetchone()
    if row is None or row[1] is None:
        return None
    context = local_answer_receipts.load_context(row[1])
    if not isinstance(context, dict) or context.get('response_mode') != lookup.MODE:
        return None
    receipt = context.get(lookup.FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if (not isinstance(plan, dict) or plan.get('policy') not in CHOICE_POLICIES
            or plan.get('branch') != 'choice'):
        return None

    def check_source(db, sid, uid, previous):
        validate_origin(db, sid, uid, previous, remaining=remaining)

    checked = local_answer_receipts.checked_row(db, row[0], context, lookup.MODE, lookup.FIELD, lookup.validate,
                                               validate_origin=check_source)
    if request is not None and not reply_request(request):
        scope = choice_scope(checked['plan'])
        correction = _correction_request(request)
        if (scope is None or correction is None or correction['item'] != scope['item']
                or correction['field'] not in scope['fields']):
            return None
    return row[0], checked['plan']


def _capture_reply(db, sid, request, before, *, remaining):
    pending = pending_choice(db, sid, before, request=request, remaining=remaining - 1)
    if pending is None:
        return None
    mid, prior = pending
    opening = prior.get('opening', prior['request'])
    scope = contract(opening, policy=prior['policy'])
    fields = dict(prior['fields'])
    if reply := reply_request(request):
        requested, literal, position = reply
        field = _next_choice_field(scope, fields)
        if requested and requested != field:
            raise ValueError(f'上一則只等候「{field}」的選擇。')
        options = fields[field]['choices']
        value = options[0 if position in ('一', '1') else 1] if position else literal
        if value not in options:
            raise ValueError('請選上一則問題列出的其中一個值。')
        fields[field] = {'state': 'active', 'value': value, 'original': fields[field]['original'],
                         'confirmations': [{'id': before, 'quote': request, 'includes_value': position is None}]}
    else:
        correction = _correction_request(request)
        field = correction['field']
        changed = fact(speech.Statement(correction['item'], field, 'replace', correction['value'], request), before)
        if changed is None:
            raise ValueError('這個值無法放入原交接格式。')
        fields[field] = changed
    policy = CHOICE_REPLY_POLICY if prior['policy'] == CHOICE_POLICY else MULTI_CHOICE_REPLY_POLICY
    plan = {'policy': policy, 'request': request, 'fields': fields, 'opening': opening,
            'choice_question_id': mid, 'selected_field': field}
    if policy == MULTI_CHOICE_REPLY_POLICY:
        plan['depth'] = prior.get('depth', 0) + 1
    if pending_field := _next_choice_field(scope, fields):
        if plan['depth'] >= MAX_CHOICE_REPLIES:
            raise ValueError('本次交接已達可核對的補答輪數。')
        return {**plan, 'branch': 'choice', 'answer': _choice_question(scope, pending_field,
                                                                    fields[pending_field]['choices'])}
    subject, order, separator, _, _ = scope
    return {**plan, 'branch': 'delivery', 'answer': separator.join((subject, *(fields[name]['value'] for name in order)))}


def validate(plan, delivered, question):
    policy = plan.get('policy')
    keys = {'policy', 'request', 'branch', 'answer', 'fields'}
    scope = contract(question, policy=policy)
    if policy in REPLY_POLICIES:
        keys.update(('opening', 'choice_question_id', 'selected_field'))
        scope = contract(plan.get('opening'), policy=policy)
        if type(plan.get('choice_question_id')) is not int or plan['choice_question_id'] <= 0:
            raise ValueError(ERROR)
        if policy == CHOICE_REPLY_POLICY and (not reply_request(question) or plan.get('branch') != 'delivery'):
            raise ValueError(ERROR)
        if policy == MULTI_CHOICE_REPLY_POLICY:
            keys.add('depth')
            depth = plan.get('depth')
            if (not continuation_request(question) or type(depth) is not int or not 1 <= depth <= MAX_CHOICE_REPLIES
                    or plan.get('branch') not in ('choice', 'delivery')
                    or plan['branch'] == 'choice' and depth >= MAX_CHOICE_REPLIES):
                raise ValueError(ERROR)
    if (scope is None or set(plan) != keys
            or plan['request'] != question or plan['answer'] != delivered or not isinstance(plan['fields'], dict)):
        raise ValueError(ERROR)
    subject, fields, separator, missing, ask = scope
    sources = plan['fields']
    branch = plan['branch']
    if policy in REPLY_POLICIES and plan['selected_field'] not in fields:
        raise ValueError(ERROR)
    if branch == 'question':
        if set(sources) != {missing} or delivered != ask:
            raise ValueError(ERROR)
    elif branch not in ('delivery', 'choice') or set(sources) != set(fields):
        raise ValueError(ERROR)
    if branch == 'choice' and policy not in CHOICE_POLICIES:
        raise ValueError(ERROR)
    conflicts = []
    for field, entry in sources.items():
        state = entry.get('state') if isinstance(entry, dict) else None
        entry_keys = {'state', 'value', 'original', 'confirmations'}
        if branch == 'choice' and state == 'conflict':
            entry_keys.add('choices')
        if (state == 'active' and policy == VALUE_REAPPROVAL_POLICY and speech.is_place_field(field)
                and 'previous_place' in entry):
            entry_keys.add('previous_place')
        if state is None or set(entry) != entry_keys or not isinstance(entry['confirmations'], list):
            raise ValueError(ERROR)
        if branch == 'choice' and state == 'conflict':
            options = entry['choices']
            if (not isinstance(options, list) or len(options) != 2 or not all(_usable_value(v) for v in options)
                    or options[0] == options[1] or entry['value'] is not None or entry['confirmations']):
                raise ValueError(ERROR)
            conflicts.append(field)
        elif branch in ('delivery', 'choice'):
            if state != 'active' or not _usable_value(entry['value']):
                raise ValueError(ERROR)
        elif state not in ('withdrawn', 'undecided') or entry['value'] is not None or entry['confirmations']:
            raise ValueError(ERROR)
        for evidence in (entry['original'], *entry['confirmations']):
            if (not isinstance(evidence, dict) or type(evidence.get('id')) is not int or evidence['id'] <= 0
                    or not isinstance(evidence.get('quote'), str) or not evidence['quote']):
                raise ValueError(ERROR)
            # Spoken clauses may carry the named scope across coordinated fields.
            # Their effect and exact span are checked by replaying their complete SQLite history.
            if plan['policy'] == POLICY and not any(match['item'] == subject and match['field'] == field
                                                   for rule in STATEMENTS if (match := rule.fullmatch(evidence['quote']))):
                raise ValueError(ERROR)
        if 'previous_place' in entry:
            prior = entry['previous_place']
            if (not isinstance(prior, dict) or set(prior) != {'id', 'quote'}
                    or type(prior['id']) is not int or not 0 < prior['id'] <= entry['original']['id']
                    or not isinstance(prior['quote'], str) or not prior['quote']):
                raise ValueError(ERROR)
    if branch == 'choice':
        if (not conflicts or (policy == CHOICE_POLICY and len(conflicts) != 1)
                or (policy == MULTI_CHOICE_POLICY and len(conflicts) < 2)):
            raise ValueError(ERROR)
        pending = _next_choice_field(scope, sources)
        if delivered != _choice_question(scope, pending, sources[pending]['choices']):
            raise ValueError(ERROR)
    if branch == 'delivery' and delivered != separator.join((subject, *(sources[field]['value'] for field in fields))):
        raise ValueError(ERROR)


def validate_origin(db, sid, before, plan, *, remaining=MAX_CHOICE_REPLIES):
    if capture(db, sid, plan['request'], before, policy=plan['policy'], remaining=remaining) != plan:
        raise ValueError(ERROR)


def still_current(db, sid, before, plan):
    if db.execute('''SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
                     AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1''', (sid, before)).fetchone():
        return False
    return capture(db, sid, plan['request'], before, policy=plan['policy']) == plan


def source_detail(plan):
    lines = []
    pending = None
    if plan['branch'] == 'choice':
        scope = contract(plan.get('opening', plan['request']), policy=plan['policy'])
        pending = _next_choice_field(scope, plan['fields'])
    for field, entry in plan['fields'].items():
        if entry['state'] == 'conflict' and field != pending:
            continue
        primary = {'active': '原值', 'withdrawn': '撤回', 'undecided': '未定案', 'conflict': '有效候選'}[entry['state']]
        origin = entry['original']
        lines.append(f'{field} · {primary} · 訊息 #{origin["id"]} · {origin["quote"]}')
        if prior := entry.get('previous_place'):
            lines.append(f'{field} · 舊地點依據 · 訊息 #{prior["id"]} · {prior["quote"]}')
        for number, value in enumerate(entry.get('choices', ()), 1):
            lines.append(f'第 {number} 個 · {value}')
        for confirmation in entry['confirmations']:
            effect = '重述並確認' if confirmation['includes_value'] else '明確沿用'
            if plan.get('selected_field') == field or (plan['policy'] == MULTI_CHOICE_REPLY_POLICY
                                                       and reply_request(confirmation['quote'])):
                effect = '選定候選'
            lines.append(f'{field} · {effect} · 訊息 #{confirmation["id"]} · {confirmation["quote"]}')
    return '\n'.join(lines)
