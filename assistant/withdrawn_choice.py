"""Resolve an explicit withdrawal, current record or conflict for a named field."""
import re


_FIELD = r'「(?P<item>[^「」\r\n\x00-\x1f]{1,48})」的(?P<field>[\u3400-\u9fff]{2,20}?)'
_VALUE = r'「(?P<value>[^「」\r\n\x00-\x1f]{1,100})」'
_REQUEST = re.compile(rf'(?:請)?填(?:寫)?{_FIELD}[。.]'
                      r'(?:如果|若)(?:尚未確認|還沒確認|尚無已確認的值)[，,](?:請)?只問這一項[。.]?')
_PLAIN_REQUEST = re.compile(rf'(?:請)?填(?:寫)?{_FIELD}[。.]?')
_EXISTING = re.compile(rf'{_FIELD}(?:原本已確認為|原定為|正式登錄成|是){_VALUE}[。.]')
_WITHDRAWAL = re.compile(rf'(?:我)?(?:先|已)?(?:撤回|撤銷){_FIELD}[。.]')
_PROPOSAL = re.compile(rf'有人(?:建議|提議){_FIELD}(?:改成|改為){_VALUE}[，,]'
                       r'(?:這案)?(?:尚未|還沒)核准[。.]?')
_CONDITIONAL_CHANGE = re.compile(rf'(?:如果|若)(?:主管|負責人)?(?:正式)?核准[，,][ \t]*'
                                 rf'(?:就)?(?:把|將){_FIELD}(?:改成|改為){_VALUE}[。.]?')

_UNDECIDED = re.compile(rf'(?:我)?(?:這次|本次)(?:尚未|還沒)(?:決定|確認){_FIELD}[。.]?')

_CONFIRMED_REQUEST = re.compile(rf'(?:請)?填(?:寫)?{_FIELD}[。.](?:請)?只(?:回|寫|填)原值[。.]?')
_CONFIRMED_CHANGE = re.compile(rf'(?:我)?(?:已)?(?:確認|核准){_FIELD}(?:改成|改為){_VALUE}[。.]?')
_REGISTERED = re.compile(rf'{_FIELD}(?:正式登錄(?:成|為)|目前正式(?:使用|採用)|原本已確認為){_VALUE}[。.]')
_CONFLICT = re.compile(
    rf'{_FIELD}(?:有兩份都還有效的記載|有兩筆仍有效的(?:紀錄|記錄))[，,]分別是{_VALUE}'
    r'(?:與|和|、)「(?P<other>[^「」\r\n\x00-\x1f]{1,100})」[，,]'
    r'(?:目前沒有指定採哪份|尚未指定採用哪一筆)[。.]?')
_PICK_RECORD = re.compile(rf'(?:就)?選{_VALUE}[。.]?')
_CONFIRM_RECORD = re.compile(rf'(?:我)?確認{_FIELD}(?:採用|使用|改為){_VALUE}[。.]'
                             r'(?:請)?只(?:回|寫|填)原值[。.]?')
_JOB = r'「(?P<job>[^「」\r\n\x00-\x1f]{1,48})」'
_JOB_SELECTION = re.compile(rf'{_JOB}(?:(?:這次|本次)(?:只交|交|選用|改選)|送件改選)'
                            r'「(?P<item>[^「」\r\n\x00-\x1f]{1,48})」[。.]')
_JOB_REQUEST = re.compile(rf'(?:請)?(?:按|依|照){_JOB}(?:這次|本次)?(?:已)?選定的品項(?:填|交)'
                          r'(?P<field>[\u3400-\u9fff]{2,20})[，,。.] *(?:請)?只(?:寫|回|填|交)原值[。.]?')
_JOB_CURRENT_WITH_DRAFT = re.compile(
    rf'{_FIELD}(?:目前|本次)(?:仍)?以{_VALUE}為準[，,]'
    r'「(?P<draft>[^「」\r\n\x00-\x1f]{1,100})」(?:還在等核准|尚在待審|尚未核准)[。.]')
_JOB_ADOPT_PENDING = re.compile(
    rf'{_FIELD}[，,] *(?:待審|送審)那筆(?:我)?(?:核准了|確定採用)[。.]')
_JOB_LIVE_PAIR = re.compile(
    rf'{_FIELD}有兩筆正式(?:紀錄|記錄)仍有效[，,]{_VALUE}'
    r'(?:和|與)「(?P<other>[^「」\r\n\x00-\x1f]{1,100})」都能用[，,]這次還沒選定[。.]')
_JOB_SIGNED_PAIR = re.compile(
    r'「(?P<item>[^「」\r\n\x00-\x1f]{1,48})」有兩(?P<unit>張|份)現行(?:核可|核准)單[，,]'
    rf'(?P<field>[\u3400-\u9fff]{{2,20}}?)(?:各列|分別寫){_VALUE}'
    r'(?:和|與|、)「(?P<other>[^「」\r\n\x00-\x1f]{1,100})」[，,]兩(?P=unit)(?:均|都)(?:還|仍)?有效[。.] *'
    r'(?:我)?(?:還沒定這次要採哪|(?:這次|本次)(?:還沒|尚未)(?:決定|指定)採哪)(?P=unit)[。.]')
_DOCUMENT_NAME = r'[^「」\r\n\x00-\x1f]{1,48}'
_JOB_DOCUMENT_ENTRY = re.compile(
    rf'{_FIELD}[，,] *原件「(?P<name>{_DOCUMENT_NAME})」(?:記為|記載為){_VALUE}[。.]')
_JOB_DOCUMENT_PAIR = re.compile(
    rf'{_FIELD}[，,] *「(?P<first>{_DOCUMENT_NAME})」(?:和|與)「(?P<second>{_DOCUMENT_NAME})」'
    r'都(?:還|仍)有效[，,](?:這次|本次)(?:還沒|尚未)(?:選用|選定)[。.]')
_JOB_DOCUMENT_CURRENT = re.compile(
    rf'{_FIELD}[，,] *只有原件「(?P<first>{_DOCUMENT_NAME})」(?:還|仍)有效[，,]'
    rf'「(?P<second>{_DOCUMENT_NAME})」(?:尚待核准|還在待審|尚未核准)[。.]')
_JOB_DOCUMENT_PENDING = re.compile(
    rf'{_FIELD}[，,] *「(?P<first>{_DOCUMENT_NAME})」(?:和|與)「(?P<second>{_DOCUMENT_NAME})」'
    r'(?:都|均)(?:待核准|尚未核准)[，,](?:目前|本次)沒有核定值[。.]')
_JOB_APPROVE_DOCUMENT = re.compile(
    rf'(?:我)?(?:已)?核准{_FIELD}採用原件「(?P<name>{_DOCUMENT_NAME})」[。.]')
_PICK_DOCUMENT = re.compile(rf'(?:這次)?(?:就)?(?:用|採用|選用)原件「(?P<name>{_DOCUMENT_NAME})」[。.]?')
_DOCUMENT_DECLARATIONS = (_JOB_DOCUMENT_PAIR, _JOB_DOCUMENT_CURRENT, _JOB_DOCUMENT_PENDING)
_JOB_RECORDS = (_JOB_SELECTION, _REGISTERED, _CONFIRMED_CHANGE, _PROPOSAL, _WITHDRAWAL, _UNDECIDED,
                _CONFLICT, _JOB_CURRENT_WITH_DRAFT, _JOB_LIVE_PAIR, _JOB_SIGNED_PAIR, _JOB_ADOPT_PENDING,
                _JOB_DOCUMENT_ENTRY, _JOB_APPROVE_DOCUMENT, *_DOCUMENT_DECLARATIONS)
PROPOSAL_APPROVAL = '提案採用訊息'
DOCUMENT_PAIR = '原件對照訊息'
LINKED_SOURCES = (PROPOSAL_APPROVAL, DOCUMENT_PAIR)
PENDING_REPLY_PREFIX = '兩份原件仍待核准。'
_ORDERED = re.compile(
    r'(?:(?:就)?[用選取]|照剛列出的|照你重列的|採剛列的)?(?:第(?P<order>[一二])[筆個份張]'
    r'|(?P<relative>[前後])(?:面那[筆份張]|一[份張]))(?:就好)?[。.]?')


def ordinal_value(choice, options):
    if len(options) == 2:
        return options[1 if choice['order'] == '二' or choice['relative'] == '後' else 0]


def has_linked_sources(sources):
    return isinstance(sources, dict) and any(key in sources for key in LINKED_SOURCES)


def _same_field(match, request):
    return match is not None and (match['item'], match['field']) == (request['item'], request['field'])


def _complete_tail(history, earliest):
    tail = history[history.index(earliest):]
    return (all(row.get('truncated') is False and type(row.get('message_id')) is int
                and row['message_id'] > 0 and row.get('role') in ('user', 'assistant')
                and isinstance(row.get('content'), str) for row in tail)
            and all(a['message_id'] < b['message_id'] for a, b in zip(tail, tail[1:])))


def _question(request):
    item, field = request['item'], request['field']
    return f'請確認「{item}」這次的{field}要填什麼？'


def _undecided(request, history, users):
    if not users or not isinstance(users[-1].get('content'), str):
        return None
    latest = users[-1]
    declaration = latest
    proposal = _PROPOSAL.fullmatch(latest['content'].strip())
    if proposal:
        if len(users) < 2 or not _same_field(proposal, request):
            return None
        declaration = users[-2]
    if not _complete_tail(history, declaration):
        return None
    if not _same_field(_UNDECIDED.fullmatch(declaration['content'].strip()), request):
        return None
    unresolved_id = declaration['message_id']
    references = [unresolved_id]
    result = {
        '採用來源': references, '待釐清欄位': f"{request['item']}的{request['field']}",
        '根據未定案訊息': unresolved_id, '交件原文': _question(request),
    }
    if proposal:
        references.append(latest['message_id'])
        result['另述的提案訊息'] = latest['message_id']
    return result


def for_request(question, history):
    request = _field_request(question.strip())
    if not request or not request['item'].strip():
        return None
    users = [row for row in history if row.get('role') == 'user']
    if unresolved := _undecided(request, history, users):
        return unresolved
    if len(users) < 2:
        return None
    earlier, latest = users[-2:]
    if not isinstance(latest.get('content'), str):
        return None
    text = latest['content'].strip()
    separate_proposal = _PROPOSAL.fullmatch(text)
    withdrawal_row = latest
    if separate_proposal:
        if len(users) < 3 or not _same_field(separate_proposal, request):
            return None
        earlier, withdrawal_row, _ = users[-3:]
    if not _complete_tail(history, earlier):
        return None
    original = _EXISTING.fullmatch(earlier['content'].strip())
    withdrawn_text = withdrawal_row['content'].strip()
    withdrawal = _WITHDRAWAL.match(withdrawn_text)
    if not _same_field(original, request) or not _same_field(withdrawal, request):
        return None
    remainder = withdrawn_text[withdrawal.end():].lstrip()
    if remainder and (separate_proposal or not _same_field(_PROPOSAL.fullmatch(remainder), request)):
        return None
    item, field = request['item'], request['field']
    references = [earlier['message_id'], withdrawal_row['message_id']]
    result = {'採用來源': references, '待釐清欄位': f'{item}的{field}',
              '根據撤回訊息': withdrawal_row['message_id'],
              '交件原文': _question(request)}
    if separate_proposal:
        references.append(latest['message_id'])
        result['另述的提案訊息'] = latest['message_id']
    return result


def _conflict(request, history, source):
    if source.get('role') != 'user' or not _complete_tail(history, source):
        return None
    declaration = _CONFLICT.fullmatch(source['content'].strip())
    if not _same_field(declaration, request):
        return None
    return _conflict_result(declaration, request, source['message_id'])


def _conflict_result(declaration, request, message_id):
    original, alternative = declaration['value'], declaration['other']
    if not original.strip() or not alternative.strip() or original == alternative:
        return None
    scope = f"{request['item']}的{request['field']}"
    question = f"「{request['item']}」的{request['field']}這次要用「{original}」還是「{alternative}」？"
    return {'採用來源': [message_id], '待釐清欄位': scope, '根據衝突紀錄': message_id, '可選原值': [original, alternative],
            '交件原文': question}


def _field_request(question):
    return (_REQUEST.fullmatch(question) or _CONFIRMED_REQUEST.fullmatch(question)
            or _PLAIN_REQUEST.fullmatch(question))


def _scoped_records(history, request):
    for row in reversed(history):
        if row.get('role') != 'user':
            continue
        content = row.get('content')
        if row.get('truncated') is not False or not isinstance(content, str):
            return
        text = content.strip()
        statement = _REGISTERED.fullmatch(text) or _PROPOSAL.fullmatch(text) or _CONFLICT.fullmatch(text)
        if statement is None:
            return
        if _same_field(statement, request):
            yield row


def record_for_request(question, history):
    request = _field_request(question.strip())
    if not request or not request['item'].strip():
        return None
    records = _scoped_records(history, request)
    latest = next(records, None)
    if latest is None:
        return None
    if conflict := _conflict(request, history, latest):
        return conflict
    prior = next(records, None)
    if prior is None or not _complete_tail(history, prior):
        return None
    original = _REGISTERED.fullmatch(prior['content'].strip())
    proposal = _PROPOSAL.fullmatch(latest['content'].strip())
    if not _same_field(original, request) or not _same_field(proposal, request) or not original['value'].strip():
        return None
    return {'採用來源': [prior['message_id'], latest['message_id']],
            '正式欄位': f"{request['item']}的{request['field']}", '有效訊息': prior['message_id'],
            '有效原句': original[0], '另述的提案訊息': latest['message_id'], '交件原文': original['value']}


def _job_clauses(text, patterns=_JOB_RECORDS):
    clauses = []
    while text and len(clauses) < 6:
        clause = next((match for pattern in patterns if (match := pattern.match(text))), None)
        if not clause or (clause.end() < len(text) and clause[0][-1] not in '。.'):
            return None
        clauses.append(clause)
        text = text[clause.end():].lstrip()
    return clauses if not text else None


def _job_history(history, job, *, read_only=None):
    users = []
    for row in reversed(history):
        if row.get('role') != 'user':
            continue
        if row.get('truncated') is not False or not isinstance(row.get('content'), str):
            break
        text = row['content'].strip()
        if _JOB_REQUEST.fullmatch(text) or _field_request(text) or (read_only and read_only(text)):
            continue
        clauses = _job_clauses(text)
        if not clauses:
            break
        selections = [clause for clause in clauses if clause.re is _JOB_SELECTION]
        if len(selections) > 1 or any(clause['job'] != job for clause in selections):
            break
        users.append((row, clauses))
    return users[::-1]


def job_selection(history, job, *, read_only=None):
    if not job.strip():
        return None
    events = _job_history(history, job, read_only=read_only)
    selections = [(i, row, clause) for i, (row, clauses) in enumerate(events)
                  for clause in clauses if clause.re is _JOB_SELECTION]
    if not selections or not selections[-1][2]['item'].strip() or not _complete_tail(history, selections[0][1]):
        return None
    start, first, _ = selections[0]
    _, selected, choice = selections[-1]
    sources = {'工作選擇訊息': selected['message_id'], '工作選擇原句': choice[0],
               '採用來源': sorted({first['message_id'], selected['message_id']})}
    return choice['item'], events[start:], sources


def _scope_updates(events, scope):
    for row, clauses in reversed(events):
        for clause in reversed(clauses):
            if clause.re is not _JOB_SELECTION and _same_field(clause, scope):
                yield row, clause


def _preceding_proposals(updates):
    proposals = []
    for row, clause in reversed(list(updates)):
        if clause.re is _PROPOSAL:
            proposals.append((row, clause, clause['value']))
        elif clause.re is _JOB_CURRENT_WITH_DRAFT:
            proposals = [(row, clause, clause['draft'])]
        elif clause.re is _JOB_DOCUMENT_ENTRY:
            continue
        # An earlier approval only closes a draft if it had one verifiable referent.
        elif clause.re is not _JOB_ADOPT_PENDING or (len(proposals) == 1 and proposals[0][2].strip()):
            proposals.clear()
    return proposals


def _document_decision(scope, statement, message_id, earlier, newer, sources, *, approval=None):
    names = [statement['first'], statement['second']]
    original = {name: set() for name in names}
    linked = {message_id}
    if approval and approval[1] is not None:
        linked.add(approval[1])
    for row, entry in earlier:
        if entry.re is _JOB_DOCUMENT_ENTRY:
            if entry['name'] in original:
                original[entry['name']].add(entry['value'])
                linked.add(row['message_id'])
        elif entry.re in _DOCUMENT_DECLARATIONS and {entry['first'], entry['second']} == set(original):
            linked.add(row['message_id'])
        elif entry.re is not _PROPOSAL:
            break
    current = {name: values.copy() for name, values in original.items()}
    for row, entry in newer:
        if entry['name'] in current:
            current[entry['name']].add(entry['value'])
            linked.add(row['message_id'])
    sources[DOCUMENT_PAIR] = sorted(linked)
    sources['採用來源'] = sorted(set(sources['採用來源']) | linked)
    field = f"{scope['item']}的{scope['field']}"
    if len(original) == 2 and all(name.strip() for name in names):
        if approval:
            approved = [name for name in names if name == approval[0]['name']]
        elif statement.re is _JOB_DOCUMENT_PENDING:
            approved = []
        else:
            approved = names[:1] if statement.re is _JOB_DOCUMENT_CURRENT else names
        if all(len(original[name]) == len(current[name]) == 1 for name in approved):
            values = [next(iter(current[name])) for name in approved]
        else:
            values = []
        if values and all(value.strip() for value in values):
            if len(values) == 2 and values[0] != values[1]:
                return {**_conflict_result({'value': values[0], 'other': values[1]}, scope, message_id), **sources}
            text, source = (approval[0][0], approval[1]) if approval else (statement[0], message_id)
            return {**sources, '正式欄位': field, '有效訊息': source,
                    '有效原句': text, '交件原文': values[0]}
    return {**sources, '待釐清欄位': field, '根據未定案訊息': message_id,
            '交件原文': _question(scope)}


def _approved_document(scope, approval, approval_id, updates, newer, sources):
    entries = list(newer)
    for row, clause in updates:
        if clause.re is _JOB_DOCUMENT_ENTRY:
            entries.append((row, clause))
        elif clause.re in _DOCUMENT_DECLARATIONS:
            return _document_decision(scope, clause, row['message_id'], updates, entries, dict(sources),
                                      approval=(approval, approval_id))
        elif clause.re is not _PROPOSAL:
            break
    return None


def job_field(events, sources, scope, *, approval=None):
    updates = _scope_updates(events, scope)
    if approval:
        return _approved_document(scope, approval, None, updates, (), sources)
    pending = effective = None
    entries = []
    for row, clause in updates:
        if clause.re is _PROPOSAL:
            pending = pending or row
            continue
        if clause.re is _JOB_DOCUMENT_ENTRY:
            entries.append((row, clause))
            continue
        effective = row, clause
        break
    if not effective and not pending and not entries:
        return None
    sources = dict(sources)
    references = set(sources['採用來源'])
    if effective:
        row, clause = effective
        message_id = row['message_id']
        references.add(message_id)
    elif pending:
        clause, message_id = None, pending['message_id']
    else:
        clause, message_id = None, entries[0][0]['message_id']
    if pending:
        references.add(pending['message_id'])
        sources['另述的提案訊息'] = pending['message_id']
    sources['採用來源'] = sorted(references)
    field = f"{scope['item']}的{scope['field']}"
    if clause and clause.re in (_CONFLICT, _JOB_LIVE_PAIR, _JOB_SIGNED_PAIR):
        conflict = _conflict_result(clause, scope, message_id)
        return {**conflict, **sources} if conflict else None
    if clause and clause.re in _DOCUMENT_DECLARATIONS:
        return _document_decision(scope, clause, message_id, updates, entries, sources)
    if clause and clause.re is _JOB_APPROVE_DOCUMENT:
        resolved = _approved_document(scope, clause, message_id, updates, entries, sources)
        if resolved:
            return resolved
    if clause and clause.re is _JOB_ADOPT_PENDING:
        proposals = _preceding_proposals(updates)
        proposal_ids = {row['message_id'] for row, _, _ in proposals}
        sources['採用來源'] = sorted(references | proposal_ids)
        sources[PROPOSAL_APPROVAL] = [message_id]
        if len(proposals) == 1 and proposals[0][2].strip():
            row, original, value = proposals[0]
            return {**sources, '正式欄位': field, '有效訊息': message_id, '有效原句': clause[0],
                    '採用提案': {'訊息': row['message_id'], '原句': original[0]}, '交件原文': value}
        return {**sources, '待釐清欄位': field, '根據未定案訊息': message_id,
                '待核對提案訊息': sorted(proposal_ids), '交件原文': _question(scope)}
    if clause and clause.re in (_REGISTERED, _CONFIRMED_CHANGE, _JOB_CURRENT_WITH_DRAFT):
        if not clause['value'].strip():
            return None
        return {**sources, '正式欄位': field, '有效訊息': message_id,
                       '有效原句': clause[0], '交件原文': clause['value']}
    if not clause and entries:
        sources[DOCUMENT_PAIR] = sorted({row['message_id'] for row, _ in entries})
        sources['採用來源'] = sorted(references | set(sources[DOCUMENT_PAIR]))
    reason = '根據撤回訊息' if clause and clause.re is _WITHDRAWAL else '根據未定案訊息'
    return {**sources, '待釐清欄位': field, reason: message_id, '交件原文': _question(scope)}


def _selected_job(question, history, *, approval=None):
    request = _JOB_REQUEST.fullmatch(question.strip())
    if not request:
        return None
    selected = job_selection(history, request['job'])
    if not selected:
        from .work_delivery import is_original_lookup
        selected = job_selection(history, request['job'], read_only=lambda text: is_original_lookup(text, request['job']))
    after_json = selected is None
    confirmations = {}
    if after_json:
        from .work_delivery import _compound_approval, _ordinal_with_reason, _recorded_choices, _request as json_request

        def read_only(text):
            return (is_original_lookup(text, request['job']) or
                    ((prior := json_request(text)) is not None and prior['job'] == request['job']))

        selected = job_selection(history, request['job'], read_only=read_only)
        if not selected and (approval or any(
                row['role'] == 'user' and (_JOB_APPROVE_DOCUMENT.fullmatch(row['content'].strip())
                                          or _compound_approval(row['content'].strip())
                                          or _ordinal_with_reason(row['content'].strip())) for row in history)):
            normalized, confirmations = _recorded_choices(request['job'], history, {})
            selected = job_selection(normalized, request['job'], read_only=read_only)
    if not selected:
        return None
    item, events, sources = selected
    scope = {'item': item, 'field': request['field']}
    if approval and not _same_field(approval, scope):
        return None
    value = job_field(events, sources, scope, approval=approval)
    if confirmations and value:
        proof = confirmations.get(value.get('有效訊息'))
        if proof and DOCUMENT_PAIR in proof and _ordinal_with_reason(proof['本輪定案']):
            value = {**value, '有效原句': proof['本輪定案'], DOCUMENT_PAIR: proof[DOCUMENT_PAIR],
                     '採用來源': sorted({*value['採用來源'], *proof['採用來源']})}
    if after_json and not has_linked_sources(value):
        return None
    return (scope, value) if value else None


def selected_for_request(question, history):
    selected = _selected_job(question, history)
    return selected[1] if selected else None


def document_names(scope, source_ids, history, *, pending=False):
    for row in reversed(history):
        if row['role'] != 'user' or row['message_id'] not in source_ids:
            continue
        clauses = _job_clauses(row['content'].strip()) or []
        for clause in reversed(clauses):
            if (clause.re not in (_JOB_SELECTION, _PROPOSAL, _JOB_DOCUMENT_ENTRY)
                    and _same_field(clause, scope)):
                declaration = _JOB_DOCUMENT_PENDING if pending else _JOB_DOCUMENT_PAIR
                return (clause['first'], clause['second']) if clause.re is declaration else ()
    return ()


def documents_pending(scope, source_ids, history):
    return bool(document_names(scope, source_ids, history, pending=True))


def pending_short_reply(sources, question, before, shown):
    ids = {*sources['採用來源'], before['message_id'], shown['message_id']}
    original = sources['交件原文'].removeprefix(PENDING_REPLY_PREFIX)
    return {**sources, '採用來源': sorted(ids), '未採用簡答': question,
            '交件原文': PENDING_REPLY_PREFIX + original}


def pending_named_short(question, history):
    if len(history) < 3:
        return None
    before, shown = history[-2:]
    if (before.get('role') != 'user' or shown.get('role') != 'assistant' or not _complete_tail(history, before)
            or history[-3]['message_id'] >= before['message_id']):
        return None
    selected = _selected_job(before['content'], history[:-2])
    if not selected:
        return None
    scope, sources = selected
    if ('待釐清欄位' not in sources or sources.get('可選原值') or sources['交件原文'] != shown['content']
            or not documents_pending(scope, sources.get(DOCUMENT_PAIR, ()), history[:-2])):
        return None
    return {**pending_short_reply(sources, question, before, shown), '原單值查詢': before['content']}


def approved_named_followup(approval, history, prior):
    before, shown = history[-2:]
    if prior and '原單值查詢' in prior:
        request, sources = prior['原單值查詢'], prior
    else:
        request = before['content']
        selected = _selected_job(request, history[:-2])
        sources = selected[1] if selected else None
    if not sources or '待釐清欄位' not in sources or sources['交件原文'] != shown['content']:
        return None
    approved = _selected_job(request, history[:-2], approval=approval)
    if not approved:
        return None
    _, result = approved
    ids = {*sources['採用來源'], *result['採用來源'], before['message_id'], shown['message_id']}
    result = {**result, '採用來源': sorted(ids), '原單值查詢': request}
    if '正式欄位' in result:
        result.pop('有效訊息', None)
        result['本輪定案'] = approval[0]
    return result


def resolved_conflict(question, history, *, scope=None):
    clause = question.strip()
    short = _PICK_RECORD.fullmatch(clause)
    ordinal = _ORDERED.fullmatch(clause)
    choice = short or ordinal or _CONFIRM_RECORD.fullmatch(clause)
    if not choice or len(history) < 3:
        return None
    old_question, shown = history[-2:]
    if (old_question.get('role') != 'user' or shown.get('role') != 'assistant'
            or not _complete_tail(history, old_question)):
        return None
    request = _field_request(old_question['content'].strip())
    if request:
        source = next(_scoped_records(history[:-2], request), None)
        conflict = _conflict(request, history, source) if source else None
    else:
        selected = _selected_job(old_question['content'], history[:-2])
        if not selected or history[-3]['message_id'] >= old_question['message_id']:
            return None
        request, conflict = selected
    if (not request or not request['item'].strip() or (scope is not None and not _same_field(request, scope))
            or (not short and not ordinal and not _same_field(choice, request)) or not conflict
            or shown['content'] != conflict['交件原文']):
        return None
    options = conflict.get('可選原值', ())
    if ordinal:
        if DOCUMENT_PAIR not in conflict:
            return None
        value = ordinal_value(ordinal, options)
    else:
        value = choice['value']
    if value is None or value not in options:
        return None
    job = {key: conflict[key] for key in ('工作選擇訊息', '工作選擇原句') if key in conflict}
    if DOCUMENT_PAIR in conflict:
        job[DOCUMENT_PAIR] = conflict[DOCUMENT_PAIR]
    return {**job, '採用來源': [*conflict['採用來源'], old_question['message_id'], shown['message_id']],
            '正式欄位': conflict['待釐清欄位'], '本輪定案': clause, '交件原文': value}



def continued_conflict(question, history):
    request = _field_request(question.strip())
    if not request or not request['item'].strip():
        return None
    pending = withdrawal = None
    for index in range(len(history) - 1, -1, -1):
        row = history[index]
        if row.get('role') != 'user':
            continue
        content = row.get('content')
        if row.get('truncated') is not False or not isinstance(content, str):
            return None
        text = content.strip()
        if _field_request(text):
            continue
        if proposal := _PROPOSAL.fullmatch(text):
            if pending is None and _same_field(proposal, request):
                pending = row
            continue
        if revoked := _WITHDRAWAL.fullmatch(text):
            if withdrawal is None and _same_field(revoked, request):
                withdrawal = row
            continue
        statement = _REGISTERED.fullmatch(text) or _CONFLICT.fullmatch(text) or _CONFIRMED_CHANGE.fullmatch(text)
        if statement and not _same_field(statement, request):
            continue
        resolved = resolved_conflict(text, history[:index], scope=request)
        if not resolved or not _complete_tail(history, row):
            return None
        references = [*resolved['採用來源'], row['message_id']]
        if withdrawal:
            references.append(withdrawal['message_id'])
        if pending:
            references.append(pending['message_id'])
        result = {'採用來源': sorted(references)}
        if DOCUMENT_PAIR in resolved:
            result[DOCUMENT_PAIR] = resolved[DOCUMENT_PAIR]
        if pending:
            result['另述的提案訊息'] = pending['message_id']
        if withdrawal:
            return {**result, '待釐清欄位': resolved['正式欄位'], '根據撤回訊息': withdrawal['message_id'],
                    '原有定案訊息': row['message_id'], '交件原文': _question(request)}
        return {**result, '正式欄位': resolved['正式欄位'], '有效訊息': row['message_id'],
                '有效原句': row['content'], '交件原文': resolved['交件原文']}
    return None


def confirmed_for_request(question, history):
    request = _CONFIRMED_REQUEST.fullmatch(question.strip())
    if not request:
        return None
    users = [row for row in history if row.get('role') == 'user']
    if len(users) < 2:
        return None
    earlier, latest = users[-2:]
    if not _complete_tail(history, earlier):
        return None
    text = earlier['content'].strip()
    first = _EXISTING.match(text)
    second = _EXISTING.fullmatch(text[first.end():].lstrip()) if first else None
    changed = _CONFIRMED_CHANGE.fullmatch(latest['content'].strip())
    if not second or not changed or first['item'] == second['item']:
        return None
    if {first['field'], second['field'], changed['field']} != {request['field']}:
        return None
    originals = {row['item']: row for row in (first, second)}
    if changed['item'] not in originals or request['item'] not in originals:
        return None
    source, message_id = originals[request['item']], earlier['message_id']
    if changed['item'] == request['item']:
        source, message_id = changed, latest['message_id']
    return {'採用來源': [earlier['message_id'], latest['message_id']],
            '正式欄位': f"{request['item']}的{request['field']}", '有效訊息': message_id,
            '有效原句': source[0], '交件原文': source['value']}
