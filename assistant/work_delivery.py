"""Source-verified delivery and original-record lookup for named work."""
import json
import re

from . import current_chat_field, withdrawn_choice as records


_FIELD_NAME = r'[\u3400-\u9fff]{2,20}'
_READ_ONLY = r'(?:只查原文[。，,.] *)?'
_REQUEST = re.compile(
    rf'(?:請)?(?:照|依|按){records._JOB}(?:這次|本次)?(?:已)?選定的品項交件[，,。.] *'
    r'只(?:輸出|交付)一行(?:緊湊)? *JSON[，,。.] *依序填「品項」[、，,] *'
    rf'「(?P<first>{_FIELD_NAME})」[、，,] *「(?P<second>{_FIELD_NAME})」[。.]?')
_ORIGINAL_REQUEST = re.compile(
    rf'{_READ_ONLY}(?:請)?查(?:閱|看)?{records._JOB}(?:這次|本次)?(?:已)?選定品項的「(?P<field>{_FIELD_NAME})」在'
    rf'(?P<historical>舊版)?「(?P<first>{records._DOCUMENT_NAME})」'
    rf'(?:(?:和|與)「(?P<second>{records._DOCUMENT_NAME})」)?的原文[，,。.] *只回一行 *JSON'
    r'(?: *(?P<array>陣列[，,] *依序只列原值)|(?P<keyed>[，,] *鍵用舊版名稱[，,] *值用原值))?[。.]?')
_RESUME = re.compile(
    rf'(?:(?:查完|看完原件)了?[，,] *)?(?:請)?(?:接續|接著|繼續|回到)(?:{records._JOB})?'
    r'(?:剛才|剛剛|原來)(?:的|還沒完成的|沒交完的)交件'
    r'(?:[，,] *重列(?:剛才|等待)的問題)?[。.]?')
_RELIST_OPTIONS = r'(?:剛才的)?(?:兩份(?:原件)?(?:的?選項)?|選項)'
_RELIST_VERB = r'(?:重列|再列(?:一遍|一次))'
_RELIST_SEPARATOR = r'(?:[，,] *(?:中間)?用(?:頓號|「、」)(?:隔開)?)?'
_RELIST = re.compile(
    rf'(?:請)?(?:(?:(?:把)?{_RELIST_OPTIONS}{_RELIST_VERB}|{_RELIST_VERB}{_RELIST_OPTIONS})'
    r'(?:[，,] *(?:我還(?:沒選|在想)|我想先確認選項))?'
    r'|照原話再問(?:我)?一次|把剛才的問題再問一次'
    r'|(?P<values>(?:只|(?:照|按)原(?:來的)?問題的順序(?:只)?)(?:重列|列出)兩個原值'
    rf'{_RELIST_SEPARATOR}))[。.]?')
_LOOKUP_RELIST = re.compile(
    rf'{_READ_ONLY}(?:請)?(?:照|按)(?:(?:剛才|最近|上一輪)查閱|剛讀原件時)的(?:順序|次序)'
    rf'(?:重列兩個原值{_RELIST_SEPARATOR}'
    r'|[，,] *(?P<array>(?:逐項還原兩筆記載為|只?回|重列成)一行 *JSON *原值陣列))[。.]?')
_ORDINAL_REASON = re.compile(
    r'[。.] *(?:(?:如果|若|倘若|要是)(?:目前)?(?:這?兩(?:份(?:原件)?|筆))?(?:都)?'
    r'(?:仍待核准|還沒核准|尚未核准|在等覆核|沒有核定的版本|還不能正式採用)'
    r'|(?:兩份(?:原件)?還沒放行|審查未完成)(?:的話|時))[，,] *'
    r'(?:請|麻煩)?(?:先)?(?:說明(?:原因|為什麼)|交代(?:目前不能採用的)?理由|講原因|解釋還缺什麼確認'
    r'|告訴我卡住的原因|說清楚原因)[，,] *(?:再|接著|然後)'
    r'(?:問同一欄|問我這欄|確認原欄|問一遍原欄|請我確認該欄|回到同一個待答欄位|針對原欄提問)[。.]?\Z')
_KEEP_FORMAT = re.compile(r'(?:請)?(?:仍|繼續)照原來的交件格式[。.]?')
_LITERAL_FORMAT = re.compile(r'(?:請)?交件(?:格式)?改成只回(?:剛才|剛剛)那一欄的原值[。.]?')
_JSON_FORMAT = re.compile(
    r'(?:請)?交件格式改成(?:一行 *)?JSON[，,] *依序填「品項」[、，,] *'
    rf'「(?P<first>{_FIELD_NAME})」[、，,] *「(?P<second>{_FIELD_NAME})」[。.]?')
_FILL = re.compile(rf'(?:就)?填{records._VALUE}[。.]?')
RESUME_LOOKUPS = '續接查閱訊息'
RESUME_CURRENT_FIELDS = '續接現行欄位查閱'
RESUME_PENDING = '續接待補答覆'
LITERAL_REQUEST = '原單值查詢'
LITERAL_CONTINUATION = '單值續接'
FORMAT_DECISION = '格式要求原句'
WITHDRAWAL_DECISION = '本輪撤回原句'
RELIST_DECISION = '重列選項原句'
RELIST_QUESTION = '重列前的待問原文'
HISTORY_KEY = 'work_source_history'
BATCH_LOOKUPS = 'work_verified_batch_lookups'
HISTORY_LIMIT = 40
LOCAL_MODE = 'local_verified_work_delivery'
LOCAL_PARENT = 'verified_work_parent'
PARENT_CHANGED = '待補的交件問題已變更，請重新載入對話後核對對象與欄位。'
_HISTORY_BYTES = 24000


def _ordinal_with_reason(text):
    if reason := _ORDINAL_REASON.search(text):
        return records._ORDERED.fullmatch(text[:reason.start()].rstrip())


def _short(text):
    return (records._PICK_RECORD.fullmatch(text) or _FILL.fullmatch(text) or records._ORDERED.fullmatch(text)
            or records._PICK_DOCUMENT.fullmatch(text) or _ordinal_with_reason(text))


def _named_update(text):
    return (records._JOB_APPROVE_DOCUMENT.fullmatch(text) or records._CONFIRMED_CHANGE.fullmatch(text)
            or records._REGISTERED.fullmatch(text))


def _request(text):
    match = _REQUEST.fullmatch(text.strip())
    if match and match['first'] != match['second'] and '品項' not in (match['first'], match['second']):
        return match
    return None


def matches_json_request(question):
    return _request(question) is not None


def _local_reply(question):
    text = question.strip()
    return (_FILL.fullmatch(text) or records._PICK_RECORD.fullmatch(text)
            or records._CONFIRMED_CHANGE.fullmatch(text) or records._REGISTERED.fullmatch(text)
            or records._WITHDRAWAL.fullmatch(text))


def matches_local_reply(question):
    return _local_reply(question) is not None or _RESUME.fullmatch(question.strip()) is not None


def _field_lookup_tail(history, batch_lookups=()):
    end = len(history)
    while end >= 4:
        question, answer = history[end - 2:end]
        if (question['role'] != 'user' or answer['role'] != 'assistant'
                or not (current_chat_field.parse(question['content'])
                        or (question['message_id'], answer['message_id']) in batch_lookups)
                or not records._complete_tail(history, question)):
            break
        end -= 2
    return end


def _lookup_pairs(history):
    return [[question['message_id'], answer['message_id']]
            for question, answer in zip(history[::2], history[1::2], strict=True)]


def _batch_lookup_candidates(history):
    return [(question['message_id'], answer['message_id']) for question, answer in zip(history, history[1:])
            if question.get('role') == 'user' and answer.get('role') == 'assistant'
            and question.get('truncated') is False and answer.get('truncated') is False
            and current_chat_field.parse_batch(question.get('content'))]


def with_verified_batch_lookups(store, sid, context):
    if context.get('response_mode') != LOCAL_MODE:
        return context
    candidates = _batch_lookup_candidates(source_history(context) or [])
    if not candidates:
        return context
    with store.connect() as db:
        db.execute('BEGIN')
        pairs = [list(pair) for pair in candidates if _verified_current_fields(db, sid, [list(pair)])]
    return {**context, BATCH_LOOKUPS: pairs} if pairs else context


def _verified_current_fields(db, sid, pairs):
    from . import confirmed_answer_read
    from .local_answer_receipts import MAX_TEXT_BYTES, checked_row, load_context

    if (not isinstance(pairs, list) or len(pairs) > HISTORY_LIMIT // 2
            or any(not isinstance(pair, list) or len(pair) != 2 or any(
                type(mid) is not int or not 0 < mid < 2**63 for mid in pair) or pair[0] >= pair[1] for pair in pairs)):
        return False
    for user_id, answer_id in pairs:
        row = db.execute('''SELECT CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
            FROM answer_contexts c JOIN answer_runs r ON r.answer_message_id=c.message_id
            WHERE r.session_id=? AND r.user_message_id=? AND c.message_id=?''',
                         (MAX_TEXT_BYTES, sid, user_id, answer_id)).fetchone()
        if row is None:
            return False
        try:
            context = load_context(row[0])
            if not isinstance(context, dict) or context.get('response_mode') != confirmed_answer_read.MODE:
                return False
            receipt = checked_row(db, answer_id, context, confirmed_answer_read.MODE,
                                  confirmed_answer_read.FIELD, confirmed_answer_read.validate,
                                  validate_origin=confirmed_answer_read.validate_origin)
        except ValueError:
            return False
        if receipt['plan']['policy'] not in current_chat_field.POLICIES:
            return False
    return True


def _checked_delivery(db, parent):
    from .response_delivery import _check_scoped_choice

    try:
        _check_scoped_choice(db, parent[0], parent[1]['交件原文'])
    except ValueError:
        return False
    return True


def local_resume_anchor(db, sid, before=2**63 - 1, *, include_batch=True):
    from .local_answer_receipts import MAX_TEXT_BYTES

    rows = db.execute('''SELECT id,role,CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
        FROM messages WHERE session_id=? AND id<? AND id NOT IN (SELECT message_id FROM local_memory_messages)
        ORDER BY id DESC LIMIT ?''', (MAX_TEXT_BYTES, sid, before, HISTORY_LIMIT))
    history = [{'message_id': mid, 'role': role, 'content': text, 'truncated': text is None}
               for mid, role, text in reversed(rows.fetchall())]
    edge = _field_lookup_tail(history, _batch_lookup_candidates(history) if include_batch else ())
    if edge == len(history):
        return None
    parent = local_delivery_answer(db, sid, before=history[edge]['message_id'])
    if (parent and parent[1].get('待補欄名') and _checked_delivery(db, parent)
            and _verified_current_fields(db, sid, _lookup_pairs(history[edge:]))):
        return parent
    return None


def local_delivery_answer(db, sid, before=2**63 - 1):
    from . import answer_runs, pending_choices
    from .local_answer_receipts import MAX_TEXT_BYTES, load_context

    rows = db.execute('''SELECT id,role,content FROM messages WHERE session_id=? AND id<?
        AND id NOT IN (SELECT message_id FROM local_memory_messages) ORDER BY id DESC LIMIT 2''',
                      (sid, before)).fetchall()
    if len(rows) != 2 or rows[0][1] != 'assistant' or rows[1][1] != 'user':
        return None
    shown, question = rows
    saved = db.execute('''SELECT c.payload FROM answer_contexts c JOIN answer_runs r ON r.answer_message_id=c.message_id
        WHERE c.message_id=? AND r.session_id=? AND r.user_message_id=? AND r.status='succeeded'
        AND length(CAST(c.payload AS BLOB))<=?''', (shown[0], sid, question[0], MAX_TEXT_BYTES)).fetchone()
    if not saved:
        return None
    context = load_context(saved[0])
    if (not isinstance(context, dict) or context.get('response_mode') != LOCAL_MODE
            or context.get(answer_runs.ORIGIN_FIELD) != 'local_tool' or context.get('current_request') != question[2]):
        return None
    decision = context.get('decision_sources')
    if not isinstance(decision, dict) or not decision.get('具名工作JSON'):
        return None
    method = pending_choices.CLARIFICATION_METHOD if decision.get('待補欄名') else pending_choices.CONFIRMED_METHOD
    if pending_choices.verified_output(context) != (shown[2], method):
        return None
    return shown[0], decision


def withdrawal_fields(plan):
    return [entry['欄名'] for entry in plan['交件欄位來源']] if not plan.get('待補欄名') else []


def local_reply_parent(db, sid, question, before=2**63 - 1, *, include_batch=True):
    if resume := _RESUME.fullmatch(question.strip()):
        parent = local_resume_anchor(db, sid, before, include_batch=include_batch)
        if parent and (resume['job'] is None or _request(parent[1]['具名工作JSON'])['job'] == resume['job']):
            return parent
        return None
    parent = local_delivery_answer(db, sid, before)
    if (parent and accepts_local_reply(question, parent[1])
            and (RESUME_CURRENT_FIELDS not in parent[1] or _checked_delivery(db, parent))):
        return parent
    return None


def accepts_local_reply(question, parent):
    reply = _local_reply(question)
    if not reply:
        return False
    if reply.re is records._WITHDRAWAL:
        return reply['item'] == parent['選定品項'] and reply['field'] in withdrawal_fields(parent)
    if not parent.get('待補欄名') or not reply['value'].strip():
        return False
    options = parent['可選原值']
    if reply.re is _FILL:
        return not options
    if reply.re is not records._PICK_RECORD and (reply['item'], reply['field']) != (parent['選定品項'], parent['待補欄名']):
        return False
    return reply['value'] in options if options else reply.re is not records._PICK_RECORD


def check_local_parent(db, context, sid, uid):
    verified = context.get(BATCH_LOOKUPS)
    if BATCH_LOOKUPS in context:
        history = source_history(context)
        if (context.get('response_mode') != LOCAL_MODE or not history or not verified
                or not _verified_current_fields(db, sid, verified)
                or _bound_batch_lookups(history, verified) is None):
            raise ValueError(PARENT_CHANGED)
    if LOCAL_PARENT in context:
        parent = local_reply_parent(db, sid, context['current_request'], before=uid, include_batch=bool(verified))
        if context.get('response_mode') != LOCAL_MODE or parent is None or context[LOCAL_PARENT] != parent[0]:
            raise ValueError(PARENT_CHANGED)
    pairs = context.get('decision_sources', {}).get(RESUME_CURRENT_FIELDS, [])
    if pairs and not _verified_current_fields(db, sid, pairs):
        raise ValueError(PARENT_CHANGED)


def original_request(text):
    match = _ORIGINAL_REQUEST.fullmatch(text.strip())
    if (match and match['first'].strip() and bool(match['historical']) != bool(match['second'])
            and not (match['historical'] and match['array']) and not (match['second'] and match['keyed'])
            and (not match['second'] or (match['second'].strip() and match['second'] != match['first']))):
        return match
    return None


def _previous_request(sources):
    form = sources.get('具名工作JSON')
    return _request(form) if form else records._JOB_REQUEST.fullmatch(sources.get(LITERAL_REQUEST, '').strip())


def _format_action(text):
    action = _KEEP_FORMAT.fullmatch(text) or _LITERAL_FORMAT.fullmatch(text)
    if action:
        return action
    match = _JSON_FORMAT.fullmatch(text)
    if match and match['first'] != match['second'] and '品項' not in (match['first'], match['second']):
        return match
    return None


def _compound_approval(text):
    approval = records._JOB_APPROVE_DOCUMENT.match(text)
    if approval:
        action = _format_action(text[approval.end():].strip())
    else:
        separator = re.search(r'[。.]', text)
        if not separator:
            return None
        action = _format_action(text[:separator.end()])
        approval = records._JOB_APPROVE_DOCUMENT.fullmatch(text[separator.end():].strip())
    return (action, approval) if action and approval else None


def is_original_lookup(text, job):
    lookup = original_request(text)
    return bool(lookup and lookup['job'] == job)


def accepts_history(question):
    text = question.strip()
    return bool(_request(text) or original_request(text) or _RESUME.fullmatch(text) or _format_action(text)
                or _RELIST.fullmatch(text) or _LOOKUP_RELIST.fullmatch(text)
                or _short(text) or _named_update(text) or _compound_approval(text) or records._WITHDRAWAL.fullmatch(text))


def source_history(context):
    recent = context.get('recent_conversation', [])
    if HISTORY_KEY not in context:
        return recent
    rows = context[HISTORY_KEY]
    if (not isinstance(rows, list) or not recent or not len(recent) < len(rows) <= HISTORY_LIMIT
            or rows[-len(recent):] != recent):
        return None
    try:
        if (not records._complete_tail(rows, rows[0])
                or sum(len(row['content'].encode('utf8')) for row in rows) > _HISTORY_BYTES):
            return None
    except (AttributeError, KeyError, TypeError, UnicodeError):
        return None
    return rows


def extended_context(context, history):
    rows = [{'message_id': row['id'], 'role': row['role'], 'content': row['content'], 'truncated': False}
            for row in history]
    extended = {**context, HISTORY_KEY: rows}
    if source_history(extended):
        return extended
    return None


def _recorded_choices(job, history, checked, *, legacy_pending_fill=False):
    # Interpret an abbreviated reply only after reproducing the question and its actual answer.
    normalized = list(history)
    confirmations = {}
    for index, (row, reply) in enumerate(zip(history, history[1:])):
        if (row.get('role') != 'user' or reply.get('role') != 'assistant'
                or row.get('truncated') is not False or reply.get('truncated') is not False
                or not isinstance(row.get('content'), str)):
            continue
        text = row['content'].strip()
        if _LOOKUP_RELIST.fullmatch(text):
            if verified := _verified_lookup(history, index + 2, checked, legacy_pending_fill):
                start, lookup, _ = verified
                if lookup['job'] == job:
                    normalized[index] = {**row, 'content': history[start]['content']}
            continue
        resume = _RESUME.fullmatch(text)
        relative = (resume and resume['job'] is None) or _format_action(text) or _RELIST.fullmatch(text)
        compound = _compound_approval(text)
        if not relative and not compound and not _short(text):
            continue
        if index not in checked:
            checked[index] = _for_request(row['content'], history[:index], 2, checked, legacy_pending_fill)
        proof = checked[index]
        if not proof:
            continue
        if compound:
            request = _previous_request(proof)
            approval = compound[1][0]
            if (request and request['job'] == job and reply['content'] == proof['交件原文']
                    and proof.get('本輪定案') == approval):
                normalized[index] = {**row, 'content': approval}
                confirmations[row['message_id']] = proof
            continue
        if relative:
            request = _previous_request(proof)
            if request and request['job'] == job and reply['content'] == proof['交件原文']:
                normalized[index] = {**row, 'content': request[0]}
            continue
        if reply['content'] != proof['交件原文']:
            if ('未採用簡答' not in proof or legacy_pending_fill or not _FILL.fullmatch(row['content'].strip())):
                continue
            # An old delivery can be reproduced for history without reviving its unapproved value.
            original = _for_request(row['content'], history[:index], 2, {}, True)
            if not original or reply['content'] != original['交件原文']:
                continue
        request = _previous_request(proof)
        if not request or request['job'] != job:
            continue
        if '未採用簡答' in proof:
            normalized[index] = {**row, 'content': request[0]}
            continue
        if '本輪確認簡答' not in proof:
            continue
        item = proof['選定品項']
        confirmed = proof['本輪確認簡答']
        text = f"「{item}」的{confirmed['欄名']}正式登錄為「{confirmed['值']}」。"
        normalized[index] = {**row, 'content': text}
        confirmations[row['message_id']] = proof
    return normalized, confirmations


def _selection(job, history, checked, legacy_pending_fill):
    def read_only(text):
        resume = _RESUME.fullmatch(text)
        return _request(text) or current_chat_field.parse(text) or (resume and resume['job'] == job)

    lookup_ids = {mid for pair in checked.get(BATCH_LOOKUPS, ()) for mid in pair}

    def scoped(rows, *, include_original=False):
        visible = [row for row in rows if row['message_id'] not in lookup_ids] if lookup_ids else rows
        if include_original:
            return records.job_selection(visible, job, read_only=lambda text: read_only(text) or is_original_lookup(text, job))
        return records.job_selection(visible, job, read_only=read_only)

    selection = scoped(history)
    normalized = history
    confirmations = {}
    if not selection:
        normalized, confirmations = _recorded_choices(job, history, checked, legacy_pending_fill=legacy_pending_fill)
        selection = scoped(normalized)
    if not selection:
        selection = scoped(normalized, include_original=True)
    return selection, confirmations


def _snapshot(request, history, checked, legacy_pending_fill, *, approval=None):
    selection, confirmations = _selection(request['job'], history, checked, legacy_pending_fill)
    if not selection:
        return None
    name, events, job = selection
    fields = {}
    for field in (request['first'], request['second']):
        scope = {'item': name, 'field': field}
        state = records.job_field(events, job, scope, approval=approval if records._same_field(approval, scope) else None)
        proof = confirmations.get(state.get('有效訊息')) if state else None
        if proof:
            references = set(state['採用來源']) | set(proof['採用來源'])
            state = {**state, '有效原句': proof['本輪定案'], '採用來源': sorted(references)}
            if records.DOCUMENT_PAIR in proof:
                state[records.DOCUMENT_PAIR] = proof[records.DOCUMENT_PAIR]
            if RESUME_CURRENT_FIELDS in proof:
                state[RESUME_CURRENT_FIELDS] = proof[RESUME_CURRENT_FIELDS]
        fields[field] = state
    return name, job, fields


def _lookup_originals(request, history, checked, legacy_pending_fill):
    selection, _ = _selection(request['job'], history, checked, legacy_pending_fill)
    if not selection:
        return None
    item, events, job = selection
    field = request['field']
    scope = {'item': item, 'field': field}
    names = (request['first'],) if request['historical'] else (request['first'], request['second'])
    values = {name: set() for name in names}
    linked = set()
    for row, clause in records._scope_updates(events, scope):
        if clause.re is records._JOB_DOCUMENT_ENTRY and clause['name'] in values:
            values[clause['name']].add(clause['value'])
            linked.add(row['message_id'])
    target = f'{item}的{field}'
    sources = {**job, '採用來源': sorted(set(job['採用來源']) | linked), records.DOCUMENT_PAIR: sorted(linked),
               '查閱欄位': target, '查閱方式': '舊版記載' if request['historical'] else '原件記載'}
    output = {}
    for name, observed in values.items():
        value = next(iter(observed)) if len(observed) == 1 else None
        if not value or not value.strip():
            return {**sources, '待釐清欄位': target, '交件原文': f'請確認原件「{name}」上「{item}」的{field}原文？'}
        output[name] = value
    if request['array']:
        output = list(output.values())
    elif request['historical'] and not request['keyed']:
        output = {'舊版': names[0], '原值': output[names[0]]}
    return {**sources, '交件原文': json.dumps(output, ensure_ascii=False, separators=(',', ':'))}


def _lookup_relist_value(action, source):
    return source if action['array'] else '、'.join(json.loads(source))


def _verified_lookup(history, end, checked, legacy_pending_fill):
    start = end - 2
    while start >= 0:
        text = history[start].get('content')
        if not isinstance(text, str) or not _LOOKUP_RELIST.fullmatch(text.strip()):
            break
        start -= 2
    if start < 0 or not records._complete_tail(history[:end], history[start]):
        return None
    for index in range(start, end, 2):
        if (history[index]['role'], history[index + 1]['role']) != ('user', 'assistant'):
            return None
    lookup = original_request(history[start]['content'])
    if not lookup or (start + 2 != end and not lookup['array']):
        return None
    proof = _lookup_originals(lookup, history[:start], checked, legacy_pending_fill)
    if not proof or '待釐清欄位' in proof or proof['交件原文'] != history[start + 1]['content']:
        return None
    for index in range(start + 2, end, 2):
        action = _LOOKUP_RELIST.fullmatch(history[index]['content'].strip())
        if history[index + 1]['content'] != _lookup_relist_value(action, proof['交件原文']):
            return None
    return start, lookup, proof


def _relist_lookup(action, history, checked, legacy_pending_fill):
    verified = _verified_lookup(history, len(history), checked, legacy_pending_fill)
    if not verified:
        return None
    start, lookup, proof = verified
    if not lookup['array']:
        return None
    chain = history[start:]
    return {**proof, RESUME_LOOKUPS: [row['message_id'] for row in chain[::2]],
            '採用來源': sorted({*proof['採用來源'], *(row['message_id'] for row in chain)}),
            '交件原文': _lookup_relist_value(action, proof['交件原文'])}


def _render(request, name, job, fields, *, previous_sources=(), confirmed=None):
    values = {'品項': name}
    references = set(job['採用來源']) | set(previous_sources)
    observed = []
    links = {key: set() for key in records.LINKED_SOURCES}
    lookup_pairs = []
    missing = None
    for field, state in fields.items():
        if state:
            references.update(state.get('採用來源', ()))
            lookup_pairs.extend(state.get(RESUME_CURRENT_FIELDS, ()))
            for key, source_ids in links.items():
                source_ids.update(state.get(key, ()))
        if state and '正式欄位' in state:
            values[field] = state['交件原文']
            source = {'欄名': field, '原句': state['有效原句'], '訊息': state.get('有效訊息')}
            if '採用提案' in state:
                source['採用提案'] = state['採用提案']
            observed.append(source)
        elif missing is None:
            missing = field, state
    sources = {**job, '採用來源': sorted(references), '具名工作JSON': request[0],
               '選定品項': name, '交件欄位來源': observed}
    sources.update({key: sorted(ids) for key, ids in links.items() if ids})
    if lookup_pairs:
        sources[RESUME_CURRENT_FIELDS] = _merge_lookup_pairs(lookup_pairs)
    if confirmed:
        sources['本輪定案'] = confirmed
    if missing:
        field, state = missing
        scope = {'item': name, 'field': field}
        answer = state['交件原文'] if state else records._question(scope)
        pending_sources = {state[key] for key in
                           ('根據撤回訊息', '根據未定案訊息', '根據衝突紀錄', '另述的提案訊息')
                           if key in state} if state else set()
        if state:
            pending_sources.update(state.get('待核對提案訊息', ()))
            pending_sources.update(state.get(records.DOCUMENT_PAIR, ()))
        return {**sources, '待釐清欄位': f'{name}的{field}', '待補欄名': field,
                '待補欄來源': sorted(pending_sources),
                '可選原值': state.get('可選原值', []) if state else [], '交件原文': answer}
    return {**sources, '正式欄位': '、'.join(values), '交件原文': json.dumps(
        values, ensure_ascii=False, separators=(',', ':'))}


def _bound_batch_lookups(history, pairs):
    if not isinstance(pairs, list):
        return None
    candidates = [list(pair) for pair in _batch_lookup_candidates(history)]
    bound = [pair for pair in candidates if pair in pairs]
    return tuple(map(tuple, bound)) if bound == pairs else None


def for_request(question, history, *, legacy_pending_fill=False, batch_lookups=None):
    checked = {}
    if batch_lookups is not None:
        if (bound := _bound_batch_lookups(history, batch_lookups)) is None:
            return None
        checked[BATCH_LOOKUPS] = bound
    return _for_request(question, history, 2, checked, legacy_pending_fill)


def _literal_question(question, history):
    selected = records._selected_job(question, history)
    if selected:
        scope, state = selected
        if '待釐清欄位' in state and records.DOCUMENT_PAIR in state:
            return {**state, LITERAL_REQUEST: question, LITERAL_CONTINUATION: True, '選定品項': scope['item']}
    return None


def _last_pending(history, remaining, checked, legacy_pending_fill):
    if len(history) < 2:
        return None
    before, shown = history[-2:]
    if before.get('role') != 'user' or shown.get('role') != 'assistant' or not records._complete_tail(history, before):
        return None
    prefix = history[:-2]
    old = (_for_request(before['content'], prefix, remaining, checked, legacy_pending_fill)
           or _literal_question(before['content'], prefix))
    if not old or '待釐清欄位' not in old or shown['content'] != old['交件原文']:
        return None
    return {**old, '採用來源': sorted({*old['採用來源'], before['message_id'], shown['message_id']})}


def _resume_delivery(job, history, remaining, checked, legacy_pending_fill):
    end = len(history)
    lookup_ids, documents, references, selections = set(), set(), set(), set()
    while end >= 4:
        row = history[end - 2]
        if row.get('role') != 'user' or not isinstance(row.get('content'), str):
            return None
        if not (original_request(row['content']) or _LOOKUP_RELIST.fullmatch(row['content'].strip())):
            break
        verified = _verified_lookup(history, end, checked, legacy_pending_fill)
        if not verified:
            return None
        start, lookup, proof = verified
        if job is None:
            job = lookup['job']
        if lookup['job'] != job or not records._complete_tail(history, history[start]):
            return None
        lookup_ids.update(history[index]['message_id'] for index in range(start, end, 2))
        references.update(proof['採用來源'])
        references.update(row['message_id'] for row in history[start:end])
        documents.update(proof[records.DOCUMENT_PAIR])
        selections.add(proof['工作選擇訊息'])
        end = start
    if not lookup_ids:
        return None
    old = _last_pending(history[:end], remaining, checked, legacy_pending_fill)
    if not old:
        return None
    request = _previous_request(old)
    if not request or request['job'] != job or selections != {old['工作選擇訊息']}:
        return None
    return {
        **old,
        **({LITERAL_CONTINUATION: True} if request.re is records._JOB_REQUEST else {}),
        RESUME_LOOKUPS: sorted(lookup_ids | set(old.get(RESUME_LOOKUPS, ()))),
        records.DOCUMENT_PAIR: sorted(documents | set(old.get(records.DOCUMENT_PAIR, ()))),
        '採用來源': sorted(references | set(old['採用來源'])),
    }


def _merge_lookup_pairs(pairs):
    return [list(pair) for pair in sorted({tuple(pair) for pair in pairs})]


def _resume_current_lookup(job, history, remaining, checked, legacy_pending_fill):
    edge = _field_lookup_tail(history, checked.get(BATCH_LOOKUPS, ()))
    if edge == len(history):
        return None
    old = _last_pending(history[:edge], remaining, checked, legacy_pending_fill)
    if not old or '具名工作JSON' not in old or (job is not None and _request(old['具名工作JSON'])['job'] != job):
        return None
    lookups = history[edge:]
    pairs = [*old.get(RESUME_CURRENT_FIELDS, []), *_lookup_pairs(lookups)]
    return {**old, '採用來源': sorted(set(old['採用來源']) | {row['message_id'] for row in lookups}),
            RESUME_CURRENT_FIELDS: _merge_lookup_pairs(pairs), RESUME_PENDING: history[edge-1]['message_id']}


def _carry_delivery_context(result, old):
    if RESUME_CURRENT_FIELDS in old:
        result[RESUME_CURRENT_FIELDS] = _merge_lookup_pairs([
            *result.get(RESUME_CURRENT_FIELDS, []), *old[RESUME_CURRENT_FIELDS]])
    for key in (RESUME_LOOKUPS, FORMAT_DECISION, RELIST_DECISION):
        if key in old:
            result[key] = old[key]
    if RESUME_LOOKUPS in old:
        result[records.DOCUMENT_PAIR] = sorted(set(result.get(records.DOCUMENT_PAIR, ())) | set(old[records.DOCUMENT_PAIR]))
    return result


def _pending_prompt(sources):
    return sources.get(RELIST_QUESTION, sources['交件原文']).removeprefix(records.PENDING_REPLY_PREFIX)


def _relist_delivery(old, values, history):
    if not old or not old.get('選定品項') or not old.get(records.DOCUMENT_PAIR):
        return None
    request = _previous_request(old)
    if not request:
        return None
    field = old['待補欄名'] if request.re is _REQUEST else request['field']
    scope = {'item': old['選定品項'], 'field': field}
    sources = old[records.DOCUMENT_PAIR]
    question = _pending_prompt(old)
    result = dict(old)
    result.pop(RELIST_QUESTION, None)
    if records.documents_pending(scope, sources, history):
        answer = records.PENDING_REPLY_PREFIX + question
    elif len(old.get('可選原值', ())) != 2 or not records.document_names(scope, sources, history):
        return None
    elif values:
        result[RELIST_QUESTION] = question
        answer = '、'.join(old['可選原值'])
    else:
        answer = question
    return {**result, '交件原文': answer}


def _relist(action, history, remaining, checked, legacy_pending_fill):
    old = (_last_pending(history, remaining, checked, legacy_pending_fill)
           or _resume_delivery(None, history, remaining, checked, legacy_pending_fill))
    if result := _relist_delivery(old, action['values'], history):
        return {**result, RELIST_DECISION: action[0]}
    return None


def _change_format(action, history, remaining, checked, legacy_pending_fill, *, approval=None):
    old = (_last_pending(history, remaining, checked, legacy_pending_fill)
           or _resume_delivery(None, history, remaining, checked, legacy_pending_fill))
    request = _previous_request(old) if old else None
    if not request or not old.get(records.DOCUMENT_PAIR):
        return None
    if action.re is _KEEP_FORMAT:
        return {**old, FORMAT_DECISION: action[0]}
    job = request['job']
    field = old['待補欄名'] if request.re is _REQUEST else request['field']
    if action.re is _JSON_FORMAT:
        if field not in (action['first'], action['second']):
            return None
        canonical = (f'依「{job}」選定的品項交件，只輸出一行 JSON，'
                     f'依序填「品項」、「{action["first"]}」、「{action["second"]}」。')
        requested = _request(canonical)
        if approval and not records._same_field(approval, {'item': old['選定品項'], 'field': field}):
            return None
        snapshot = _snapshot(requested, history, checked, legacy_pending_fill, approval=approval)
        if not snapshot or snapshot[1]['工作選擇訊息'] != old['工作選擇訊息']:
            return None
        state = snapshot[2][field]
        confirmed = approval[0] if approval and state and '正式欄位' in state else None
        result = _render(requested, *snapshot, previous_sources=old['採用來源'], confirmed=confirmed)
        if approval:
            return {**_carry_delivery_context(result, old), FORMAT_DECISION: action[0]} if confirmed else None
        if result.get('待補欄名') != field:
            return None
    else:
        selection, _ = _selection(job, history, checked, legacy_pending_fill)
        if not selection or selection[2]['工作選擇訊息'] != old['工作選擇訊息']:
            return None
        item, events, sources = selection
        state = records.job_field(events, sources, {'item': item, 'field': field})
        if not state or '待釐清欄位' not in state:
            return None
        result = {
            **state, '採用來源': sorted({*old['採用來源'], *state['採用來源']}),
            LITERAL_REQUEST: f'依「{job}」選定的品項填{field}，只回原值。',
            LITERAL_CONTINUATION: True, '選定品項': item,
        }
    if _pending_prompt(old) != result['交件原文']:
        return None
    result['交件原文'] = old['交件原文']
    if RELIST_QUESTION in old:
        result[RELIST_QUESTION] = old[RELIST_QUESTION]
    result[records.DOCUMENT_PAIR] = sorted(set(result.get(records.DOCUMENT_PAIR, ())) | set(old[records.DOCUMENT_PAIR]))
    return {**_carry_delivery_context(result, old), FORMAT_DECISION: action[0]}


def _short_value(short, state, scope, history, options):
    if short.re is records._ORDERED:
        return records.ordinal_value(short, options)
    if short.re is records._PICK_DOCUMENT:
        conflict = state.get('根據衝突紀錄') if state else None
        if conflict and len(options) == 2 and state.get('可選原值') == options:
            names = records.document_names(scope, (conflict,), history)
            if short['name'] in names:
                return options[names.index(short['name'])]
        return None
    return short['value']


def _known_pending_choice(short, scope, sources, history):
    if short.re is records._PICK_DOCUMENT:
        return short['name'] in records.document_names(scope, sources, history, pending=True)
    return records.documents_pending(scope, sources, history)


def _continue_literal(old, update, short, announcement, history, checked, legacy_pending_fill):
    before, shown = history[-2:]
    if shown['content'] != old['交件原文']:
        return None
    request = _previous_request(old)
    selection, _ = _selection(request['job'], history, checked, legacy_pending_fill)
    if not selection:
        return None
    item, events, job = selection
    if old['工作選擇訊息'] != job['工作選擇訊息']:
        return None
    scope = {'item': item, 'field': request['field']}
    approve = update.re is records._JOB_APPROVE_DOCUMENT
    if not short:
        same_field = update['field'] == scope['field']
        if update['item'] != item or approve != same_field:
            return None
    state = records.job_field(events, job, scope, approval=update if approve else None)
    if not state:
        return None
    sources = {**state, LITERAL_REQUEST: old[LITERAL_REQUEST], LITERAL_CONTINUATION: True, '選定品項': item,
               '採用來源': sorted({*old['採用來源'], *state['採用來源'], before['message_id'], shown['message_id']}),
               records.DOCUMENT_PAIR: sorted(set(old[records.DOCUMENT_PAIR]) | set(state.get(records.DOCUMENT_PAIR, ())))}
    _carry_delivery_context(sources, old)
    if approve:
        if '正式欄位' in sources:
            sources.pop('有效訊息', None)
            sources['本輪定案'] = update[0]
        return sources
    if state['交件原文'] != _pending_prompt(old):
        return None
    if not short:
        return sources
    options = state.get('可選原值', ())
    if not options and _known_pending_choice(short, scope, state.get(records.DOCUMENT_PAIR, ()), history):
        return records.pending_short_reply(sources, announcement, before, shown)
    if short.re is _FILL:
        return None
    value = _short_value(short, state, scope, history, options)
    if value is None or value not in options:
        return None
    return _carry_delivery_context({
        **{key: sources[key] for key in ('工作選擇訊息', '工作選擇原句', '採用來源', records.DOCUMENT_PAIR,
                                         LITERAL_REQUEST, LITERAL_CONTINUATION, '選定品項')},
        '正式欄位': state['待釐清欄位'], '本輪定案': announcement, '交件原文': value,
        '本輪確認簡答': {'欄名': scope['field'], '值': value},
    }, old)


def _approve_json(old, approval, history, checked, legacy_pending_fill):
    request = _request(old['具名工作JSON'])
    field = approval['field']
    if approval['item'] != old['選定品項'] or field not in (request['first'], request['second']):
        return None
    snapshot = _snapshot(request, history, checked, legacy_pending_fill, approval=approval)
    if not snapshot:
        return None
    name, job, fields = snapshot
    if name != old['選定品項'] or not fields[field]:
        return None
    confirmed = approval[0] if '正式欄位' in fields[field] else None
    result = _render(request, name, job, fields, confirmed=confirmed, previous_sources=[
        *old['採用來源'], history[-2]['message_id'], history[-1]['message_id']])
    return _carry_delivery_context(result, old)


def _approve_with_format(action, approval, history, remaining, checked, legacy_pending_fill):
    if action.re is _JSON_FORMAT:
        return _change_format(action, history, remaining, checked, legacy_pending_fill, approval=approval)
    old = _change_format(action, history, remaining, checked, legacy_pending_fill)
    if not old or approval['item'] != old['選定品項']:
        return None
    request = _previous_request(old)
    field = old['待補欄名'] if request.re is _REQUEST else request['field']
    if approval['field'] != field:
        return None
    if request.re is _REQUEST:
        result = _approve_json(old, approval, history, checked, legacy_pending_fill)
    else:
        # Changing the format already verified either the open question or its intervening lookup.
        displayed = {**old, '交件原文': history[-1]['content']}
        result = _continue_literal(displayed, approval, None, approval[0], history, checked, legacy_pending_fill)
    return result if result and result.get('本輪定案') == approval[0] else None


def _withdraw_completed(withdrawal, history, remaining, checked, legacy_pending_fill):
    if len(history) < 3:
        return None
    before, shown = history[-2:]
    if before.get('role') != 'user' or shown.get('role') != 'assistant' or not records._complete_tail(history, before):
        return None
    old = _for_request(before['content'], history[:-2], remaining, checked, legacy_pending_fill)
    if (not old or '具名工作JSON' not in old or '正式欄位' not in old
            or shown['content'] != old['交件原文'] or not accepts_local_reply(withdrawal[0], old)):
        return None
    request = _request(old['具名工作JSON'])
    snapshot = _snapshot(request, history, checked, legacy_pending_fill)
    if snapshot is None:
        return None
    name, job, fields = snapshot
    if name != old['選定品項'] or set(field for field, state in fields.items() if state and '正式欄位' in state) != set(withdrawal_fields(old)):
        return None
    field = withdrawal['field']
    previous = fields[field]
    state = {'交件原文': records._question({'item': name, 'field': field})}
    if '另述的提案訊息' in previous:
        state['另述的提案訊息'] = previous['另述的提案訊息']
    fields[field] = state
    result = _render(request, name, job, fields, previous_sources=[
        *old['採用來源'], before['message_id'], shown['message_id']])
    return {**_carry_delivery_context(result, old), WITHDRAWAL_DECISION: withdrawal[0]}


def _for_request(question, history, remaining, checked, legacy_pending_fill):
    if lookup := original_request(question):
        return _lookup_originals(lookup, history, checked, legacy_pending_fill)
    request = _request(question)
    if request:
        snapshot = _snapshot(request, history, checked, legacy_pending_fill)
        return _render(request, *snapshot) if snapshot else None
    text = question.strip()
    if resume := _RESUME.fullmatch(text):
        return (_resume_current_lookup(resume['job'], history, remaining, checked, legacy_pending_fill)
                or _resume_delivery(resume['job'], history, remaining, checked, legacy_pending_fill))
    if lookup_relist := _LOOKUP_RELIST.fullmatch(text):
        return _relist_lookup(lookup_relist, history, checked, legacy_pending_fill)
    if relist := _RELIST.fullmatch(text):
        return _relist(relist, history, remaining, checked, legacy_pending_fill)
    if action := _format_action(text):
        return _change_format(action, history, remaining, checked, legacy_pending_fill)
    if remaining and (compound := _compound_approval(text)):
        return _approve_with_format(*compound, history, remaining, checked, legacy_pending_fill)
    if remaining and (withdrawal := records._WITHDRAWAL.fullmatch(text)):
        return _withdraw_completed(withdrawal, history, remaining, checked, legacy_pending_fill)
    short = _short(text)
    update = short or _named_update(text)
    if not remaining or not update or len(history) < 3:
        return None
    approval = update if update.re is records._JOB_APPROVE_DOCUMENT else None
    before, shown = history[-2:]
    if before.get('role') != 'user' or shown.get('role') != 'assistant' or not records._complete_tail(history, before):
        return None
    if history[-3]['message_id'] >= before['message_id']:
        return None
    previous = history[-3]
    kept_open = (
        _RESUME.fullmatch(before['content'].strip())
        or _format_action(before['content'].strip())
        or _RELIST.fullmatch(before['content'].strip())
        or records._WITHDRAWAL.fullmatch(before['content'].strip())
        or shown['content'].startswith(records.PENDING_REPLY_PREFIX)
        or (previous['role'] == 'assistant' and previous['content'] == shown['content']
            and _named_update(before['content'].strip()))
    )
    old = _for_request(before['content'], history[:-2], remaining if kept_open else remaining - 1, checked, legacy_pending_fill)
    if short and old and '查閱欄位' in old and _LOOKUP_RELIST.fullmatch(before['content'].strip()):
        resumed = _resume_delivery(None, history, remaining, checked, legacy_pending_fill)
        if result := _relist_delivery(resumed, False, history):
            return {**result, '未採用簡答': text}
    if approval and old and '查閱欄位' in old:
        resumed = _resume_delivery(None, history, remaining, checked, legacy_pending_fill)
        if resumed and resumed['選定品項'] == approval['item']:
            pending = (resumed['待補欄名'] if '具名工作JSON' in resumed else _previous_request(resumed)['field'])
            if pending == approval['field']:
                # The verified lookup is the immediate display for this explicitly scoped approval.
                old = {**resumed, '交件原文': shown['content']}
    if not old and (update.re in (records._CONFIRMED_CHANGE, records._REGISTERED, records._PICK_DOCUMENT)
                    or (short and _ordinal_with_reason(text))):
        old = _literal_question(before['content'], history[:-2])
    if old and LITERAL_CONTINUATION in old and '待釐清欄位' in old:
        return _continue_literal(old, update, short, text, history, checked, legacy_pending_fill)
    if not old or '待補欄名' not in old:
        if approval:
            return records.approved_named_followup(approval, history, old)
        if update.re is records._PICK_DOCUMENT:
            return None
        if legacy_pending_fill and short and short.re is _FILL:
            return None
        if old and LITERAL_REQUEST in old and shown['content'] == old['交件原文'] and short:
            return records.pending_short_reply(old, text, before, shown)
        return records.pending_named_short(text, history) if short else None
    if shown['content'] != old['交件原文']:
        return None
    if approval:
        return _approve_json(old, approval, history, checked, legacy_pending_fill)
    pending = old['待補欄名']
    options = old['可選原值']
    scope = {'item': old['選定品項'], 'field': pending}
    if (short and not options and not (legacy_pending_fill and short.re is _FILL)
            and _known_pending_choice(short, scope, old['待補欄來源'], history[:-2])):
        return records.pending_short_reply(old, text, before, shown)
    if short and ((short.re is not _FILL) != bool(options)):
        return None
    request = _request(old['具名工作JSON'])
    field = pending if short else update['field']
    if not short and (update['item'] != scope['item'] or field not in (request['first'], request['second'])):
        return None
    snapshot = _snapshot(request, history, checked, legacy_pending_fill)
    if not snapshot:
        return None
    name, job, fields = snapshot
    if name != old['選定品項']:
        return None
    existing = fields[field]
    if field != pending:
        options = existing.get('可選原值', []) if existing else []
    value = _short_value(short, existing, scope, history, options) if short else update['value']
    if value is None or not value.strip() or (options and value not in options):
        return None
    confirmed = text if short else update[0]
    fields[field] = {'正式欄位': field, '有效原句': confirmed, '交件原文': value}
    linked = old if field == pending else existing or {}
    if records.DOCUMENT_PAIR in linked:
        fields[field][records.DOCUMENT_PAIR] = linked[records.DOCUMENT_PAIR]
    result = _render(request, name, job, fields, previous_sources=[
        *old['採用來源'], before['message_id'], shown['message_id']], confirmed=confirmed)
    _carry_delivery_context(result, old)
    if short:
        result['本輪確認簡答'] = {'欄名': field, '值': value}
    return result


def describe(sources, history):
    lines = [f"使用者的工作選擇 #{sources['工作選擇訊息']}\n{sources['工作選擇原句']}"]
    if FORMAT_DECISION in sources:
        lines.append('交件格式要求\n' + sources[FORMAT_DECISION])
    if RELIST_DECISION in sources:
        lines.append('重列選項\n' + sources[RELIST_DECISION])
    if '查閱欄位' in sources:
        documents = set(sources[records.DOCUMENT_PAIR])
        lines.extend(f"原件 #{row['message_id']}\n{row['content']}"
                     for row in history if row['message_id'] in documents)
        lookups = set(sources.get(RESUME_LOOKUPS, ()))
        lines.extend(f"查閱請求 #{row['message_id']}\n{row['content']}"
                     for row in history if row['message_id'] in lookups)
        lines.append(f"{sources['查閱方式']}\n{sources['交件原文']}")
        return '\n\n'.join(lines)
    if LITERAL_CONTINUATION in sources:
        lines.extend(f"核對訊息 #{row['message_id']}\n{row['content']}" for row in history
                     if row['message_id'] in sources['採用來源'] and row['message_id'] != sources['工作選擇訊息'])
        if '本輪定案' in sources:
            lines.append('本輪的使用者定案\n' + sources['本輪定案'])
        label = '本輪釐清' if '待釐清欄位' in sources else '交付的原值'
        lines.append(f"{label}\n{sources['交件原文']}")
        return '\n\n'.join(lines)
    for row in sources['交件欄位來源']:
        reference = f" #{row['訊息']}" if row['訊息'] is not None else '（本輪確認）'
        lines.append(f"{row['欄名']}{reference}\n{row['原句']}")
        if proposal := row.get('採用提案'):
            lines.append(f"獲核准的提案 #{proposal['訊息']}\n{proposal['原句']}")
    documents = set(sources.get(records.DOCUMENT_PAIR, ()))
    lines.extend(f"原件與效力聲明 #{row['message_id']}\n{row['content']}"
                 for row in history if row['message_id'] in documents)
    resumed = set(sources.get(RESUME_LOOKUPS, ()))
    lines.extend(f"續接前查閱 #{row['message_id']}\n{row['content']}"
                 for row in history if row['message_id'] in resumed)
    if RESUME_CURRENT_FIELDS in sources:
        labels = '、'.join(f'#{answer_id}' for _, answer_id in sources[RESUME_CURRENT_FIELDS])
        lines.append(f'已核對的欄位查閱答覆 {labels}')
    if '待補欄名' in sources:
        if WITHDRAWAL_DECISION in sources:
            lines.append('本輪撤回原句\n' + sources[WITHDRAWAL_DECISION])
        lines.extend(f"待核對的使用者訊息 #{row['message_id']}\n{row['content']}"
                     for row in history if row['message_id'] in sources['待補欄來源'] and row['message_id'] not in documents)
        if '未採用簡答' in sources:
            lines.append('本輪未採用的簡答\n' + sources['未採用簡答'])
        lines.append('本輪釐清\n' + sources['交件原文'])
    else:
        lines.append('交付 JSON\n' + sources['交件原文'])
    return '\n\n'.join(lines)
