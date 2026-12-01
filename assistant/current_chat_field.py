"""Read current fields from formal user statements in the same chat."""
import csv
import hashlib
import io
import json
import re

from . import chat_calculation, local_answer_receipts, previous_reply, schedule_confirmation, schedule_updates, withdrawn_choice as records


LEGACY_POLICY = 'current_chat_field_v1'
PREVIOUS_POLICY = 'current_chat_field_v2'
POLICY_WITH_BATCH_READ = 'current_chat_field_v3'
FIRST_BATCH_POLICY = 'current_chat_fields_v1'
DIRECT_SCHEDULE_POLICY = 'current_chat_field_v4'
DIRECT_SCHEDULE_BATCH_POLICY = 'current_chat_fields_v2'
CONFIRMED_SCHEDULE_POLICY = 'current_chat_field_v5'
CONFIRMED_SCHEDULE_BATCH_POLICY = 'current_chat_fields_v3'
POLICY = 'current_chat_field_v6'
BATCH_POLICY = 'current_chat_fields_v4'
FOLLOWUP_POLICY = 'current_chat_field_followup_v1'
JSON_POLICY = 'current_chat_fields_json_v1'
SUMMARY_POLICY = 'current_chat_fields_summary_v1'
JSON_REPLY_POLICY = 'current_chat_fields_json_reply_v1'
JSON_REVISION_POLICY = 'current_chat_fields_json_revision_v1'
JSON_WITHDRAWAL_POLICY = 'current_chat_fields_json_withdrawal_v1'
SUMMARY_CHANGE_POLICY = 'current_chat_fields_summary_change_v1'
SUMMARY_CSV_POLICY = 'current_chat_fields_summary_csv_v1'
SUMMARY_RESUME_POLICY = 'current_chat_fields_summary_resume_csv_v1'
SUMMARY_RESUME_CHANGE_POLICY = 'current_chat_fields_summary_resume_change_csv_v1'
SUMMARY_RESUME_WITHDRAWAL_POLICY = 'current_chat_fields_summary_resume_withdrawal_csv_v1'
JSON_UPDATE_POLICIES = (JSON_REPLY_POLICY, JSON_REVISION_POLICY, JSON_WITHDRAWAL_POLICY)
SUMMARY_UPDATE_POLICIES = (SUMMARY_CHANGE_POLICY, SUMMARY_CSV_POLICY)
UPDATE_POLICIES = (*JSON_UPDATE_POLICIES, *SUMMARY_UPDATE_POLICIES)
_FIELD_READ_POLICIES = (JSON_POLICY, SUMMARY_POLICY)
_RESUME_EDITS = (SUMMARY_RESUME_CHANGE_POLICY, SUMMARY_RESUME_WITHDRAWAL_POLICY)
_RESUME_POLICIES = (SUMMARY_RESUME_POLICY, *_RESUME_EDITS)
_WITHDRAWAL_POLICIES = (JSON_WITHDRAWAL_POLICY, SUMMARY_RESUME_WITHDRAWAL_POLICY)
_STRUCTURED_CONTINUATIONS = (*UPDATE_POLICIES, *_RESUME_POLICIES)
_STRUCTURED_POLICIES = (*_FIELD_READ_POLICIES, *_STRUCTURED_CONTINUATIONS)
_BINDING_POLICIES = (FOLLOWUP_POLICY, *_STRUCTURED_CONTINUATIONS)
_SHORT_POLICIES = (POLICY, BATCH_POLICY, FOLLOWUP_POLICY)
_CONFIRMATION_POLICIES = (CONFIRMED_SCHEDULE_POLICY, CONFIRMED_SCHEDULE_BATCH_POLICY, *_SHORT_POLICIES)
_BATCH_POLICIES = (FIRST_BATCH_POLICY, DIRECT_SCHEDULE_BATCH_POLICY, CONFIRMED_SCHEDULE_BATCH_POLICY, BATCH_POLICY)
_SCHEDULE_POLICIES = (DIRECT_SCHEDULE_POLICY, DIRECT_SCHEDULE_BATCH_POLICY, *_CONFIRMATION_POLICIES)
POLICIES = (LEGACY_POLICY, PREVIOUS_POLICY, POLICY_WITH_BATCH_READ, FIRST_BATCH_POLICY, *_STRUCTURED_POLICIES, *_SCHEDULE_POLICIES)
_ITEM = r'[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48}'
_PREFIX = (
    rf'(?:請問[，,]?)?依我在這段對話的原話[，,][ \t]*「(?P<item>{_ITEM})」'
    r'(?:目前生效的|現在有效的)'
)
_FIELD = r'[\u3400-\u9fff]{2,20}'
_SUFFIX = r'(?:是什麼|為何)[？?]'
REQUEST = re.compile(rf'{_PREFIX}「(?P<field>{_FIELD})」{_SUFFIX}')
_LABELS = rf'「{_FIELD}」(?:[、，,與和及][ \t]*「{_FIELD}」){{1,5}}'
_BATCH_REQUEST = re.compile(rf'{_PREFIX}(?P<fields>{_LABELS}){_SUFFIX}')
_JSON_REQUEST = re.compile(
    rf'(?:{_PREFIX}(?P<fields>{_LABELS}){_SUFFIX}|'
    rf'(?:要交班了[，,])?(?:請)?幫我填「(?P<subject>{_ITEM})」的(?P<labels>{_LABELS})現在各是什麼[。？?])'
    r'[ \t\r\n]*(?:請以單行 JSON 回覆|(?:請)?只(?:交|回)一行 JSON)[，,][ \t]*(?:包含|鍵為|欄位為)'
    r'「值」[、，,與和及]?[ \t]*「原話」[、，,與和及]?[ \t]*「追問」。'
    r'(?P<detailed>前兩個鍵各是一個以這兩個欄名為鍵的物件。'
    r'有生效定案就填值；沒定案、撤回或資料衝突就填「待確認」。'
    r'原話逐字貼足以證明現況的整句（含標點），找不到原話填空字串。'
    r'「追問」是尚需請我確認的欄名陣列，沒有則空陣列。)?'
    r'(?P<choices>若有兩個仍有效的選項，另加「候選」鍵，值為按原話依序列出的選項陣列。)?'
)
_SUMMARY_REQUEST = re.compile(
    rf'(?:要交班了[，,][ \t]*)?(?:請)?(?:幫我)?(?:把|將)「(?P<item>{_ITEM})」的(?P<fields>{_LABELS})'
    r'(?:整理成|列成)(?:目前的|現行的)?(?:一份)?交接摘要[。.]?'
)
_QUOTED_FIELD_RECORD = re.compile(rf'^(?P<lead>[^「」\r\n]{{0,16}}「{_ITEM}」的)「(?P<field>{_FIELD})」')
_JSON_REPLY = re.compile(
    rf'(?:「(?P<field>{_FIELD})」[ \t]*(?:[，,][ \t]*)?)?'
    r'(?:我)?(?:就用|確認用|用|就選|選用|選(?:擇)?)'
    r'(?:「(?P<value>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,100})」|'
    r'第[ \t]*(?P<position>[一二12])[ \t]*(?:個|筆|項))[。.]?'
)
_SUMMARY_CHANGE = re.compile(
    rf'(?:我確認[ \t]*)?(?P<field>「{_FIELD}」|{_FIELD}?)[ \t]*(?:改到|改成|改為|就定在)[ \t]*'
    r'(?:「(?P<quoted>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,100})」|'
    r'(?P<plain>[A-Za-z0-9\u3400-\u9fff][A-Za-z0-9\u3400-\u9fff \t:：-]{0,99}))'
    r'(?:[，,][ \t]*(?:就照這個|就照這樣|照此)交班)?[。.！!]?'
)
_SUMMARY_CSV = re.compile(
    r'(?P<change>[^\r\n]{1,180}?)[。.；;，,][ \t\r\n]*(?:請)?(?:並|再)?'
    r'(?:把|將)(?:整份|這份|這次)交接(?:摘要)?(?:做成|匯出成|匯出)(?:可下載的)?[ \t]*(?i:csv)[。.！!]?'
)
_RESUME_HEADER = (
    rf'(?:請)?(?:接回|接續|找回)「(?P<item>{_ITEM})」(?:上一次|上次|之前|先前)的交接摘要'
)
_RESUME_EXPORT = r'(?:請)?(?:並|再)?(?:匯出|下載)(?:成|為)?(?:最新版|最新的|新版)?[ \t]*(?i:csv)[。.！!]?'
_SUMMARY_RESUME = re.compile(_RESUME_HEADER + r'[，,。][ \t]*' + _RESUME_EXPORT)
_SUMMARY_RESUME_CHANGE = re.compile(
    _RESUME_HEADER + r'[，,。][ \t]*(?:先)?(?:把|將)?(?P<change>[^\r\n]{1,180}?)[，,。；;][ \t]*' + _RESUME_EXPORT
)
_RESUME_WITHDRAWAL_FIELD = re.compile(rf'(?:撤回|撤銷)「(?P<field>{_FIELD})」')
_AMBIGUOUS_CHANGE = re.compile(
    r'或|還是|可能|也許|尚未|還沒|(?:待|未)(?:確認|核准|定案)|如果|除非|暫時|暫定|再說|比較好|建議|提議|'
    r'順便|還要|另外|同時|並(?:且|把|更新|通知)|以及|(?:待|等)通知|再決定|行不行|好嗎|可以嗎|'
    r'改到|改成|改為|就定在|請確認|^(?:先|再|不要)|[嗎吧]$'
)
_SUMMARY_REFERENCE_VALUE = re.compile(
    r'[這那](?:裡|裏|邊|兒|一?個(?:地方|位置|位子|值)?|項|筆|份|種)'
    r'|(?:剛才|之前|原本)(?:的|那個|那裡|那邊)|原位|原處'
)
_FOLLOWUP = re.compile(rf'(?:那|那麼)[ \t]*「(?P<field>{_FIELD})」(?:呢|目前生效的是什麼)[？?]')
MAX_ROWS = 48
MAX_ROW_BYTES = 16_384
MAX_FOLLOWUPS = 12
PARENT_CHANGED = '要接續的欄位查閱已變更，請重新核對對象。'
_STATEMENTS = (records._REGISTERED, records._CONFIRMED_CHANGE, records._PROPOSAL,
               records._WITHDRAWAL, records._UNDECIDED, records._CONFLICT)
# A read that quotes the record needs the entire optional-punctuation clause.
_JSON_UNDECIDED = re.compile(records._UNDECIDED.pattern + r'(?:(?<=[。.])|\Z)')
_JSON_STATEMENTS = tuple(_JSON_UNDECIDED if rule is records._UNDECIDED else rule for rule in _STATEMENTS)
_STATES = ('found', 'withdrawn', 'conflict', 'undecided', 'missing', 'blocked')
_ERROR = '現行欄位的內容或對話來源不符。'
_JSON_LINE_BREAKS = str.maketrans({char: rf'\u{ord(char):04x}' for char in '\x85\u2028\u2029'})
_STATE_LABELS = {'found': '生效原話', 'withdrawn': '撤回原話', 'conflict': '衝突紀錄',
                 'undecided': '尚未定案的原話'}


def parse(question):
    match = REQUEST.fullmatch(question) if isinstance(question, str) else None
    return match if match and match['item'].strip() else None


def parse_batch(question):
    match = _BATCH_REQUEST.fullmatch(question) if isinstance(question, str) else None
    if match and match['item'].strip():
        fields = re.findall(rf'「({_FIELD})」', match['fields'])
        if len(set(fields)) == len(fields):
            return match['item'], fields
    return None


def parse_json(question):
    match = _JSON_REQUEST.fullmatch(question) if isinstance(question, str) else None
    if match:
        item = match['item'] or match['subject']
        names = re.findall(rf'「({_FIELD})」', match['fields'] or match['labels'])
        if (item.strip() and len(names) == len(set(names))
                and (not match['detailed'] or len(names) == 2)):
            return item, names, bool(match['choices'])
    return None


def parse_summary(question):
    match = _SUMMARY_REQUEST.fullmatch(question) if isinstance(question, str) else None
    if match and match['item'].strip():
        fields = re.findall(rf'「({_FIELD})」', match['fields'])
        if len(set(fields)) == len(fields):
            return match['item'], fields, True
    return None


def resume_subject(question):
    match = _SUMMARY_RESUME.fullmatch(question) if isinstance(question, str) else None
    return match['item'] if match and match['item'].strip() else None


def structured_read_policy(question):
    if parse_json(question):
        return JSON_POLICY
    if parse_summary(question):
        return SUMMARY_POLICY
    if resume_subject(question):
        return SUMMARY_RESUME_POLICY
    if resume_withdrawal(question):
        return SUMMARY_RESUME_WITHDRAWAL_POLICY
    if isinstance(question, str) and _SUMMARY_RESUME_CHANGE.fullmatch(question):
        return SUMMARY_RESUME_CHANGE_POLICY
    return None


def accepts_structured(store, sid, question, before):
    if store is None or sid is None or (policy := structured_read_policy(question)) is None:
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        return capture(db, sid, question, before, policy=policy) is not None


def matches(question):
    return parse(question) is not None or parse_batch(question) is not None


def followup_field(question):
    match = _FOLLOWUP.fullmatch(question) if isinstance(question, str) else None
    return match['field'] if match else None


def json_reply(question):
    return _JSON_REPLY.fullmatch(question) if isinstance(question, str) else None


def json_revision(question):
    match = records._CONFIRMED_CHANGE.fullmatch(question) if isinstance(question, str) else None
    if match is None and isinstance(question, str) and (plain := _unquote_record_field(question)):
        match = records._CONFIRMED_CHANGE.fullmatch(plain)
    return match if match and match['item'].strip() and match['value'].strip() else None


def json_withdrawal(question):
    if not isinstance(question, str):
        return None
    match = records._WITHDRAWAL.fullmatch(question)
    if match is None and (plain := _unquote_record_field(question)):
        match = records._WITHDRAWAL.fullmatch(plain)
    return {**match.groupdict(), 'value': None} if match and match['item'].strip() else None


def summary_change(question, *, require_explicit_value=False):
    match = _SUMMARY_CHANGE.fullmatch(question) if isinstance(question, str) else None
    if match is None:
        return None
    value = (match['quoted'] or match['plain']).strip()
    if not value or (match['plain'] and (_AMBIGUOUS_CHANGE.search(value)
                                         or (require_explicit_value and _SUMMARY_REFERENCE_VALUE.fullmatch(value)))):
        return None
    return {'field': match['field'].strip('「」'), 'value': value}


def summary_csv_change(question):
    match = _SUMMARY_CSV.fullmatch(question) if isinstance(question, str) else None
    return summary_change(match['change']) if match else None


def resume_change(question):
    match = _SUMMARY_RESUME_CHANGE.fullmatch(question) if isinstance(question, str) else None
    if match and match['item'].strip() and (change := summary_change(match['change'], require_explicit_value=True)):
        return {'item': match['item'], **change}
    return None


def resume_withdrawal(question):
    match = _SUMMARY_RESUME_CHANGE.fullmatch(question) if isinstance(question, str) else None
    if match and match['item'].strip() and (field := _RESUME_WITHDRAWAL_FIELD.fullmatch(match['change'])):
        return {'item': match['item'], 'field': field['field'], 'value': None}
    return None


_RESUME_UPDATE = {SUMMARY_RESUME_CHANGE_POLICY: resume_change, SUMMARY_RESUME_WITHDRAWAL_POLICY: resume_withdrawal}
_UPDATES = {JSON_REPLY_POLICY: json_reply, JSON_REVISION_POLICY: json_revision,
            JSON_WITHDRAWAL_POLICY: json_withdrawal,
            SUMMARY_CHANGE_POLICY: summary_change, SUMMARY_CSV_POLICY: summary_csv_change}


def update_policy(question):
    return next((policy for policy, parse_update in _UPDATES.items() if parse_update(question)), None)


def is_summary(plan):
    return parse_summary(plan.get('opening', plan.get('request'))) is not None


def _structured_layout(plan):
    if plan['policy'] in _STRUCTURED_CONTINUATIONS:
        return parse_json(plan.get('opening')) or parse_summary(plan.get('opening'))
    reader = parse_summary if plan['policy'] == SUMMARY_POLICY else parse_json
    return reader(plan['request'])


def _scope(plan):
    if plan['policy'] in _STRUCTURED_POLICIES:
        return {'item': _structured_layout(plan)[0]}
    if plan['policy'] in _BATCH_POLICIES:
        return {'item': parse_batch(plan['request'])[0]}
    if plan['policy'] == FOLLOWUP_POLICY:
        return {'item': plan['anchor']['item'], 'field': followup_field(plan['request'])}
    return parse(plan['request'])


def _previous(db, sid, before, policies, remaining):
    from . import confirmed_answer_read as lookup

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
    if not isinstance(plan, dict) or plan.get('policy') not in policies:
        return None
    if plan['policy'] in _BINDING_POLICIES and remaining <= 0:
        return None

    def check_source(db, sid, uid, previous):
        validate_origin(db, sid, uid, previous, remaining=remaining - 1)

    checked = local_answer_receipts.checked_row(
        db, row[0], context, lookup.MODE, lookup.FIELD, lookup.validate, validate_origin=check_source)['plan']
    return row[0], checked


def _binding(mid, plan):
    depth = plan['anchor']['depth'] + 1 if plan['policy'] in _BINDING_POLICIES else 0
    if depth >= MAX_FOLLOWUPS:
        return None
    return {'answer': mid, 'item': _scope(plan)['item'], 'depth': depth}


def anchor(db, sid, before=2**63 - 1, *, remaining=MAX_FOLLOWUPS):
    previous = _previous(db, sid, before, POLICIES, remaining)
    return _binding(*previous) if previous else None


def active_structured(db, sid, before=2**63 - 1, *, remaining=MAX_FOLLOWUPS):
    previous = _previous(db, sid, before, _STRUCTURED_POLICIES, remaining)
    return previous if previous and _binding(*previous) else None


def pending_json(db, sid, before=2**63 - 1, *, remaining=MAX_FOLLOWUPS):
    previous = active_structured(db, sid, before, remaining=remaining)
    if previous:
        mid, plan = previous
        fields = [row for row in plan['fields'] if row['state'] != 'found']
        if fields:
            return mid, plan, fields
    return None


def prepare_json_reply(db, sid, request, before, *, remaining=MAX_FOLLOWUPS):
    reply = json_reply(request)
    if reply is None or (pending := pending_json(db, sid, before, remaining=remaining)) is None:
        return None
    mid, plan, fields = pending
    if reply['field']:
        field = next((row for row in fields if row['field'] == reply['field']), None)
        if field is None:
            raise ValueError('這個欄位目前不用補答。請回覆 JSON 中列在「追問」的欄位。')
    else:
        targets = fields
        if reply['position'] and _structured_layout(plan)[2]:
            targets = [row for row in fields if row['choices']]
        if len(targets) != 1:
            labels = '、'.join(f'「{row["field"]}」' for row in fields)
            raise ValueError(f'仍待確認 {labels}。請在補答中加上要填的欄名。')
        field = targets[0]
    choices = field['choices']
    value = reply['value']
    if reply['position']:
        if not choices or not _structured_layout(plan)[2]:
            raise ValueError('上一則沒有列出候選陣列。請直接提供要使用的值。')
        value = choices[0 if reply['position'] in ('一', '1') else 1]
    if not value.strip() or (choices and value not in choices):
        raise ValueError('這個值無法作為補答。若有候選，請選用原話中的其中一筆。')
    return mid, plan, field, value


def prepare_update(db, sid, request, before, policy, *, remaining=MAX_FOLLOWUPS):
    if policy == JSON_REPLY_POLICY:
        return prepare_json_reply(db, sid, request, before, remaining=remaining)
    change = _UPDATES[policy](request)
    if change is None or (previous := active_structured(db, sid, before, remaining=remaining)) is None:
        return None
    mid, plan = previous
    if policy in SUMMARY_UPDATE_POLICIES and not is_summary(plan):
        return None
    if policy == JSON_WITHDRAWAL_POLICY and is_summary(plan):
        return None
    if policy in (JSON_REVISION_POLICY, JSON_WITHDRAWAL_POLICY) and change['item'] != _scope(plan)['item']:
        return None
    field = next((row for row in plan['fields'] if row['field'] == change['field']), None)
    return (mid, plan, field, change['value']) if field is not None else None


def _capture_update(db, sid, request, before, policy, remaining):
    prepared = prepare_update(db, sid, request, before, policy, remaining=remaining)
    if prepared is None:
        return None
    mid, plan, field, value = prepared
    updated = _updated_field(field, before, request, value)
    result = {'policy': policy, 'request': request, 'anchor': _binding(mid, plan),
              'opening': plan.get('opening', plan['request']), 'selected': field['field'],
              'fields': [updated if row is field else row for row in plan['fields']]}
    if policy == SUMMARY_CSV_POLICY or plan.get('export') == 'csv':
        result['export'] = 'csv'
    return result


def _updated_field(field, before, request, value):
    state = 'withdrawn' if value is None else 'found'
    return {**field, 'state': state, 'source': before, 'basis': [before],
            'examined': [[before, hashlib.sha256(request.encode('utf-8')).hexdigest()]],
            'answer': value, 'quote': request, 'choices': []}


def accepts_followup(store, sid, question, before):
    if store is None or sid is None or followup_field(question) is None:
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        return anchor(db, sid, before) is not None


def _row_limit(policy):
    return MAX_ROWS + MAX_FOLLOWUPS if policy in (*_SHORT_POLICIES, *_STRUCTURED_POLICIES) else MAX_ROWS


def _resume_summary(db, sid, request, before, policy, verified_selections):
    from . import confirmed_answer_read as lookup

    if policy in _RESUME_EDITS:
        change = _RESUME_UPDATE[policy](request)
        item = change['item'] if change else None
    else:
        change = None
        item = resume_subject(request)
    if item is None:
        return None
    rows = db.execute("""SELECT r.answer_message_id, c.payload, json_extract(r.context_json, '$.current_request')
                         FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
                         WHERE r.session_id=? AND r.status='succeeded' AND r.answer_message_id<?
                           AND json_extract(r.context_json, ?)=?
                           AND instr(json_extract(r.context_json, '$.current_request'), ?) > 0
                         ORDER BY r.answer_message_id DESC""",
                      (sid, before, f'$.{lookup.FIELD}.policy', SUMMARY_POLICY, f'「{item}」的「'))
    for mid, payload, opening in rows:
        scope = parse_summary(opening)
        if scope is None or scope[0] != item:
            continue
        original = local_answer_receipts.checked_row(
            db, mid, local_answer_receipts.load_context(payload), lookup.MODE, lookup.FIELD, lookup.validate,
            validate_origin=lookup.validate_origin)['plan']
        if original['request'] != opening:
            raise ValueError(_ERROR)
        current = capture(db, sid, opening, before, policy=SUMMARY_POLICY, verified_selections=verified_selections)
        if current is None:
            return None
        result = {'policy': policy, 'request': request, 'opening': opening,
                  'anchor': _binding(mid, original), 'fields': current['fields'], 'export': 'csv'}
        if change:
            for index, field in enumerate(result['fields']):
                if field['field'] == change['field']:
                    result['fields'][index] = _updated_field(field, before, request, change['value'])
                    result['selected'] = field['field']
                    break
            else:
                return None
        return result
    return None


def capture(db, sid, request, before, *, policy=None, remaining=MAX_FOLLOWUPS, verified_selections=None):
    # Reuse verified historical selections only while rebuilding this snapshot.
    if verified_selections is None:
        verified_selections = {}
    if policy is None:
        policy = FOLLOWUP_POLICY if followup_field(request) else (BATCH_POLICY if parse_batch(request) else POLICY)
    if policy in UPDATE_POLICIES:
        return _capture_update(db, sid, request, before, policy, remaining)
    if policy in _RESUME_POLICIES:
        return _resume_summary(db, sid, request, before, policy, verified_selections)
    binding = None
    structured_scope = None
    if policy in _FIELD_READ_POLICIES:
        structured_scope = (parse_json if policy == JSON_POLICY else parse_summary)(request)
        if structured_scope is None:
            return None
    if policy == FOLLOWUP_POLICY:
        if followup_field(request) is None or (binding := anchor(db, sid, before, remaining=remaining)) is None:
            return None
    rows = db.execute('''SELECT id, CASE WHEN length(CAST(content AS BLOB))<=? THEN content END, created_at
                         FROM messages WHERE session_id=? AND role='user' AND id<?
                         AND id NOT IN (SELECT message_id FROM local_memory_messages)
                         ORDER BY id DESC LIMIT ?''', (MAX_ROW_BYTES, sid, before, _row_limit(policy) + (structured_scope is not None)))
    plan = {'policy': policy, 'request': request}
    if binding is not None:
        plan['anchor'] = binding
    approvals = {}
    if structured_scope is not None:
        item, labels, requested_choices = structured_scope
        history = list(rows)
        limit = _row_limit(policy)
        scoped = [{'field': label, **_capture_field(db, sid, history[:limit], {'item': item, 'field': label},
                                                    policy, approvals, before, verified_selections)} for label in labels]
        if any(field['state'] == 'blocked' or (field['state'] == 'missing' and len(history) > limit)
               for field in scoped):
            return None
        if requested_choices and sum(field['state'] == 'conflict' for field in scoped) > 1:
            return None
        return {**plan, 'fields': scoped}
    if policy in _BATCH_POLICIES:
        item, fields = parse_batch(request)
        history = list(rows)
        return {**plan, 'fields': [{'field': field, **_capture_field(db, sid, history, {'item': item, 'field': field},
                                                                    policy, approvals, before, verified_selections)}
                                  for field in fields]}
    return {**plan, **_capture_field(db, sid, rows, _scope(plan), policy, approvals, before, verified_selections)}


def _schedule_clauses(change):
    clauses = []
    for field, value in change['fields'].items():
        target = f'「{change["item"]}」的{field}'
        if value is None:
            clauses.append(records._UNDECIDED.fullmatch(f'我本次尚未確認{target}。'))
        elif change['status'] == 'proposed':
            clauses.append(records._PROPOSAL.fullmatch(f'有人提議{target}改為「{value}」，尚未核准。'))
        else:
            clauses.append(records._CONFIRMED_CHANGE.fullmatch(f'我確認{target}改為「{value}」。'))
    return clauses


def _saved_read(db, sid, mid, before, policy):
    from . import confirmed_answer_read as lookup

    return db.execute("""SELECT 1 FROM answer_runs WHERE session_id=? AND user_message_id=?
                         AND status='succeeded' AND answer_message_id<?
                         AND json_extract(context_json, ?)=? LIMIT 1""",
                      (sid, mid, before, f'$.{lookup.FIELD}.policy', policy)).fetchone() is not None


def _saved_independent_read(db, sid, mid, text, before):
    from . import document_line_copy, profile_tone_read, web_answer_read

    if profile_tone_read.matches(text):
        tool, documents, source_check = profile_tone_read, False, None
    elif web_answer_read.matches(text):
        tool, documents, source_check = web_answer_read, False, web_answer_read.validate_origin
    elif document_line_copy.parse(text):
        tool, documents, source_check = document_line_copy, 'literal', document_line_copy.validate_origin
    else:
        return False
    row = db.execute("""SELECT r.answer_message_id,
                                CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                         FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
                         WHERE r.session_id=? AND r.user_message_id=? AND r.status='succeeded'
                           AND r.answer_message_id>? AND r.answer_message_id<?
                           AND json_extract(r.context_json, '$.response_mode')=?
                         ORDER BY r.answer_message_id DESC LIMIT 1""",
                     (local_answer_receipts.MAX_JSON_BYTES, sid, mid, mid, before, tool.MODE)).fetchone()
    if row is None:
        return False
    context = local_answer_receipts.load_context(row[1])
    if not isinstance(context, dict) or context.get('response_mode') != tool.MODE:
        raise ValueError(_ERROR)
    local_answer_receipts.checked_row(db, row[0], context, tool.MODE, tool.FIELD, tool.validate,
                                     document_based=documents, validate_origin=source_check)
    return True


def _saved_selection(db, sid, mid, before, policy, verified_selections):
    from . import confirmed_answer_read as lookup

    row = db.execute("""SELECT r.answer_message_id, c.payload FROM answer_runs r
                         JOIN answer_contexts c ON c.message_id=r.answer_message_id
                         WHERE r.session_id=? AND r.user_message_id=? AND r.status='succeeded'
                         AND r.answer_message_id<? AND json_extract(r.context_json, ?)=?
                         ORDER BY r.answer_message_id DESC LIMIT 1""",
                     (sid, mid, before, f'$.{lookup.FIELD}.policy', policy)).fetchone()
    if row is None:
        return None
    key = (mid, row[0], policy)
    if key in verified_selections:
        return verified_selections[key]

    def check_source(db, sid, user_message_id, plan):
        validate_origin(db, sid, user_message_id, plan, verified_selections=verified_selections)

    context = local_answer_receipts.load_context(row[1])
    source_check = check_source if policy in (*SUMMARY_UPDATE_POLICIES, *_RESUME_EDITS) else None
    plan = local_answer_receipts.checked_row(db, row[0], context, lookup.MODE, lookup.FIELD, lookup.validate,
                                             validate_origin=source_check)['plan']
    field = next(field for field in plan['fields'] if field['field'] == plan['selected'])
    if field['source'] != mid:
        raise ValueError(_ERROR)
    selected = (_scope(plan)['item'], field['field'], field['answer'])
    verified_selections[key] = selected
    return selected


def _unquote_record_field(text):
    match = _QUOTED_FIELD_RECORD.match(text)
    return match['lead'] + match['field'] + text[match.end():] if match else None


def _capture_field(db, sid, rows, scope, policy, approvals, before, verified_selections):
    from . import work_delivery

    examined, events = [], []
    decision = None
    calendar_basis = None
    proposal_origin = None
    exact_quote = None
    state = 'missing'
    patterns = _JSON_STATEMENTS if policy in _FIELD_READ_POLICIES else _STATEMENTS
    for mid, text, created_at in rows:
        if text is None:
            examined.append([mid, None])
            state = 'blocked'
            break
        examined.append([mid, hashlib.sha256(text.encode('utf-8')).hexdigest()])
        stripped = text.strip()
        read_policy = structured_read_policy(stripped)
        if (parse(stripped) or previous_reply.numbered_copy_target(stripped) is not None
                or (policy in (*_SHORT_POLICIES, *_FIELD_READ_POLICIES) and followup_field(stripped) is not None)
                or (policy == SUMMARY_POLICY and chat_calculation.parse_request(stripped))
                or (policy != LEGACY_POLICY and work_delivery.matches_json_request(stripped))
                or (policy not in (LEGACY_POLICY, PREVIOUS_POLICY) and parse_batch(stripped))
                or (read_policy and read_policy not in _RESUME_EDITS
                    and _saved_read(db, sid, mid, before, read_policy))):
            continue
        selection = None
        if json_reply(stripped):
            selection = _saved_selection(db, sid, mid, before, JSON_REPLY_POLICY, verified_selections)
        elif summary_change(stripped):
            selection = _saved_selection(db, sid, mid, before, SUMMARY_CHANGE_POLICY, verified_selections)
        elif summary_csv_change(stripped):
            selection = _saved_selection(db, sid, mid, before, SUMMARY_CSV_POLICY, verified_selections)
        elif read_policy in _RESUME_EDITS:
            selection = _saved_selection(db, sid, mid, before, read_policy, verified_selections)
        quoted_source = None
        if selection:
            item, field, value = selection
            if value is None:
                clauses = [records._WITHDRAWAL.fullmatch(f'我撤回「{item}」的{field}。')]
            else:
                clauses = [records._CONFIRMED_CHANGE.fullmatch(f'我確認「{item}」的{field}改為「{value}」。')]
        else:
            clauses = records._job_clauses(stripped, patterns)
            if not clauses and policy in _FIELD_READ_POLICIES and (plain := _unquote_record_field(stripped)):
                single = records._job_clauses(plain, patterns)
                if single and len(single) == 1:
                    clauses, quoted_source = single, stripped
        schedule = None
        approval = None
        if not clauses and policy in _SCHEDULE_POLICIES:
            schedule = schedule_updates.parse(stripped, created_at)
            if schedule is None and policy in _CONFIRMATION_POLICIES and schedule_confirmation.parse(stripped):
                if mid not in approvals:
                    approvals[mid] = schedule_confirmation.saved_projection(db, sid, mid, stripped)
                approval = approvals[mid]
                if approval is not None:
                    schedule = approval['change']
                    if schedule is None:
                        continue
                elif scope['field'] not in ('日期', '時間'):
                    continue
            if schedule is not None:
                clauses = _schedule_clauses(schedule)
        if not clauses:
            if policy == SUMMARY_POLICY and _saved_independent_read(db, sid, mid, stripped, before):
                continue
            state = 'blocked'
            break
        events.append(({'message_id': mid}, clauses))
        authority = [clause for clause in clauses if records._same_field(clause, scope)
                     and clause.re is not records._PROPOSAL]
        if authority:
            if len(authority) > 1 and authority[-1].re is records._REGISTERED:
                # Multiple plain registrations in one message have no clear supersession.
                state = 'blocked'
            else:
                decision = records.job_field(events[::-1], {'採用來源': []}, scope)
                exact_quote = text if selection else (quoted_source or authority[-1][0])
                if policy in _FIELD_READ_POLICIES and decision is None:
                    state = 'blocked'
                if schedule is not None and scope['field'] == '日期':
                    calendar_basis = schedule['calendar_basis']
                if approval is not None:
                    proposal_origin = next(offer for offer in approval['offers'] if offer['id'] == approval['selected'])
            break

    source, basis, answer = None, [], None
    if decision is not None:
        basis = decision['採用來源']
        for key, status in (('有效訊息', 'found'), ('根據撤回訊息', 'withdrawn'),
                            ('根據衝突紀錄', 'conflict'), ('根據未定案訊息', 'undecided')):
            if key in decision:
                source, state = decision[key], status
                break
        if state in ('found', 'conflict'):
            answer = decision['交件原文']
    result = {'state': state, 'source': source, 'basis': basis, 'examined': examined, 'answer': answer}
    if state == 'found' and calendar_basis is not None:
        result['calendar_basis'] = calendar_basis
    if state == 'found' and proposal_origin is not None:
        proposal_id = proposal_origin['id']
        result['basis'] = sorted({*basis, proposal_id})
        examined.append([proposal_id, hashlib.sha256(proposal_origin['request'].encode('utf-8')).hexdigest()])
    if policy in _FIELD_READ_POLICIES:
        result.update(quote=exact_quote if source is not None else '',
                      choices=decision['可選原值'] if state == 'conflict' else [])
    return result


def output(plan):
    if plan['policy'] in _STRUCTURED_POLICIES:
        if is_summary(plan):
            return summary_output(plan)
        values, quotes, pending = {}, {}, []
        result = {'值': values, '原話': quotes, '追問': pending}
        _, _, requested_choices = _structured_layout(plan)
        for row in plan['fields']:
            field = row['field']
            values[field] = row['answer'] if row['state'] == 'found' else '待確認'
            quotes[field] = row['quote']
            if row['state'] != 'found':
                pending.append(field)
            if requested_choices and row['state'] == 'conflict':
                result['候選'] = row['choices']
        return json.dumps(result, ensure_ascii=False, separators=(',', ':')).translate(_JSON_LINE_BREAKS)
    if plan['policy'] in _BATCH_POLICIES:
        item, _ = parse_batch(plan['request'])
        lines = [f'「{item}」目前生效的欄位']
        missing = []
        for field in plan['fields']:
            if field['state'] == 'found':
                lines.append(f'{field["field"]}：{field["answer"]}')
            elif field['state'] == 'conflict':
                lines.append(field['answer'])
            else:
                missing.append(f'「{field["field"]}」')
        if missing:
            names = '、'.join(missing[:-1]) + '與' + missing[-1] if len(missing) > 1 else missing[0]
            lines.append(f'請確認「{item}」目前生效的{names}。')
        return '\n'.join(lines)
    if plan['state'] in ('found', 'conflict'):
        return plan['answer']
    scope = _scope(plan)
    return f'請確認「{scope["item"]}」目前生效的「{scope["field"]}」。'


def summary_output(plan):
    item, _, _ = _structured_layout(plan)
    lines = [f'「{item}」交接摘要']
    missing = []
    for row in plan['fields']:
        field = row['field']
        if row['state'] == 'found':
            lines.append(f'{field} · {row["answer"]}')
        elif row['choices']:
            first, second = row['choices']
            lines.append(f'請確認「{field}」採用「{first}」還是「{second}」？')
        else:
            missing.append(f'「{field}」')
    if missing:
        lines.append(f'請提供仍待確認的{"、".join(missing)}。')
    return '\n'.join(lines)


def validate(plan, delivered, question):
    if not isinstance(plan, dict) or plan.get('policy') not in POLICIES or plan.get('request') != question:
        raise ValueError(_ERROR)
    policy = plan['policy']
    if policy in (*_BATCH_POLICIES, *_STRUCTURED_POLICIES):
        scope = _structured_layout(plan) if policy in _STRUCTURED_POLICIES else parse_batch(question)
        fields = plan.get('fields')
        keys = {'policy', 'request', 'fields'}
        if policy in UPDATE_POLICIES:
            keys |= {'anchor', 'opening', 'selected'}
            if plan.get('export') == 'csv' and is_summary(plan):
                keys.add('export')
            elif policy == SUMMARY_CSV_POLICY:
                raise ValueError(_ERROR)
        if policy in _RESUME_POLICIES:
            keys |= {'anchor', 'opening', 'export'}
            binding = plan.get('anchor')
            if policy in _RESUME_EDITS:
                keys.add('selected')
            if (scope is None or not is_summary(plan)
                    or (policy == SUMMARY_RESUME_POLICY and resume_subject(question) != scope[0])
                    or plan.get('export') != 'csv' or not _valid_binding(binding)
                    or binding['item'] != scope[0] or binding['depth'] != 0):
                raise ValueError(_ERROR)
        if (set(plan) != keys or scope is None or not isinstance(fields, list)
                or len(fields) != len(scope[1])):
            raise ValueError(_ERROR)
        for label, row in zip(scope[1], fields, strict=True):
            _validate_field(row, label, {'field'}, plan['policy'])
            if row['field'] != label:
                raise ValueError(_ERROR)
        if policy in _STRUCTURED_POLICIES and scope[2] and sum(row['state'] == 'conflict' for row in fields) > 1:
            raise ValueError(_ERROR)
        if policy in (*UPDATE_POLICIES, *_RESUME_EDITS):
            parser = _RESUME_UPDATE[policy] if policy in _RESUME_EDITS else _UPDATES[policy]
            reply = parser(question)
            binding = plan['anchor']
            selected = next((row for row in fields if row['field'] == plan['selected']), None)
            state = 'withdrawn' if policy in _WITHDRAWAL_POLICIES else 'found'
            if (reply is None or not _valid_binding(binding) or binding['item'] != scope[0]
                    or selected is None or selected['quote'] != question or selected['state'] != state
                    or (policy in SUMMARY_UPDATE_POLICIES and not is_summary(plan))
                    or (policy == JSON_WITHDRAWAL_POLICY and is_summary(plan))
                    or (policy in (JSON_REVISION_POLICY, JSON_WITHDRAWAL_POLICY, *_RESUME_EDITS)
                        and reply['item'] != scope[0])
                    or (reply['field'] and reply['field'] != selected['field'])
                    or (reply['value'] is not None and reply['value'] != selected['answer'])):
                raise ValueError(_ERROR)
    else:
        extra = {'policy', 'request'}
        if plan['policy'] == FOLLOWUP_POLICY:
            binding = plan.get('anchor')
            if followup_field(question) is None or not _valid_binding(binding):
                raise ValueError(_ERROR)
            extra.add('anchor')
        if (scope := _scope(plan)) is None:
            raise ValueError(_ERROR)
        _validate_field(plan, scope['field'], extra, plan['policy'])
    if delivered != output(plan):
        raise ValueError(_ERROR)


def _valid_binding(binding):
    return (isinstance(binding, dict) and set(binding) == {'answer', 'item', 'depth'}
            and type(binding['answer']) is int and 0 < binding['answer'] < 2**63
            and type(binding['depth']) is int and 0 <= binding['depth'] < MAX_FOLLOWUPS
            and isinstance(binding['item'], str) and re.fullmatch(_ITEM, binding['item']) is not None
            and bool(binding['item'].strip()))


def _validate_field(plan, field, extra, policy):
    keys = {'state', 'source', 'basis', 'examined', 'answer'} | extra
    if not isinstance(plan, dict):
        raise ValueError(_ERROR)
    if policy in _STRUCTURED_POLICIES:
        keys |= {'quote', 'choices'}
    if 'calendar_basis' in plan and policy in _SCHEDULE_POLICIES and field == '日期':
        keys.add('calendar_basis')
        calendar = plan['calendar_basis']
        if (not isinstance(calendar, dict) or set(calendar) != {'expression', 'created_at', 'anchor_date', 'zone'}
                or any(not isinstance(value, str) for value in calendar.values())
                or plan.get('state') != 'found'
                or schedule_updates.relative_day(calendar['expression'], calendar['created_at']) != (plan.get('answer'), calendar)):
            raise ValueError(_ERROR)
    maximum = _row_limit(policy) + (policy in _CONFIRMATION_POLICIES)
    if (set(plan) != keys or plan['state'] not in _STATES or not isinstance(plan['examined'], list) or len(plan['examined']) > maximum
            or not isinstance(plan['basis'], list)):
        raise ValueError(_ERROR)
    examined = {}
    for entry in plan['examined']:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(_ERROR)
        mid, digest = entry
        if (type(mid) is not int or not 0 < mid < 2**63 or mid in examined
                or (digest is not None and (not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest)))):
            raise ValueError(_ERROR)
        examined[mid] = digest
    if any(type(mid) is not int or examined.get(mid) is None for mid in plan['basis']):
        raise ValueError(_ERROR)
    sourced = plan['state'] not in ('missing', 'blocked')
    has_answer = plan['state'] in ('found', 'conflict')
    if sourced != (type(plan['source']) is int and plan['source'] in plan['basis']):
        raise ValueError(_ERROR)
    if not sourced and (plan['source'] is not None or plan['basis']):
        raise ValueError(_ERROR)
    if policy in _STRUCTURED_POLICIES:
        quote, choices = plan['quote'], plan['choices']
        if (plan['state'] == 'blocked' or not isinstance(quote, str) or bool(quote) != sourced
                or len(quote.encode('utf-8')) > MAX_ROW_BYTES or not isinstance(choices, list)
                or (len(choices) != 2 if plan['state'] == 'conflict' else bool(choices))
                or any(not isinstance(value, str) or not 1 <= len(value) <= 100 for value in choices)):
            raise ValueError(_ERROR)
    answer = plan['answer']
    if (has_answer != isinstance(answer, str) or (has_answer and (not answer.strip() or len(answer) > 512))
            or (not has_answer and answer is not None)):
        raise ValueError(_ERROR)


def validate_origin(db, sid, before, plan, *, remaining=MAX_FOLLOWUPS, verified_selections=None):
    if capture(db, sid, plan['request'], before, policy=plan['policy'], remaining=remaining,
               verified_selections=verified_selections) != plan:
        raise ValueError(_ERROR)


def still_current(db, sid, before, plan):
    if db.execute('''SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
                     AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1''', (sid, before)).fetchone():
        return False
    return capture(db, sid, plan['request'], before, policy=plan['policy']) == plan


def _all_found(plan):
    fields = plan.get('fields')
    return (isinstance(fields, list) and bool(fields)
            and all(isinstance(row, dict) and row.get('state') == 'found' for row in fields))


def downloadable(plan):
    return (isinstance(plan, dict) and plan.get('policy') in (JSON_POLICY, *JSON_UPDATE_POLICIES)
            and parse_json(plan.get('opening', plan.get('request'))) is not None and _all_found(plan))


def downloadable_csv(plan):
    return (isinstance(plan, dict) and plan.get('policy') in _STRUCTURED_CONTINUATIONS
            and plan.get('export') == 'csv' and is_summary(plan) and _all_found(plan))


def _csv_text(plan):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(('field', 'value', 'source'))
    writer.writerows((row['field'], row['answer'], row['source']) for row in plan['fields'])
    return stream.getvalue()


def download_json(store, sid, answer_id):
    return _download(store, sid, answer_id, JSON_POLICY, downloadable, output, 'JSON')


def download_csv(store, sid, answer_id):
    return _download(store, sid, answer_id, SUMMARY_POLICY, downloadable_csv, _csv_text, 'CSV')


def _download(store, sid, answer_id, read_policy, allowed, render, extension):
    from . import confirmed_answer_read as lookup
    from .chat_history import assert_active, session_id

    sid = session_id(sid)
    unavailable = f'請先完成這份交接的所有待確認欄位，再下載 {extension}。'
    if not 0 < answer_id < 2**63:
        raise ValueError(unavailable)
    with store.connect() as db:
        db.execute('BEGIN')
        assert_active(db, sid)
        record = db.execute("""SELECT c.payload FROM answer_contexts c JOIN messages m ON m.id=c.message_id
                               WHERE m.session_id=? AND m.id=? AND m.role='assistant'""", (sid, answer_id)).fetchone()
        if record is None:
            raise ValueError(unavailable)
        context = local_answer_receipts.load_context(record[0])
        if extension == 'CSV' and isinstance(context, dict):
            from . import scoped_handoff_table

            if context.get(scoped_handoff_table.FIELD) is True:
                return scoped_handoff_table.download_csv(db, sid, answer_id, context)
        if not isinstance(context, dict) or context.get('response_mode') != lookup.MODE:
            raise ValueError(unavailable)
        plan = local_answer_receipts.checked_row(db, answer_id, context, lookup.MODE, lookup.FIELD,
                                                 lookup.validate, validate_origin=lookup.validate_origin)['plan']
        if not allowed(plan):
            raise ValueError(unavailable)
        content = render(plan)
        current = capture(db, sid, plan.get('opening', plan['request']), 2**63 - 1, policy=read_policy)
        if (current is None or not _all_found(current) or render(current) != content
                or [row['source'] for row in current['fields']] != [row['source'] for row in plan['fields']]):
            raise ValueError('這份交接的現行欄位或來源已更新。請重新查閱後再下載。')
        return content


def source_detail(plan):
    if plan['policy'] in (*_BATCH_POLICIES, *_STRUCTURED_POLICIES):
        item = _scope(plan)['item']
        lines = [f'對象「{item}」']
        if plan['policy'] in _STRUCTURED_CONTINUATIONS:
            lines.append(f'承接答覆 #{plan["anchor"]["answer"]}')
        for field in plan['fields']:
            detail = field['field']
            if field['source'] is not None:
                source = field['source']
                detail += f' · {_STATE_LABELS[field["state"]]} · 訊息 #{source}'
                additional = [f'#{mid}' for mid in field['basis'] if mid != source]
                if additional:
                    detail += ' · 一併核對 ' + '、'.join(additional)
                if calendar := field.get('calendar_basis'):
                    detail += ' · ' + schedule_updates.calendar_detail(calendar)
            else:
                detail += ' · 待確認'
            lines.append(detail)
        return '\n'.join(lines)
    scope = _scope(plan)
    detail = f'對象「{scope["item"]}」 · 欄位「{scope["field"]}」'
    if plan['policy'] == FOLLOWUP_POLICY:
        detail += f'\n承接答覆 #{plan["anchor"]["answer"]}'
    if plan['source'] is not None:
        detail += f'\n{_STATE_LABELS[plan["state"]]} · 訊息 #{plan["source"]}'
    if calendar := plan.get('calendar_basis'):
        detail += ' · ' + schedule_updates.calendar_detail(calendar)
    return detail
