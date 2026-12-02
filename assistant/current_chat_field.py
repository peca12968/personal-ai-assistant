"""Read current fields from formal user statements in the same chat."""
import csv
import hashlib
import io
import json
import re
from unicodedata import normalize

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
HISTORY_READ_POLICY = 'current_chat_field_v7'
BATCH_POLICY = 'current_chat_fields_v4'
FOLLOWUP_POLICY = 'current_chat_field_followup_v1'
SINGLE_REPLY_POLICY = 'current_chat_field_reply_v1'
NAMED_REVISION_POLICY = 'current_chat_field_named_revision_v1'
JSON_POLICY = 'current_chat_fields_json_v1'
SUMMARY_POLICY = 'current_chat_fields_summary_v1'
JSON_REPLY_POLICY = 'current_chat_fields_json_reply_v1'
NUMBERED_REPLY_POLICY = 'current_chat_fields_numbered_reply_v1'
JSON_REVISION_POLICY = 'current_chat_fields_json_revision_v1'
JSON_WITHDRAWAL_POLICY = 'current_chat_fields_json_withdrawal_v1'
JSON_CANDIDATES_POLICY = 'current_chat_fields_json_candidates_v1'
SUMMARY_CHANGE_POLICY = 'current_chat_fields_summary_change_v1'
SUMMARY_CSV_POLICY = 'current_chat_fields_summary_csv_v1'
SUMMARY_RESUME_POLICY = 'current_chat_fields_summary_resume_csv_v1'
SUMMARY_RESUME_CHANGE_POLICY = 'current_chat_fields_summary_resume_change_csv_v1'
SUMMARY_RESUME_WITHDRAWAL_POLICY = 'current_chat_fields_summary_resume_withdrawal_csv_v1'
REISSUE_POLICY = 'current_chat_fields_reissue_v1'
REISSUE_REVISION_POLICY = 'current_chat_fields_reissue_revision_v1'
REISSUE_MULTI_REVISION_POLICY = 'current_chat_fields_reissue_multi_revision_v1'
REISSUE_MIXED_EDITS_POLICY = 'current_chat_fields_reissue_mixed_edits_v1'
_COMPOUND_REISSUE_EDITS = (REISSUE_MULTI_REVISION_POLICY, REISSUE_MIXED_EDITS_POLICY)
_REISSUE_EDITS = (REISSUE_REVISION_POLICY, *_COMPOUND_REISSUE_EDITS)
_REISSUE_POLICIES = (REISSUE_POLICY, *_REISSUE_EDITS)
_SCOPED_JSON_EDITS = (JSON_REVISION_POLICY, JSON_WITHDRAWAL_POLICY, JSON_CANDIDATES_POLICY)
JSON_UPDATE_POLICIES = (JSON_REPLY_POLICY, NUMBERED_REPLY_POLICY, *_SCOPED_JSON_EDITS)
SUMMARY_UPDATE_POLICIES = (SUMMARY_CHANGE_POLICY, SUMMARY_CSV_POLICY)
UPDATE_POLICIES = (*JSON_UPDATE_POLICIES, *SUMMARY_UPDATE_POLICIES)
_FIELD_READ_POLICIES = (JSON_POLICY, SUMMARY_POLICY)
_RESUME_EDITS = (SUMMARY_RESUME_CHANGE_POLICY, SUMMARY_RESUME_WITHDRAWAL_POLICY)
_HANDOFF_EDITS = (*_RESUME_EDITS, *_REISSUE_EDITS)
_RESUME_POLICIES = (SUMMARY_RESUME_POLICY, *_RESUME_EDITS)
_WITHDRAWAL_POLICIES = (JSON_WITHDRAWAL_POLICY, SUMMARY_RESUME_WITHDRAWAL_POLICY)
_STRUCTURED_CONTINUATIONS = (*UPDATE_POLICIES, *_RESUME_POLICIES, *_REISSUE_POLICIES)
_STRUCTURED_POLICIES = (*_FIELD_READ_POLICIES, *_STRUCTURED_CONTINUATIONS)
_BINDING_POLICIES = (FOLLOWUP_POLICY, SINGLE_REPLY_POLICY, *_STRUCTURED_CONTINUATIONS)
_SHORT_POLICIES = (POLICY, HISTORY_READ_POLICY, BATCH_POLICY, FOLLOWUP_POLICY)
_CONFIRMATION_POLICIES = (CONFIRMED_SCHEDULE_POLICY, CONFIRMED_SCHEDULE_BATCH_POLICY, *_SHORT_POLICIES)
_BATCH_POLICIES = (FIRST_BATCH_POLICY, DIRECT_SCHEDULE_BATCH_POLICY, CONFIRMED_SCHEDULE_BATCH_POLICY, BATCH_POLICY)
_SCHEDULE_POLICIES = (DIRECT_SCHEDULE_POLICY, DIRECT_SCHEDULE_BATCH_POLICY, *_CONFIRMATION_POLICIES)
POLICIES = (LEGACY_POLICY, PREVIOUS_POLICY, POLICY_WITH_BATCH_READ, FIRST_BATCH_POLICY, SINGLE_REPLY_POLICY,
            NAMED_REVISION_POLICY, *_STRUCTURED_POLICIES, *_SCHEDULE_POLICIES)
_SINGLE_READ_POLICIES = (LEGACY_POLICY, PREVIOUS_POLICY, POLICY_WITH_BATCH_READ, DIRECT_SCHEDULE_POLICY,
                         CONFIRMED_SCHEDULE_POLICY, POLICY, HISTORY_READ_POLICY, FOLLOWUP_POLICY)
REPLY_POLICIES = (SINGLE_REPLY_POLICY, *UPDATE_POLICIES)
_HISTORY_READ_VERSION = 'history_read_version'
HISTORY_READ_VERSION = 3
_HISTORY_READ_PLANS = (BATCH_POLICY, FOLLOWUP_POLICY, *_FIELD_READ_POLICIES, *_RESUME_POLICIES, *_REISSUE_POLICIES)
_ITEM = r'[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48}'
_PREFIX = (
    rf'(?:請問[，,]?)?依我在這段對話的原話[，,][ \t]*「(?P<item>{_ITEM})」'
    r'(?:目前生效的|現在有效的)'
)
_FIELD = r'[\u3400-\u9fff]{2,20}'
_OTHER_WORK_RECORD = re.compile(r'(?P<record>.+)[，,][ \t]*(?:這是另一件工作|另案)[。.]')
_UNAPPROVED_PROPOSAL = re.compile(
    rf'有人(?:提過|提議|建議)「{_ITEM}」(?:的{_FIELD})?(?:改成|改為)[ \t]*'
    rf'(?:{records._VALUE}|[A-Za-z0-9Ａ-Ｚａ-ｚ０-９][A-Za-z0-9Ａ-Ｚａ-ｚ０-９_.－/\-]{{0,63}})'
    r'[，,][ \t]*(?:會議(?:上)?|目前|當時|該案)?(?:尚未|還沒|未)核准[。.]?')
_OTHER_TOPIC_PENDING = re.compile(
    rf'(?:另一個話題|換個話題|另外一件事|另一件事)[，,：:][ \t]*(?:請)?(?:記下|記錄|備註)[ \t]*'
    rf'(?P<subject>「{_ITEM}」|[\u3400-\u9fffA-Za-z]{{2,32}}(?:編號|第)[ \t]*[0-9]{{1,5}}號?)'
    rf'[ \t]*(?:的)?(?:目前)?(?:只有|只剩){_FIELD}(?:待補|待確認)[。.]?')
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
    r'(?:(?P<choices>若有兩個仍有效的選項，另加「候選」鍵，值為按原話依序列出的選項陣列。)'
    r'|(?P<grouped>候選請按欄名分組。))?'
)
_CHOICES_BY_FIELD = 'by_field'
_SUMMARY_REQUEST = re.compile(
    rf'(?:要交班了[，,][ \t]*)?(?:請)?(?:幫我)?(?:把|將)「(?P<item>{_ITEM})」的(?P<fields>{_LABELS})'
    r'(?:整理成|列成)(?:目前的|現行的)?(?:一份)?交接摘要[。.]?'
)
_QUOTED_FIELD_RECORD = re.compile(rf'^(?P<lead>[^「」\r\n]{{0,16}}「{_ITEM}」的)「(?P<field>{_FIELD})」')
_REPLY_VALUE = (
    r'(?:我)?(?:就用|確認用|用|就選|選用|選(?:擇)?)'
    r'(?:「(?P<value>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,100})」|'
    r'第[ \t]*(?P<position>[一二12])[ \t]*(?:個|筆|項))[。.]?'
)
_JSON_REPLY = re.compile(rf'(?:「(?P<field>{_FIELD})」[ \t]*(?:[，,][ \t]*)?)?' + _REPLY_VALUE)
_NUMBERED_REPLY = re.compile(
    r'(?:請)?(?:接回|接續|續填)交接[ \t]+#(?P<source>[1-9][0-9]{0,18})[ \t]*[，,][ \t]*'
    rf'(?:(?P<field>「{_FIELD}」|{_FIELD}?)[ \t]*(?:[，,][ \t]*)?)?' + _REPLY_VALUE)
_SINGLE_CONFLICT_QUESTION = re.compile(
    rf'「(?P<item>{_ITEM})」的(?P<field>{_FIELD})這次要用{records._VALUE}'
    r'還是「(?P<other>[^「」\x00-\x1f]{1,100})」？')
_NAMED_REVISION = re.compile(
    rf'(?:請)?(?:回到|接回|回來看)「(?P<item>{_ITEM})」的「(?P<field>{_FIELD})」'
    r'[，,。；;][ \t]*(?:我(?:已|確認)?|請|就)?(?:改用|改為|改成)[ \t]*'
    r'「(?P<value>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,100})」[。.]?')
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
_REISSUE = re.compile(
    rf'(?:請)?(?:把|將)「(?P<item>{_ITEM})」的交接[，, \t]*'
    r'(?:格式照舊|照(?:原|上次的)格式)[，, \t]*(?:再交(?:付)?一份|重新交付)[。.！!]?')
_NUMBERED_REISSUE = re.compile(
    r'(?:請)?(?:照|按|沿用)交接[ \t]+#([1-9][0-9]{0,18})[ \t]*的格式'
    r'[，, \t]*(?:再交(?:付)?一份|重新交付)[。.！!]?')
_SUMMARY_RESUME_CHANGE = re.compile(
    _RESUME_HEADER + r'[，,。][ \t]*(?:先)?(?:把|將)?(?P<change>[^\r\n]{1,180}?)[，,。；;][ \t]*' + _RESUME_EXPORT
)
_REVISION_DELIMITER = re.compile(r'[ \t]*(?:[；;，,]|\r?\n)[ \t\r\n]*')
_NAMED_WITHDRAWAL_PART = re.compile(
    rf'(?:我)?(?:先|已)?(?:撤回|撤銷)「(?P<item>{_ITEM})」的(?P<field>「{_FIELD}」|{_FIELD})[。.]?')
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
NUMBERED_REPLY_CHANGED = '無法接回指定的待確認交接。請核對這段對話中最新的交接編號及待確認欄位。'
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
            choices = _CHOICES_BY_FIELD if match['grouped'] else bool(match['choices'])
            return item, names, choices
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


def reissue_subject(question):
    match = _REISSUE.fullmatch(question) if isinstance(question, str) else None
    return match['item'] if match and match['item'].strip() else None


def reissue_source(question):
    match = _NUMBERED_REISSUE.fullmatch(question) if isinstance(question, str) else None
    return int(match[1]) if match else None


def revision_reissue(question):
    if not isinstance(question, str) or len(question) > 420 or '#' not in question:
        return None
    matches = []
    for separator in re.finditer(r'[。.;；，,\n]', question):
        stop = separator.end() if separator[0] in '。.' else separator.start()
        left, right = question[:stop].strip(), question[separator.end():].strip()
        for edit, delivery in ((left, right), (right, left)):
            if (revision := named_revision(edit)) and (source := reissue_source(delivery)) is not None:
                matches.append((revision, source))
    return matches[0] if len(matches) == 1 else None


def _compound_reissue(question):
    if not isinstance(question, str) or len(question) > 1400 or '#' not in question:
        return None
    offset, source, edits = 0, None, []
    while offset < len(question) and len(edits) <= 6:
        if match := (_NAMED_REVISION.match(question, offset) or _NAMED_WITHDRAWAL_PART.match(question, offset)):
            value = match.groupdict().get('value')
            if not match['item'].strip() or (value is not None and not value.strip()):
                return None
            edits.append({'item': match['item'], 'field': match['field'].strip('「」'),
                          'value': value, 'quote': match[0]})
        elif source is None and (match := _NUMBERED_REISSUE.match(question, offset)):
            source = int(match[1])
        else:
            return None
        end = match.end()
        if end == len(question):
            if 2 <= len(edits) <= 6 and source is not None and any(edit['value'] is not None for edit in edits):
                policy = (REISSUE_MIXED_EDITS_POLICY if any(edit['value'] is None for edit in edits)
                          else REISSUE_MULTI_REVISION_POLICY)
                return policy, edits, source
            return None
        if match[0][-1] in '。.！!':
            offset = end + len(question[end:]) - len(question[end:].lstrip())
        elif separator := _REVISION_DELIMITER.match(question, end):
            offset = separator.end()
        else:
            return None
    return None


def _reissue_edits(question, policy):
    if policy in _COMPOUND_REISSUE_EDITS:
        command = _compound_reissue(question)
        return command[1:] if command and command[0] == policy else None
    if command := revision_reissue(question):
        revision, source = command
        return ({**revision.groupdict(), 'quote': question},), source
    return None


def structured_read_policy(question):
    if parse_json(question):
        return JSON_POLICY
    if parse_summary(question):
        return SUMMARY_POLICY
    if revision_reissue(question):
        return REISSUE_REVISION_POLICY
    if command := _compound_reissue(question):
        return command[0]
    if reissue_subject(question) or reissue_source(question) is not None:
        return REISSUE_POLICY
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


def numbered_reply(question):
    match = _NUMBERED_REPLY.fullmatch(question) if isinstance(question, str) else None
    if match:
        return {**match.groupdict(), 'source': int(match['source']),
                'field': match['field'].strip('「」') if match['field'] else None}
    return None


def named_revision(question):
    match = _NAMED_REVISION.fullmatch(question) if isinstance(question, str) else None
    return match if match and match['item'].strip() and match['value'].strip() else None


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


def json_candidates(question):
    match = records._CONFLICT.fullmatch(question) if isinstance(question, str) else None
    if (match and match['item'].strip() and match['value'].strip() and match['other'].strip()
            and match['value'] != match['other']):
        return match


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
_UPDATES = {JSON_REPLY_POLICY: json_reply, NUMBERED_REPLY_POLICY: numbered_reply, JSON_REVISION_POLICY: json_revision,
            JSON_WITHDRAWAL_POLICY: json_withdrawal, JSON_CANDIDATES_POLICY: json_candidates,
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
    if plan['policy'] == SINGLE_REPLY_POLICY:
        return {'item': plan['anchor']['item'], 'field': plan['field']}
    if plan['policy'] == NAMED_REVISION_POLICY:
        return named_revision(plan['request'])
    return parse(plan['request'])


def _previous(db, sid, before, policies, remaining, *, verify_origin=True):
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
        db, row[0], context, lookup.MODE, lookup.FIELD, lookup.validate,
        validate_origin=check_source if verify_origin else None)['plan']
    return row[0], checked


def _binding(mid, plan):
    depth = plan['anchor']['depth'] + 1 if plan['policy'] in _BINDING_POLICIES else 0
    if depth >= MAX_FOLLOWUPS:
        return None
    return {'answer': mid, 'item': _scope(plan)['item'], 'depth': depth}


def _revision_reference(db, sid, before, revision):
    from . import confirmed_answer_read as lookup

    policies = tuple(policy for policy in POLICIES if policy != NAMED_REVISION_POLICY)
    placeholders = ','.join('?' for _ in policies)
    saved_path = f'$.{lookup.FIELD}'
    quoted_item = f'「{revision["item"]}」'
    rows = db.execute(f'''SELECT r.answer_message_id, CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.status='succeeded' AND r.user_message_id<r.answer_message_id
          AND r.answer_message_id<? AND json_extract(r.context_json,?) IN ({placeholders})
          AND (instr(json_extract(r.context_json,'$.current_request'),?)>0
               OR instr(json_extract(r.context_json,?),?)>0 OR json_extract(r.context_json,?)=?)
        ORDER BY r.answer_message_id DESC LIMIT ?''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, before, f'{saved_path}.policy', *policies, quoted_item,
         f'{saved_path}.opening', quoted_item, f'{saved_path}.anchor.item', revision['item'], MAX_ROWS)).fetchall()
    for mid, raw in rows:
        context = local_answer_receipts.load_context(raw)
        receipt = context.get(lookup.FIELD) if isinstance(context, dict) else None
        plan = receipt.get('plan') if isinstance(receipt, dict) else None
        if not isinstance(plan, dict) or plan.get('policy') not in policies:
            raise ValueError(_ERROR)
        scope = _scope(plan)
        if scope is None or scope['item'] != revision['item']:
            continue
        fields = ([row['field'] for row in plan['fields']] if 'fields' in plan else [scope['field']])
        if revision['field'] in fields:
            local_answer_receipts.checked_row(db, mid, context, lookup.MODE, lookup.FIELD, lookup.validate)
            return {'kind': 'answer', 'message_id': mid}

    # A formal statement can establish the exact field before the first lookup.
    for mid, text in db.execute('''SELECT id, CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
        FROM messages WHERE session_id=? AND role='user' AND id<? AND instr(content,?)>0
          AND id NOT IN (SELECT message_id FROM local_memory_messages)
        ORDER BY id DESC LIMIT ?''', (MAX_ROW_BYTES, sid, before, quoted_item, MAX_ROWS)):
        if text is None:
            continue
        statement = text.strip()
        clauses = records._job_clauses(statement, _STATEMENTS)
        if not clauses and (plain := _unquote_record_field(statement)):
            clauses = records._job_clauses(plain, _STATEMENTS)
        if not clauses and (tagged := _OTHER_WORK_RECORD.fullmatch(statement)):
            if registration := records._REGISTERED.fullmatch(tagged['record'] + '。'):
                clauses = [registration]
        if clauses and any(clause.re is not records._PROPOSAL and records._same_field(clause, revision)
                           for clause in clauses):
            return {'kind': 'record', 'message_id': mid}
    return None


def capture_named_revision(db, sid, request, before):
    revision = named_revision(request)
    if revision is None:
        return None
    reference = _revision_reference(db, sid, before, revision)
    if reference is None:
        raise ValueError('找不到這段對話中可核對的工作及欄位。請確認完整名稱，或補上原來的正式紀錄。')
    return {'policy': NAMED_REVISION_POLICY, 'request': request, 'reference': reference,
            'state': 'found', 'source': before, 'basis': [before],
            'examined': [[before, hashlib.sha256(request.encode('utf-8')).hexdigest()]], 'answer': revision['value']}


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


def pending_single(db, sid, before=2**63 - 1, *, remaining=MAX_FOLLOWUPS, verify_origin=True):
    previous = _previous(db, sid, before, _SINGLE_READ_POLICIES, remaining, verify_origin=verify_origin)
    if previous and previous[1]['state'] != 'found' and _binding(*previous):
        return previous
    return None


def _capture_single_reply(db, sid, request, before, remaining, *, verify_origin=True):
    reply = json_reply(request)
    if reply is None or (previous := pending_single(db, sid, before, remaining=remaining,
                                                    verify_origin=verify_origin)) is None:
        return None
    mid, parent = previous
    scope = _scope(parent)
    if reply['field'] and reply['field'] != scope['field']:
        raise ValueError(PARENT_CHANGED)
    value = reply['value']
    if parent['state'] == 'conflict':
        shown = _SINGLE_CONFLICT_QUESTION.fullmatch(parent['answer'])
        if shown is None or not records._same_field(shown, scope):
            raise ValueError(PARENT_CHANGED)
        choices = (shown['value'], shown['other'])
        if reply['position']:
            value = choices[0 if reply['position'] in ('一', '1') else 1]
        if value not in choices:
            raise ValueError('請從上一則列出的兩個值中選擇，或明確更正這個欄位。')
    if not value or not value.strip():
        raise ValueError('請回覆這個欄位要使用的確切值。')
    return {'policy': SINGLE_REPLY_POLICY, 'request': request, 'anchor': _binding(mid, parent),
            'field': scope['field'], 'state': 'found', 'source': before, 'basis': [before],
            'examined': [[before, hashlib.sha256(request.encode('utf-8')).hexdigest()]], 'answer': value}


def prepare_json_reply(db, sid, request, before, *, remaining=MAX_FOLLOWUPS):
    reply = json_reply(request)
    if reply is None or (pending := pending_json(db, sid, before, remaining=remaining)) is None:
        return None
    mid, plan, fields = pending
    field, value = _prepare_field_reply(plan, fields, reply)
    return mid, plan, field, value


def _prepare_field_reply(plan, fields, reply):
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
    return field, value


def _prepare_numbered_reply(db, sid, request, before, remaining, verified_selections):
    from . import confirmed_answer_read as lookup

    reply = numbered_reply(request)
    if reply is None:
        return None
    mid = reply['source']
    if remaining <= 0 or mid >= before:
        raise ValueError(NUMBERED_REPLY_CHANGED)
    row = db.execute('''SELECT CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                        FROM messages m JOIN answer_contexts c ON c.message_id=m.id
                        WHERE m.id=? AND m.session_id=? AND m.role='assistant' ''',
                     (local_answer_receipts.MAX_JSON_BYTES, mid, sid)).fetchone()
    if row is None:
        raise ValueError(NUMBERED_REPLY_CHANGED)
    context = local_answer_receipts.load_context(row[0])
    receipt = context.get(lookup.FIELD) if isinstance(context, dict) else None
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if (not isinstance(plan, dict) or plan.get('policy') not in _STRUCTURED_POLICIES
            or context.get('response_mode') != lookup.MODE):
        raise ValueError(NUMBERED_REPLY_CHANGED)

    def check_source(db, sid, uid, prior):
        validate_origin(db, sid, uid, prior, remaining=remaining - 1, verified_selections=verified_selections)

    plan = local_answer_receipts.checked_row(db, mid, context, lookup.MODE, lookup.FIELD, lookup.validate,
                                             validate_origin=check_source)['plan']
    pending = [field for field in plan['fields'] if field['state'] != 'found']
    if not pending or _binding(mid, plan) is None:
        raise ValueError(NUMBERED_REPLY_CHANGED)
    opening = plan.get('opening', plan['request'])
    base = SUMMARY_POLICY if is_summary(plan) else JSON_POLICY
    current = capture(db, sid, opening, before, policy=base, verified_selections=verified_selections)
    # Intervening reads may extend the scan. The operative values, choices, and authorities must agree.
    if current is None or any(
            {key: value for key, value in prior.items() if key != 'examined'}
            != {key: value for key, value in latest.items() if key != 'examined'}
            for prior, latest in zip(plan['fields'], current['fields'], strict=True)):
        raise ValueError(NUMBERED_REPLY_CHANGED)
    field, value = _prepare_field_reply(plan, pending, reply)
    return mid, plan, field, value


def prepare_update(db, sid, request, before, policy, *, remaining=MAX_FOLLOWUPS, verified_selections=None):
    if policy == JSON_REPLY_POLICY:
        return prepare_json_reply(db, sid, request, before, remaining=remaining)
    if policy == NUMBERED_REPLY_POLICY:
        return _prepare_numbered_reply(db, sid, request, before, remaining,
                                       {} if verified_selections is None else verified_selections)
    change = _UPDATES[policy](request)
    if change is None or (previous := active_structured(db, sid, before, remaining=remaining)) is None:
        return None
    mid, plan = previous
    if policy in SUMMARY_UPDATE_POLICIES and not is_summary(plan):
        return None
    if policy in (JSON_WITHDRAWAL_POLICY, JSON_CANDIDATES_POLICY) and is_summary(plan):
        return None
    if policy in _SCOPED_JSON_EDITS and change['item'] != _scope(plan)['item']:
        return None
    field = next((row for row in plan['fields'] if row['field'] == change['field']), None)
    if policy == JSON_CANDIDATES_POLICY:
        if field is None or field['state'] != 'conflict':
            return None
        return mid, plan, field, records._conflict_result(change, change, before)
    return (mid, plan, field, change['value']) if field is not None else None


def _capture_update(db, sid, request, before, policy, remaining, verified_selections=None):
    prepared = prepare_update(db, sid, request, before, policy, remaining=remaining,
                              verified_selections=verified_selections)
    if prepared is None:
        return None
    mid, plan, field, value = prepared
    if policy == JSON_CANDIDATES_POLICY:
        updated = _updated_field(field, before, request, None)
        updated.update(state='conflict', answer=value['交件原文'], choices=value['可選原值'])
    else:
        updated = _updated_field(field, before, request, value)
    result = {'policy': policy, 'request': request, 'anchor': _binding(mid, plan),
              'opening': plan.get('opening', plan['request']), 'selected': field['field'],
              'fields': [updated if row is field else row for row in plan['fields']]}
    if policy == SUMMARY_CSV_POLICY or plan.get('export') == 'csv':
        result['export'] = 'csv'
    return result


def capture_update(db, sid, request, before, policy):
    plan = _capture_update(db, sid, request, before, policy, MAX_FOLLOWUPS)
    if plan is None and policy == JSON_REPLY_POLICY:
        return _capture_single_reply(db, sid, request, before, MAX_FOLLOWUPS)
    return plan


def _updated_field(field, before, request, value, *, quote=None):
    state = 'withdrawn' if value is None else 'found'
    return {**field, 'state': state, 'source': before, 'basis': [before],
            'examined': [[before, hashlib.sha256(request.encode('utf-8')).hexdigest()]],
            'answer': value, 'quote': request if quote is None else quote, 'choices': []}


def accepts_followup(store, sid, question, before):
    if store is None or sid is None or followup_field(question) is None:
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        return anchor(db, sid, before) is not None


def _row_limit(policy):
    return MAX_ROWS + MAX_FOLLOWUPS if policy in (*_SHORT_POLICIES, *_STRUCTURED_POLICIES) else MAX_ROWS


def _user_rows(db, sid, before, limit, *, since=0):
    return db.execute('''SELECT id, CASE WHEN length(CAST(content AS BLOB))<=? THEN content END, created_at
                         FROM messages WHERE session_id=? AND role='user' AND id>=? AND id<?
                         AND id NOT IN (SELECT message_id FROM local_memory_messages)
                         ORDER BY id DESC LIMIT ?''', (MAX_ROW_BYTES, sid, since, before, limit))


def named_field_evidence(db, sid, names, field, before, *, since=0, history_version=HISTORY_READ_VERSION,
                         verified_selections=None):
    rows = list(_user_rows(db, sid, before, _row_limit(JSON_POLICY), since=since))
    verified = {} if verified_selections is None else verified_selections
    approvals, fields, used = {}, [], 0
    for name in names:
        reads = {}
        fields.append(_capture_field(db, sid, rows, {'item': name, 'field': field}, JSON_POLICY, approvals, before, verified,
                                     history_reads=reads, history_version=history_version))
        used = max(used, max(reads.values(), default=0))
    return fields, used


def _resume_summary(db, sid, request, before, policy, verified_selections, history_read_version):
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
        current = capture(db, sid, opening, before, policy=SUMMARY_POLICY, verified_selections=verified_selections,
                          history_read_version=history_read_version)
        if current is None:
            return None
        result = {'policy': policy, 'request': request, 'opening': opening,
                  'anchor': _binding(mid, original), 'fields': current['fields'], 'export': 'csv'}
        if _HISTORY_READ_VERSION in current:
            result[_HISTORY_READ_VERSION] = current[_HISTORY_READ_VERSION]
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


def _reissue_handoff(db, sid, request, before, policy, remaining, verified_selections, history_read_version):
    from . import confirmed_answer_read as lookup

    revisions = ()
    if policy in _REISSUE_EDITS:
        if (command := _reissue_edits(request, policy)) is None:
            return None
        revisions, source = command
        item = revisions[0]['item']
        selected = [revision['field'] for revision in revisions]
        if len(set(selected)) != len(selected) or any(revision['item'] != item for revision in revisions):
            return None
    else:
        item = reissue_subject(request)
        source = reissue_source(request)
    if remaining <= 0 or (source is None and item is None) or (source is not None and source >= before):
        return None
    # A reissue reuses a format choice. An explicit later read or edit can replace it.
    policies = (_STRUCTURED_POLICIES if source is not None else
                (*_FIELD_READ_POLICIES, *UPDATE_POLICIES, *_RESUME_POLICIES, *_REISSUE_EDITS))
    placeholders = ','.join('?' for _ in policies)
    source_match = 'r.answer_message_id=?' if source is not None else 'instr(opening, ?) > 0'
    target = source if source is not None else f'「{item}」'
    rows = db.execute(f'''SELECT r.answer_message_id, c.payload,
            COALESCE(json_extract(r.context_json, ?), json_extract(r.context_json, '$.current_request')) AS opening
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.status='succeeded' AND r.answer_message_id<?
            AND json_extract(r.context_json, ?) IN ({placeholders}) AND {source_match}
        ORDER BY r.answer_message_id DESC''',
        (f'$.{lookup.FIELD}.opening', sid, before, f'$.{lookup.FIELD}.policy', *policies, target))
    for mid, payload, opening in rows:
        layout = parse_summary(opening) or parse_json(opening)
        if layout is None or (source is None and layout[0] != item):
            continue
        if revisions and (layout[0] != item or any(field not in layout[1] for field in selected)):
            return None

        def check_source(db, sid, user_id, plan):
            validate_origin(db, sid, user_id, plan, remaining=remaining-1, verified_selections=verified_selections)

        original = local_answer_receipts.checked_row(db, mid, local_answer_receipts.load_context(payload),
            lookup.MODE, lookup.FIELD, lookup.validate, validate_origin=check_source)['plan']
        if original.get('opening', original['request']) != opening:
            raise ValueError(_ERROR)
        anchor = _binding(mid, original)
        base = SUMMARY_POLICY if is_summary(original) else JSON_POLICY
        replacements = {edit['field']: (request, edit['value'], edit['quote'])
                        for edit in revisions}
        current = capture(db, sid, opening, before, policy=base, verified_selections=verified_selections,
                          history_read_version=history_read_version, replacements=replacements)
        if anchor is None or current is None:
            return None
        export = original.get('export', 'summary' if base == SUMMARY_POLICY else 'json')
        result = {'policy': policy, 'request': request, 'opening': opening, 'anchor': anchor,
                  'fields': current['fields'], 'export': export}
        if policy == REISSUE_REVISION_POLICY:
            result['selected'] = selected[0]
        elif policy in _COMPOUND_REISSUE_EDITS:
            result['selected_fields'] = selected
        if _HISTORY_READ_VERSION in current:
            result[_HISTORY_READ_VERSION] = current[_HISTORY_READ_VERSION]
        return result
    return None


def capture(db, sid, request, before, *, policy=None, remaining=MAX_FOLLOWUPS, verified_selections=None,
            handoff_reads=(), handoff_decision=None, history_read_version=HISTORY_READ_VERSION, replacements=None):
    # Reuse verified historical selections only while rebuilding this snapshot.
    if verified_selections is None:
        verified_selections = {}
    if policy is None:
        policy = FOLLOWUP_POLICY if followup_field(request) else (BATCH_POLICY if parse_batch(request) else HISTORY_READ_POLICY)
    if policy == SINGLE_REPLY_POLICY:
        return _capture_single_reply(db, sid, request, before, remaining)
    if policy == NAMED_REVISION_POLICY:
        return capture_named_revision(db, sid, request, before)
    if policy in UPDATE_POLICIES:
        return _capture_update(db, sid, request, before, policy, remaining, verified_selections)
    if policy in _RESUME_POLICIES:
        return _resume_summary(db, sid, request, before, policy, verified_selections, history_read_version)
    if policy in _REISSUE_POLICIES:
        return _reissue_handoff(db, sid, request, before, policy, remaining, verified_selections, history_read_version)
    binding = None
    structured_scope = None
    if policy in _FIELD_READ_POLICIES:
        structured_scope = (parse_json if policy == JSON_POLICY else parse_summary)(request)
        if structured_scope is None:
            return None
    if policy == FOLLOWUP_POLICY:
        if followup_field(request) is None or (binding := anchor(db, sid, before, remaining=remaining)) is None:
            return None
    rows = _user_rows(db, sid, before, _row_limit(policy) + (structured_scope is not None))
    plan = {'policy': policy, 'request': request}
    if binding is not None:
        plan['anchor'] = binding
    approvals = {}
    # Single-field v7 receipts already include the first history-read rules without a separate marker.
    legacy_history = int(policy == HISTORY_READ_POLICY)
    history_version = max(legacy_history, history_read_version) if policy in _HISTORY_READ_PLANS or legacy_history else 0
    history_reads = {}
    if structured_scope is not None:
        item, labels, requested_choices = structured_scope
        history = list(rows)
        limit = _row_limit(policy)
        scoped = []
        for label in labels:
            if replacements and label in replacements:
                raw, value, quote = replacements[label]
                field = _updated_field({'field': label}, before, raw, value, quote=quote)
            else:
                field = {'field': label, **_capture_field(db, sid, history[:limit], {'item': item, 'field': label},
                                                          policy, approvals, before, verified_selections,
                                                          history_reads=history_reads, history_version=history_version)}
            scoped.append(field)
        if any(field['state'] == 'blocked' or (field['state'] == 'missing' and len(history) > limit)
               for field in scoped):
            return None
        if requested_choices is True and sum(field['state'] == 'conflict' for field in scoped) > 1:
            return None
        plan['fields'] = scoped
    elif policy in _BATCH_POLICIES:
        item, fields = parse_batch(request)
        history = list(rows)
        plan['fields'] = [{'field': field, **_capture_field(db, sid, history, {'item': item, 'field': field},
                                                           policy, approvals, before, verified_selections,
                                                           history_reads=history_reads, history_version=history_version)} for field in fields]
    else:
        plan.update(_capture_field(db, sid, rows, _scope(plan), policy, approvals, before, verified_selections,
                                   handoff_reads=handoff_reads, handoff_decision=handoff_decision,
                                   history_reads=history_reads, history_version=history_version))
    if (used := max(history_reads.values(), default=0)) > legacy_history:
        plan[_HISTORY_READ_VERSION] = used
    return plan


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


def _saved_independent_read(db, sid, mid, text, before, policy):
    from . import chat_message_compare, document_line_copy, historical_handoff_compare, profile_tone_read, web_answer_read

    if historical_handoff_compare.request(text) is not None:
        # A verified read receipt establishes that this user message was a lookup.
        # Replaying its current-value plan here would recurse through earlier comparisons.
        tool, documents, source_check = chat_message_compare, False, None
    elif policy not in _FIELD_READ_POLICIES:
        return False
    elif profile_tone_read.matches(text):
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
        if policy == SINGLE_REPLY_POLICY:
            # Check the original pending answer and its scope without replaying every earlier lookup again.
            if _capture_single_reply(db, sid, plan['request'], user_message_id, MAX_FOLLOWUPS, verify_origin=False) != plan:
                raise ValueError(_ERROR)
        else:
            validate_origin(db, sid, user_message_id, plan, verified_selections=verified_selections)

    context = local_answer_receipts.load_context(row[1])
    source_check = check_source if policy in (SINGLE_REPLY_POLICY, NAMED_REVISION_POLICY, NUMBERED_REPLY_POLICY,
                                              *SUMMARY_UPDATE_POLICIES, *_HANDOFF_EDITS) else None
    plan = local_answer_receipts.checked_row(db, row[0], context, lookup.MODE, lookup.FIELD, lookup.validate,
                                             validate_origin=source_check)['plan']
    scope = _scope(plan)
    if policy in (SINGLE_REPLY_POLICY, NAMED_REVISION_POLICY):
        fields = ({**plan, 'field': scope['field']},)
    elif policy in _COMPOUND_REISSUE_EDITS:
        fields = [field for field in plan['fields'] if field['field'] in plan['selected_fields']]
    else:
        fields = (next(field for field in plan['fields'] if field['field'] == plan['selected']),)
    if any(field['source'] != mid for field in fields):
        raise ValueError(_ERROR)
    selected = {(scope['item'], field['field']):
                (field['answer'], field['quote'] if policy in _COMPOUND_REISSUE_EDITS else None)
                for field in fields}
    verified_selections[key] = selected
    return selected


def _failed_field_update(db, sid, mid, request, policy):
    from . import confirmed_answer_read as lookup

    return db.execute('''SELECT 1 FROM answer_runs WHERE session_id=? AND user_message_id=?
                         AND status IN ('failed','cancelled','interrupted') AND answer_message_id IS NULL
                         AND json_extract(context_json,?)=? AND json_extract(context_json,'$.current_request')=?
                         LIMIT 1''', (sid, mid, f'$.{lookup.FIELD}.policy', policy, request)).fetchone() is not None


def _unquote_record_field(text):
    match = _QUOTED_FIELD_RECORD.match(text)
    return match['lead'] + match['field'] + text[match.end():] if match else None


def _separate_pending_note(text, item):
    note = _OTHER_TOPIC_PENDING.fullmatch(text)
    if note is None:
        return False
    subject = normalize('NFKC', note['subject'].strip('「」')).casefold()
    name = normalize('NFKC', item).casefold()
    return (name not in subject and subject not in name
            and not re.search(r'原本|剛才|先前|上一|那個|同一|原工作|本案|同案', subject))


def _capture_field(db, sid, rows, scope, policy, approvals, before, verified_selections, *,
                   handoff_reads=(), handoff_decision=None, history_reads, history_version):
    from . import current_handoff_reply, historical_handoff_selection, work_delivery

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
        if mid in handoff_reads:
            continue
        if handoff_reads and stripped.endswith('，另案。'):
            other = records._REGISTERED.fullmatch(stripped.removesuffix('，另案。') + '。')
            if other is not None and other['item'] != scope['item']:
                continue
        read_policy = structured_read_policy(stripped)
        if (parse(stripped) or previous_reply.numbered_copy_matches(stripped)
                or (policy in (*_SHORT_POLICIES, *_FIELD_READ_POLICIES) and followup_field(stripped) is not None)
                or (policy in _FIELD_READ_POLICIES and chat_calculation.parse_request(stripped))
                or (policy != LEGACY_POLICY and work_delivery.matches_json_request(stripped))
                or (policy not in (LEGACY_POLICY, PREVIOUS_POLICY) and parse_batch(stripped))
                or (read_policy and read_policy not in _HANDOFF_EDITS
                    and _saved_read(db, sid, mid, before, read_policy))):
            continue
        selection = None
        if json_reply(stripped):
            selection = (_saved_selection(db, sid, mid, before, JSON_REPLY_POLICY, verified_selections)
                         or _saved_selection(db, sid, mid, before, SINGLE_REPLY_POLICY, verified_selections))
        elif numbered_reply(stripped):
            selection = _saved_selection(db, sid, mid, before, NUMBERED_REPLY_POLICY, verified_selections)
            if selection is None and _failed_field_update(db, sid, mid, stripped, NUMBERED_REPLY_POLICY):
                continue
        elif named_revision(stripped):
            selection = _saved_selection(db, sid, mid, before, NAMED_REVISION_POLICY, verified_selections)
        elif summary_change(stripped):
            selection = _saved_selection(db, sid, mid, before, SUMMARY_CHANGE_POLICY, verified_selections)
        elif summary_csv_change(stripped):
            selection = _saved_selection(db, sid, mid, before, SUMMARY_CSV_POLICY, verified_selections)
        elif read_policy in _HANDOFF_EDITS:
            selection = _saved_selection(db, sid, mid, before, read_policy, verified_selections)
            if (selection is None and read_policy in _REISSUE_EDITS
                    and _failed_field_update(db, sid, mid, stripped, read_policy)):
                continue
        quoted_source = None
        if selection:
            item, field = scope['item'], scope['field']
            if (item, field) not in selection:
                continue
            value, quote = selection[item, field]
            quoted_source = text if quote is None else quote
            if value is None:
                clauses = [records._WITHDRAWAL.fullmatch(f'我撤回「{item}」的{field}。')]
            else:
                clauses = [records._CONFIRMED_CHANGE.fullmatch(f'我確認「{item}」的{field}改為「{value}」。')]
        else:
            clauses = records._job_clauses(stripped, patterns)
            if not clauses and (compound_update := historical_handoff_selection.decision_clause(
                    db, sid, mid, stripped, before, inflight=handoff_decision)):
                clause, quoted_source = compound_update
                clauses = [clause]
            if not clauses and policy in _FIELD_READ_POLICIES and (plain := _unquote_record_field(stripped)):
                single = records._job_clauses(plain, patterns)
                if single and len(single) == 1:
                    clauses, quoted_source = single, stripped
            if not clauses and history_version >= 2 and (tagged := _OTHER_WORK_RECORD.fullmatch(stripped)):
                registration = records._REGISTERED.fullmatch(tagged['record'] + '。')
                if registration is not None:
                    clauses, quoted_source = [registration], stripped
                    history_reads[mid] = 2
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
            if history_version:
                if mid not in history_reads:
                    if history_version >= 3 and current_handoff_reply.saved_read(db, sid, mid, stripped, before, verified_selections):
                        history_reads[mid] = 3
                    elif records._CONDITIONAL_CHANGE.fullmatch(stripped):
                        history_reads[mid] = 1
                    elif history_version >= 2 and (_UNAPPROVED_PROPOSAL.fullmatch(stripped)
                                                   or _separate_pending_note(stripped, scope['item'])):
                        history_reads[mid] = 2
                    else:
                        history_reads[mid] = historical_handoff_selection.saved_read(
                            db, sid, mid, stripped, before, allow_recent=history_version >= 2)
                if history_reads[mid]:
                    continue
            if _saved_independent_read(db, sid, mid, stripped, before, policy):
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
                exact_quote = quoted_source or authority[-1][0]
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


def single_line_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).translate(_JSON_LINE_BREAKS)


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
                if requested_choices == _CHOICES_BY_FIELD:
                    result.setdefault('候選', {})[field] = row['choices']
                else:
                    result['候選'] = row['choices']
        return single_line_json(result)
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
    if plan['policy'] in (SINGLE_REPLY_POLICY, NAMED_REVISION_POLICY):
        scope = _scope(plan)
        action = '已確認' if plan['policy'] == SINGLE_REPLY_POLICY else '已更新'
        return f'{action}「{scope["item"]}」的「{scope["field"]}」為「{plan["answer"]}」。'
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
    version_keys = set()
    if _HISTORY_READ_VERSION in plan:
        version = plan[_HISTORY_READ_VERSION]
        if (type(version) is not int or version not in (1, 2, 3)
                or (policy not in _HISTORY_READ_PLANS and (policy != HISTORY_READ_POLICY or version < 2))):
            raise ValueError(_ERROR)
        version_keys.add(_HISTORY_READ_VERSION)
    if policy in (*_BATCH_POLICIES, *_STRUCTURED_POLICIES):
        scope = _structured_layout(plan) if policy in _STRUCTURED_POLICIES else parse_batch(question)
        fields = plan.get('fields')
        keys = {'policy', 'request', 'fields'} | version_keys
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
        if policy in _REISSUE_POLICIES:
            keys |= {'anchor', 'opening', 'export'}
            binding = plan.get('anchor')
            formats = ('summary', 'csv') if is_summary(plan) else ('json',)
            if policy in _REISSUE_EDITS:
                command = _reissue_edits(question, policy)
                if command is None:
                    raise ValueError(_ERROR)
                revisions, source = command
                keys.add('selected' if policy == REISSUE_REVISION_POLICY else 'selected_fields')
            else:
                source = reissue_source(question)
            if (scope is None or not _valid_binding(binding)
                    or (source is None and reissue_subject(question) != scope[0])
                    or (source is not None and source != binding['answer'])
                    or binding['item'] != scope[0] or plan.get('export') not in formats):
                raise ValueError(_ERROR)
        if (set(plan) != keys or scope is None or not isinstance(fields, list)
                or len(fields) != len(scope[1])):
            raise ValueError(_ERROR)
        for label, row in zip(scope[1], fields, strict=True):
            _validate_field(row, label, {'field'}, plan['policy'])
            if row['field'] != label:
                raise ValueError(_ERROR)
        if policy in _STRUCTURED_POLICIES and scope[2] is True and sum(row['state'] == 'conflict' for row in fields) > 1:
            raise ValueError(_ERROR)
        if policy in _REISSUE_EDITS:
            selected = [plan['selected']] if policy == REISSUE_REVISION_POLICY else plan['selected_fields']
            labels = [edit['field'] for edit in revisions]
            if selected != labels or len(set(labels)) != len(labels):
                raise ValueError(_ERROR)
            by_field = {row['field']: row for row in fields}
            sources = set()
            for edit in revisions:
                row = by_field.get(edit['field'])
                state = 'withdrawn' if edit['value'] is None else 'found'
                if (edit['item'] != scope[0] or row is None or row['state'] != state
                        or row['answer'] != edit['value'] or row['quote'] != edit['quote']
                        or row['basis'] != [row['source']] or row['source'] <= binding['answer']):
                    raise ValueError(_ERROR)
                sources.add(row['source'])
            if len(sources) != 1:
                raise ValueError(_ERROR)
        if policy in (*UPDATE_POLICIES, *_RESUME_EDITS):
            parser = _RESUME_UPDATE[policy] if policy in _RESUME_EDITS else _UPDATES[policy]
            reply = parser(question)
            binding = plan['anchor']
            selected = next((row for row in fields if row['field'] == plan['selected']), None)
            state = ('conflict' if policy == JSON_CANDIDATES_POLICY else
                     'withdrawn' if policy in _WITHDRAWAL_POLICIES else 'found')
            if (reply is None or not _valid_binding(binding) or binding['item'] != scope[0]
                    or selected is None or selected['quote'] != question or selected['state'] != state
                    or (policy in SUMMARY_UPDATE_POLICIES and not is_summary(plan))
                    or (policy in (JSON_WITHDRAWAL_POLICY, JSON_CANDIDATES_POLICY) and is_summary(plan))
                    or (policy in (*_SCOPED_JSON_EDITS, *_RESUME_EDITS)
                        and reply['item'] != scope[0])
                    or (policy == NUMBERED_REPLY_POLICY and
                        (reply['source'] != binding['answer'] or selected['source'] <= binding['answer']))
                    or (reply['field'] and reply['field'] != selected['field'])
                    or (state != 'conflict' and reply['value'] is not None and reply['value'] != selected['answer'])):
                raise ValueError(_ERROR)
            if state == 'conflict':
                exact = records._conflict_result(reply, reply, selected['source'])
                if (selected['choices'], selected['answer']) != (exact['可選原值'], exact['交件原文']):
                    raise ValueError(_ERROR)
    else:
        extra = {'policy', 'request'} | version_keys
        if plan['policy'] == FOLLOWUP_POLICY:
            binding = plan.get('anchor')
            if followup_field(question) is None or not _valid_binding(binding):
                raise ValueError(_ERROR)
            extra.add('anchor')
        if policy == SINGLE_REPLY_POLICY:
            reply = json_reply(question)
            field = plan.get('field')
            if (reply is None or not _valid_binding(plan.get('anchor')) or not isinstance(field, str)
                    or not re.fullmatch(_FIELD, field) or reply['field'] not in (None, field)
                    or (reply['position'] is None and reply['value'] != plan.get('answer'))
                    or plan.get('state') != 'found' or plan.get('basis') != [plan.get('source')]):
                raise ValueError(_ERROR)
            extra.update(('anchor', 'field'))
        if policy == NAMED_REVISION_POLICY:
            revision = named_revision(question)
            reference = plan.get('reference')
            source = plan.get('source')
            if (revision is None or not isinstance(reference, dict) or reference.keys() != {'kind', 'message_id'}
                    or reference['kind'] not in ('answer', 'record') or type(reference['message_id']) is not int
                    or type(source) is not int or not 0 < reference['message_id'] < source
                    or revision['value'] != plan.get('answer') or plan.get('state') != 'found'
                    or plan.get('basis') != [source]):
                raise ValueError(_ERROR)
            extra.add('reference')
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
               verified_selections=verified_selections, history_read_version=plan.get(_HISTORY_READ_VERSION, 0)) != plan:
        raise ValueError(_ERROR)


def still_current(db, sid, before, plan):
    if db.execute('''SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
                     AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1''', (sid, before)).fetchone():
        return False
    return capture(db, sid, plan['request'], before, policy=plan['policy'],
                   history_read_version=plan.get(_HISTORY_READ_VERSION, 0)) == plan


def _all_found(plan):
    fields = plan.get('fields')
    return (isinstance(fields, list) and bool(fields)
            and all(isinstance(row, dict) and row.get('state') == 'found' for row in fields))


def _json_delivery(plan):
    return (isinstance(plan, dict) and plan.get('policy') in (JSON_POLICY, *JSON_UPDATE_POLICIES, *_REISSUE_POLICIES)
            and parse_json(plan.get('opening', plan.get('request'))) is not None)


def downloadable(plan):
    return _json_delivery(plan) and _all_found(plan)


def downloadable_partial_json(plan):
    if not _json_delivery(plan):
        return False
    fields = plan.get('fields')
    return (isinstance(fields, list) and not _all_found(plan)
            and any(isinstance(row, dict) and row.get('state') == 'found' for row in fields))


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


def download_partial_json(store, sid, answer_id):
    return _download(store, sid, answer_id, JSON_POLICY, downloadable_partial_json, output, 'JSON',
                     unavailable='這則答覆沒有可下載的待確認交接。')


def download_historical_json(store, sid, answer_id):
    return _download(store, sid, answer_id, JSON_POLICY, downloadable, output, 'JSON', historical=True)


def download_csv(store, sid, answer_id):
    return _download(store, sid, answer_id, SUMMARY_POLICY, downloadable_csv, _csv_text, 'CSV')


def download_historical_csv(store, sid, answer_id):
    return _download(store, sid, answer_id, SUMMARY_POLICY, downloadable_csv, _csv_text, 'CSV', historical=True)


def _download(store, sid, answer_id, read_policy, allowed, render, extension, *, historical=False, unavailable=None):
    from . import confirmed_answer_read as lookup
    from .chat_history import assert_active, session_id

    sid = session_id(sid)
    unavailable = unavailable or f'請先完成這份交接的所有待確認欄位，再下載 {extension}。'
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
                return scoped_handoff_table.download_csv(db, sid, answer_id, context, historical=historical)
        if not isinstance(context, dict) or context.get('response_mode') != lookup.MODE:
            raise ValueError(unavailable)
        plan = local_answer_receipts.checked_row(db, answer_id, context, lookup.MODE, lookup.FIELD,
                                                 lookup.validate, validate_origin=lookup.validate_origin)['plan']
        if historical and extension == 'CSV':
            from . import paired_handoff_export

            if plan.get('policy') in paired_handoff_export.POLICIES:
                return paired_handoff_export.csv_text(plan)
        if not allowed(plan):
            raise ValueError(unavailable)
        content = render(plan)
        if historical:
            return content
        current = capture(db, sid, plan.get('opening', plan['request']), 2**63 - 1, policy=read_policy)
        if (current is None or _all_found(current) != _all_found(plan) or render(current) != content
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
    if plan['policy'] in (FOLLOWUP_POLICY, SINGLE_REPLY_POLICY):
        detail += f'\n承接答覆 #{plan["anchor"]["answer"]}'
    if plan['policy'] == NAMED_REVISION_POLICY:
        reference = plan['reference']
        label = '答覆' if reference['kind'] == 'answer' else '紀錄'
        detail += f'\n核對原欄位{label} #{reference["message_id"]}'
    if plan['source'] is not None:
        detail += f'\n{_STATE_LABELS[plan["state"]]} · 訊息 #{plan["source"]}'
    if calendar := plan.get('calendar_basis'):
        detail += ' · ' + schedule_updates.calendar_detail(calendar)
    return detail
