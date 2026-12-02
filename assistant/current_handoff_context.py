"""Recover verified current fields from two explicitly named handoffs."""
import re

from . import current_chat_field, topic_window
from .acceptance import strict_json


FIELD = '現行交接證據'
CHECK_FIELD = '現行交付核對'
METHOD = 'current_handoff_reconciliation_v1'
LOCAL_POLICY = 'current_two_work_handoff_v1'
LOCAL_HISTORY_VERSION = 3
ERROR = '現行交接證據或正式來源已變更，請重新核對。'
UNVERIFIED = '這兩件工作的欄位缺少可核對的正式原話。請在這段對話補上正式值、撤回或待確認紀錄。'
GUIDANCE = ('各工作只採用自己已核對的現行欄位和原話。撤回或尚未定案的欄位填 null，'
            '只對該工作及欄位提出可回答的問句。已核對的字面和使用者指定的欄序、鍵名都要保留。')
_REQUEST = re.compile(
    r'(?:(?:交班|交接)前[，,]?[ \t]*)?(?:(?:請|麻煩)[ \t]*)?(?:(?:幫我|替我)[ \t]*)?'
    rf'(?:核對|查核|查閱|確認)「(?P<first>{current_chat_field._ITEM})」(?:和|與|及|、)'
    rf'「(?P<second>{current_chat_field._ITEM})」的(?:目前(?:生效)?的|現行的)?'
    rf'(?P<field>「{current_chat_field._FIELD}」|{current_chat_field._FIELD})[。.]\s*'
    r'(?:(?:按|照|按照)(?:這個|上述|所列)(?:順序|次序)[，,]?[ \t]*)?(?:請)?'
    r'(?:給|回|輸出)(?:我)?(?:一行|單行)[ \t]*JSON[，,][ \t]*'
    r'(?:工作名稱當欄名|用工作名稱當鍵名)[，,][ \t]*另加「追問」[。.]\s*'
    r'(?:沒定案的欄填|待確認欄填)[ \t]*null[，,][ \t]*只問(?:還缺的那件|缺少的工作與欄位)[。.]?', re.I)
_STATES = {'found': '已核對', 'withdrawn': '已撤回', 'undecided': '待確認'}


def requested_fields(request):
    if not isinstance(request, str) or len(request) > 360:
        return None
    match = _REQUEST.fullmatch(request)
    if match is None:
        return None
    names = (match['first'], match['second'])
    if names[0] == names[1] or any(not name.strip() or name == '追問' for name in names):
        return None
    return names, match['field'].strip('「」')


def capture_evidence(db, sid, before, context, *, history_version=current_chat_field.HISTORY_READ_VERSION,
                     verified_selections=None):
    choice = requested_fields(context.get('current_request'))
    if (choice is None or context.get('context_scope') or context.get('image_inputs')
            or context.get('documents', {}).get('excerpts')):
        return None
    names, field = choice
    rows, used = current_chat_field.named_field_evidence(
        db, sid, names, field, before, since=context.get(topic_window.FIELD, 0),
        history_version=history_version, verified_selections=verified_selections)
    if any(row['state'] not in _STATES for row in rows):
        return None
    evidence = {'欄位': field, '工作': [
        {'名稱': name, '狀態': _STATES[row['state']], '值': row['answer'],
         '原話': row['quote'], '訊息': row['source']} for name, row in zip(names, rows, strict=True)]}
    if used >= 3:
        evidence['history_read_version'] = used
    return evidence


def sources_visible(context, evidence):
    visible = {row['message_id']: row['content'] for section in ('recent_conversation', 'earlier_user_excerpts')
               for row in context.get(section, ()) if row.get('role') == 'user' and not row.get('truncated')}
    return all(row['原話'] in visible.get(row['訊息'], '') for row in evidence['工作'])


def pending_work(evidence):
    return next((row['名稱'] for row in evidence['工作'] if row['值'] is None), None)


def _values_and_question(evidence):
    values = {row['名稱']: row['值'] for row in evidence['工作']}
    missing = pending_work(evidence)
    question = f'「{missing}」的「{evidence["欄位"]}」目前要用哪個值？' if missing is not None else None
    return {**values, '追問': question}


def render(evidence):
    return current_chat_field.single_line_json(_values_and_question(evidence))


def source_lines(evidence):
    return [f'「{row["名稱"]}」的「{evidence["欄位"]}」 · {row["狀態"]} · 訊息 #{row["訊息"]}'
            for row in evidence['工作']]


def capture_local(db, sid, request, before, *, verified_selections=None):
    evidence = capture_evidence(db, sid, before, {'current_request': request},
                                history_version=LOCAL_HISTORY_VERSION, verified_selections=verified_selections)
    if evidence is None:
        return None
    return {'policy': LOCAL_POLICY, 'request': request, 'scope': evidence}


def validate_local(plan, answer, request):
    choice = requested_fields(request)
    scope = plan.get('scope')
    if (choice is None or set(plan) != {'policy', 'request', 'scope'} or plan['policy'] != LOCAL_POLICY
            or plan['request'] != request or not isinstance(scope, dict)
            or set(scope) not in ({'欄位', '工作'}, {'欄位', '工作', 'history_read_version'})
            or ('history_read_version' in scope and (type(scope['history_read_version']) is not int
                                                     or scope['history_read_version'] != LOCAL_HISTORY_VERSION))
            or scope['欄位'] != choice[1] or not isinstance(scope['工作'], list) or len(scope['工作']) != 2):
        raise ValueError(ERROR)
    for name, row in zip(choice[0], scope['工作'], strict=True):
        if (not isinstance(row, dict) or set(row) != {'名稱', '狀態', '值', '原話', '訊息'} or row['名稱'] != name
                or not isinstance(row['原話'], str) or not row['原話'].strip()
                or type(row['訊息']) is not int or not 0 < row['訊息'] < 2**63):
            raise ValueError(ERROR)
        if row['狀態'] == '已核對':
            if not isinstance(row['值'], str) or not row['值'].strip():
                raise ValueError(ERROR)
        elif row['狀態'] not in ('已撤回', '待確認') or row['值'] is not None:
            raise ValueError(ERROR)
    if render(scope) != answer:
        raise ValueError(ERROR)


def validate_local_origin(db, sid, before, plan, *, verified_selections=None):
    if capture_local(db, sid, plan['request'], before, verified_selections=verified_selections) != plan:
        raise ValueError(ERROR)


def local_still_current(db, sid, before, plan):
    later = db.execute('SELECT 1 FROM messages WHERE session_id=? AND role=\'user\' AND id>? LIMIT 1',
                       (sid, before)).fetchone()
    return later is None and capture_local(db, sid, plan['request'], before) == plan


def reconcile(context, raw):
    evidence = context.get(CHECK_FIELD)
    if evidence is None:
        return raw
    expected = _values_and_question(evidence)
    missing = pending_work(evidence)
    try:
        parsed = strict_json(raw) if len(raw.splitlines()) == 1 else None
    except (ValueError, RecursionError):
        parsed = None
    if (isinstance(parsed, dict) and list(parsed) == list(expected)
            and all(parsed[key] == value for key, value in expected.items() if key != '追問')):
        asked = parsed['追問']
        if missing is None and asked in (None, '', []):
            return raw
        if missing is not None and isinstance(asked, str):
            label = re.escape(evidence['欄位'])
            target = rf'「{re.escape(missing)}」的(?:「{label}」|{label})'
            if re.fullmatch(target + r'(?:目前|現在)?(?:要|該)(?:用哪個值|填哪裡|填什麼|採用哪一筆)[？?]', asked):
                return raw
    return current_chat_field.single_line_json(expected)


def validate_delivery(context, answer, delivery, origin):
    if CHECK_FIELD not in context or origin != 'model':
        raise ValueError(ERROR)
    if delivery is not None and delivery['method'] != METHOD:
        raise ValueError(ERROR)
    raw = delivery['raw_answer'] if delivery else answer
    try:
        verified = reconcile(context, raw)
    except (AttributeError, KeyError, TypeError):
        raise ValueError(ERROR) from None
    if verified != answer:
        raise ValueError(ERROR)


def validate_origin(db, sid, before, context, *, verified_selections=None):
    saved = context.get(CHECK_FIELD, context.get(FIELD))
    if not isinstance(saved, dict):
        raise ValueError(ERROR)
    version = saved.get('history_read_version', 2)
    if type(version) is not int or version not in (2, 3):
        raise ValueError(ERROR)
    evidence = capture_evidence(db, sid, before, context, history_version=version, verified_selections=verified_selections)
    if (evidence is None or any(context[key] != evidence for key in (FIELD, CHECK_FIELD) if key in context)
            or (FIELD in context and sources_visible(context, evidence))):
        raise ValueError(ERROR)


def validate_saved(db, mid, context, *, verified_selections=None):
    from .local_answer_receipts import load_context

    rows = db.execute('''SELECT m.session_id,u.id,u.content,r.status,r.context_json,m.content FROM answer_runs r
                         JOIN messages m ON m.id=r.answer_message_id JOIN messages u ON u.id=r.user_message_id
                         WHERE m.id=? AND m.role='assistant' AND u.role='user'
                           AND m.session_id=u.session_id AND m.session_id=r.session_id LIMIT 2''', (mid,)).fetchall()
    if len(rows) != 1:
        raise ValueError(ERROR)
    sid, uid, question, state, raw, answer = rows[0]
    initial = load_context(raw)
    if (state != 'succeeded' or uid >= mid or question != context.get('current_request')
            or not isinstance(initial, dict)
            or any(initial.get(key) != context.get(key) for key in (FIELD, CHECK_FIELD))):
        raise ValueError(ERROR)
    validate_origin(db, sid, uid, context, verified_selections=verified_selections)
    if CHECK_FIELD in context:
        validate_delivery(context, answer, None, context.get('answer_origin'))
