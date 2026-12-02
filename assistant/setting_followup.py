"""Resolve a conversational setting lookup against a named user source."""
import re

from . import local_answer_receipts, named_setting_read


MODE = 'local_setting_followup'
FIELD = 'setting_followup'
PARENT_CHANGED = '原先的設定追問已變更，請重新查閱。'
OWNER_QUESTION = '請問你指的是哪一位？'
NAMED_TURN_FOCUS = 'named_setting_turn'
RESOLVED_TURN_FOCUS = 'resolved_setting_turn'
FOCUS_RULES = (NAMED_TURN_FOCUS, RESOLVED_TURN_FOCUS)
_NAME = named_setting_read._NAME
_REPLY_PREFIX = r'(?:我指(?:的)?(?:是)?|這次說的是)?'
_OWNER_REPLY = re.compile(rf'(?!{_REPLY_PREFIX}(?:不是|不要|不查|別查|先別|除了)){_REPLY_PREFIX}(?P<owner>{_NAME})[。！]?')
_FOCUS = re.compile(rf'(?:這一輪|這輪|這次|現在)(?:我)?只(?:查|問)(?P<owner>{_NAME})的助理[。！]?')
_OPENING = re.compile(
    r'(?:那)?[他她](?P<tone>平常(?:的)?(?:說話方式|回覆語氣|聊天口吻)|平常怎麼說話)'
    r'(?:呢|怎麼寫)?[？?]'
    r'|(?:那)?[他她]的(?P<training>開頭方式|訓練起點|訓練起步方案)(?:呢|怎麼寫)?[？?]'
)
_INSTRUCTIONS = re.compile(
    r'有定案就貼原句[，,]缺資料回「未提供」[，,]若不知道指誰就只問我是哪一位[。！]?'
)


def opening(question, *, without_focus=False):
    if not isinstance(question, str) or not 0 < len(question) <= 100:
        return None
    match = _OPENING.match(question)
    if not match:
        return None
    rest = question[match.end():].lstrip()
    if rest and not _INSTRUCTIONS.fullmatch(rest):
        return None
    if without_focus and match['training'] == '開頭方式' and not rest:
        return None
    return ('回覆語氣' if match['tone'] else '訓練起步方案', bool(rest))


def reply_owner(question):
    match = _OWNER_REPLY.fullmatch(question)
    return match['owner'] if match else None


def pending(db, sid, before):
    rows = db.execute('''SELECT m.id,m.role,m.content,
                         CASE WHEN length(CAST(c.payload AS BLOB))<=? AND json_valid(c.payload)
                            THEN CASE WHEN json_extract(c.payload,'$.response_mode') IN (?,?) THEN c.payload END END
                         FROM messages m
                         LEFT JOIN answer_contexts c ON c.message_id=m.id
                         WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 33''',
                      (local_answer_receipts.MAX_JSON_BYTES, MODE, named_setting_read.MODE, sid, before))
    for mid, role, text, raw in rows:
        if role == 'user' and named_setting_read._claims(text):
            continue
        if role != 'assistant' or not raw:
            return None
        context = local_answer_receipts.load_context(raw)
        if not isinstance(context, dict):
            return None
        if context.get('response_mode') == named_setting_read.MODE:
            receipt = context.get(named_setting_read.FIELD)
            if isinstance(receipt, dict) and isinstance(receipt.get('plan'), dict) and 'update' in receipt['plan']:
                local_answer_receipts.checked_row(db, mid, context, named_setting_read.MODE,
                                                 named_setting_read.FIELD, named_setting_read.validate,
                                                 validate_origin=named_setting_read.validate_origin)
                continue
        if text != OWNER_QUESTION or context.get('response_mode') != MODE:
            return None
        # Validate the original question and its conversation boundary before reusing its field.
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate,
                                                    validate_origin=validate_origin)
        return (mid, receipt['plan']) if receipt['plan']['owner'] is None else None
    return None


def _resolved_owner(db, sid, before, user_id, owner):
    row = db.execute('''SELECT m.id,
                         CASE WHEN length(CAST(c.payload AS BLOB))<=? AND json_valid(c.payload)
                            THEN CASE WHEN json_extract(c.payload,'$.response_mode')=? THEN c.payload END END
                        FROM messages m JOIN answer_contexts c ON c.message_id=m.id
                        JOIN answer_runs r ON r.answer_message_id=m.id
                        WHERE m.id=(SELECT id FROM messages WHERE session_id=? AND id<?
                                    ORDER BY id DESC LIMIT 1)
                          AND r.user_message_id=?''',
                     (local_answer_receipts.MAX_JSON_BYTES, MODE, sid, before, user_id)).fetchone()
    if row is None or row[1] is None:
        return False
    context = local_answer_receipts.load_context(row[1])
    receipt = local_answer_receipts.checked_row(db, row[0], context, MODE, FIELD, validate,
                                                validate_origin=validate_origin)
    plan = receipt['plan']
    return plan['parent'] is not None and plan['owner'] == owner


def _focus(db, sid, before, field, *, focus_rule):
    latest = db.execute("""SELECT id,content FROM messages WHERE session_id=? AND role='user' AND id<?
                           ORDER BY id DESC LIMIT 1""", (sid, before)).fetchone()
    if latest is None:
        return None, None
    mid, raw = latest
    text = raw.strip()
    explicit = _FOCUS.fullmatch(text)
    if explicit:
        return explicit['owner'], mid
    if focus_rule in FOCUS_RULES:
        if update := named_setting_read._update(text):
            return update['owner'], mid
        if lookup := named_setting_read._request(text):
            return lookup['owner'], mid
    if (focus_rule == RESOLVED_TURN_FOCUS and (owner := reply_owner(text))
            and _resolved_owner(db, sid, before, mid, owner)):
        return owner, mid
    owners = {who for who, claimed, _, action, _ in named_setting_read._claims(raw)
              if claimed == field and action != 'withdraw'}
    return (next(iter(owners)), mid) if len(owners) == 1 else (None, mid)


def accepts(store, sid, question, before):
    if opening(question, without_focus=True):
        return True
    if store is None or not sid:
        return False
    spec = opening(question)
    if not spec and not reply_owner(question):
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        if spec:
            return _focus(db, sid, before, spec[0], focus_rule=RESOLVED_TURN_FOCUS)[0] is not None
        return pending(db, sid, before) is not None


def capture(db, sid, question, *, before, expected_parent=None, focus_rule=RESOLVED_TURN_FOCUS):
    if spec := opening(question):
        field, missing_literal = spec
        owner, focus = _focus(db, sid, before, field, focus_rule=focus_rule)
        parent = None
    else:
        owner = reply_owner(question)
        source = pending(db, sid, before) if owner else None
        if source is None:
            raise ValueError(PARENT_CHANGED)
        parent, origin = source
        field, missing_literal = origin['field'], origin['missing_literal']
        focus = None
    if expected_parent is not None and parent != expected_parent:
        raise ValueError(PARENT_CHANGED)
    sources = named_setting_read.capture(db, sid, _literal(owner, field, missing_literal),
                                         before=before)['sources'] if owner else []
    plan = {'request': question, 'owner': owner, 'field': field, 'missing_literal': missing_literal,
            'focus': focus, 'parent': parent, 'sources': sources}
    if spec and focus_rule is not None:
        plan['focus_rule'] = focus_rule
    return plan


def _literal(owner, field, missing_literal):
    request = f'逐字查閱{owner}的助理{field}'
    return request + ('。缺資料只回「未提供」。' if missing_literal else '。')


def evaluate(plan):
    fields = {'request', 'owner', 'field', 'missing_literal', 'focus', 'parent', 'sources'}
    if (not isinstance(plan, dict) or set(plan) not in (fields, fields | {'focus_rule'})
            or ('focus_rule' in plan and
                (plan['focus_rule'] not in FOCUS_RULES or plan['parent'] is not None))):
        raise ValueError('設定接續紀錄格式不符。')
    question, owner, field = plan['request'], plan['owner'], plan['field']
    parent, focus, missing_literal = plan['parent'], plan['focus'], plan['missing_literal']
    if (not isinstance(question, str) or field not in ('回覆語氣', '訓練起步方案') or type(missing_literal) is not bool
            or (parent is not None and (type(parent) is not int or parent <= 0))
            or (focus is not None and (type(focus) is not int or focus <= 0))
            or (owner is not None and (not isinstance(owner, str) or not re.fullmatch(_NAME, owner)))):
        raise ValueError('設定接續的欄位、對象或來源不符。')
    if parent is None:
        if opening(question) != (field, missing_literal):
            raise ValueError('設定接續與原問不符。')
    elif focus is not None or owner is None or reply_owner(question) != owner:
        raise ValueError(PARENT_CHANGED)
    if owner is None:
        if plan['sources'] != []:
            raise ValueError('尚未選定對象的查閱不可包含設定值。')
        output = OWNER_QUESTION
    else:
        request = _literal(owner, field, missing_literal)
        output, _ = named_setting_read.evaluate({'request': request, 'sources': plan['sources']})
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('設定接續回答紀錄不符。')
    output, expected = evaluate(receipt.get('plan'))
    if receipt != expected or output != delivered or question != expected['plan']['request']:
        raise ValueError('設定接續回答與當時查閱的原文不符。')
    return receipt


def validate_origin(db, sid, before, plan):
    if capture(db, sid, plan['request'], before=before, expected_parent=plan['parent'],
               focus_rule=plan.get('focus_rule')) != plan:
        raise ValueError('設定接續的原文或對話來源已變更。')


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate, validate_origin=validate_origin)
