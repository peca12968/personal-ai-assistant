"""Complete the literal field targeted by the immediately preceding verified handoff."""

from . import current_chat_field, current_handoff_context, local_answer_receipts


POLICY = 'two_work_handoff_followup_v1'
ERROR = '待補交接或原追問已變更，請重新核對。'
_MAX_FILLS = 2


def reply(request):
    match = current_chat_field.json_reply(request)
    return match if match and match['value'] and match['value'].strip() else None


def _checked_evidence(db, sid, mid, context, remaining, verified):
    from . import confirmed_answer_read as lookup

    if not isinstance(context, dict):
        return None
    key = (POLICY, sid, mid)
    if key in verified:
        return verified[key]
    evidence = context.get(current_handoff_context.CHECK_FIELD)
    if evidence is not None:
        current_handoff_context.validate_saved(db, mid, context, verified_selections=verified)
    elif context.get('response_mode') == lookup.MODE:
        receipt = context.get(lookup.FIELD)
        plan = receipt.get('plan') if isinstance(receipt, dict) else None
        if not isinstance(plan, dict):
            return None
        if plan.get('policy') == current_handoff_context.LOCAL_POLICY:
            def verify(db, sid, uid, plan):
                current_handoff_context.validate_local_origin(db, sid, uid, plan, verified_selections=verified)
        elif plan.get('policy') == POLICY and remaining > 0:
            def verify(db, sid, uid, plan):
                validate_origin(db, sid, uid, plan, remaining=remaining - 1, verified_selections=verified)
        else:
            return None

        plan = local_answer_receipts.checked_row(db, mid, context, lookup.MODE, lookup.FIELD, lookup.validate,
                                                 validate_origin=verify)['plan']
        evidence = plan['scope']
    else:
        return None
    verified[key] = evidence
    return evidence


def saved_evidence(db, sid, answer_id, *, verified_selections=None):
    row = db.execute('''SELECT CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                        FROM answer_contexts c JOIN messages m ON m.id=c.message_id
                        WHERE m.id=? AND m.session_id=? AND m.role='assistant' ''',
                     (local_answer_receipts.MAX_JSON_BYTES, answer_id, sid)).fetchone()
    if row is None:
        return None
    verified = {} if verified_selections is None else verified_selections
    return _checked_evidence(db, sid, answer_id, local_answer_receipts.load_context(row[0]), _MAX_FILLS, verified)


def _verified_export_user(db, sid, mid, context, verified):
    from . import confirmed_answer_read as lookup
    from . import paired_handoff_export

    key = ('handoff_csv_user', sid, mid)
    if key not in verified:
        def check_source(db, sid, uid, plan):
            paired_handoff_export.validate_origin(db, sid, uid, plan, verified_selections=verified)
            verified[key] = uid

        local_answer_receipts.checked_row(db, mid, context, lookup.MODE, lookup.FIELD, lookup.validate,
                                         validate_origin=check_source)
    return verified[key]


def _verified_help_user(db, sid, mid, context, verified):
    from . import web_capabilities as help_text

    if context.get('response_mode') != help_text.MODE:
        return None
    receipt = context.get(help_text.FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if (not isinstance(plan, dict) or type(plan.get('version')) is not int or plan['version'] < 14
            or help_text.requested_topic(plan.get('request'), version=plan['version']) not in help_text.HANDOFF_HELP_TOPICS):
        return None
    key = ('handoff_help_user', sid, mid)
    if key not in verified:
        def bind_user(db, sid, uid, plan):
            verified[key] = uid

        local_answer_receipts.checked_row(db, mid, context, help_text.MODE, help_text.FIELD, help_text.validate,
                                         validate_origin=bind_user)
    return verified[key]


def saved_read(db, sid, user_id, request, before, verified):
    """A confirmed handoff operation is read-only for independent formal field lookups."""
    from . import confirmed_answer_read as lookup
    from . import paired_handoff_export, web_capabilities

    help_question = web_capabilities.requested_topic(request) in web_capabilities.HANDOFF_HELP_TOPICS
    if not (help_question or current_handoff_context.requested_fields(request)
            or reply(request) or paired_handoff_export.source(request)):
        return False
    row = db.execute('''SELECT r.answer_message_id,
                            CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
                        WHERE r.session_id=? AND r.user_message_id=? AND r.status='succeeded'
                          AND r.answer_message_id>? AND r.answer_message_id<?
                          AND (json_type(r.context_json,?)='object' OR json_extract(r.context_json,?) IN (?,?,?,?)
                               OR (? AND json_extract(r.context_json,'$.response_mode')=?))
                        ORDER BY r.answer_message_id DESC LIMIT 1''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, user_id, user_id, before,
                      f'$.{current_handoff_context.CHECK_FIELD}', f'$.{lookup.FIELD}.policy', POLICY,
                      current_handoff_context.LOCAL_POLICY, *paired_handoff_export.POLICIES,
                      help_question, web_capabilities.MODE)).fetchone()
    if row is None:
        return False
    mid, raw = row
    context = local_answer_receipts.load_context(raw)
    if not isinstance(context, dict) or context.get('current_request') != request:
        raise ValueError(ERROR)
    if help_question:
        return _verified_help_user(db, sid, mid, context, verified) == user_id
    if paired_handoff_export.source(request):
        if _verified_export_user(db, sid, mid, context, verified) != user_id:
            raise ValueError(ERROR)
    elif _checked_evidence(db, sid, mid, context, _MAX_FILLS, verified) is None:
        raise ValueError(ERROR)
    return True


def pending(db, sid, before=2**63 - 1, *, remaining=_MAX_FILLS, verified_selections=None):
    from . import confirmed_answer_read as lookup
    from . import paired_handoff_export

    if remaining < 0:
        return None
    verified = {} if verified_selections is None else verified_selections
    while True:
        row = db.execute('''SELECT m.id,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                            FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id AND m.role='assistant'
                            WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 1''',
                         (local_answer_receipts.MAX_JSON_BYTES, sid, before)).fetchone()
        if row is None or row[1] is None:
            return None
        mid, raw = row
        context = local_answer_receipts.load_context(raw)
        evidence = _checked_evidence(db, sid, mid, context, remaining, verified)
        if evidence is not None:
            target = current_handoff_context.pending_work(evidence)
            return (mid, evidence, target) if target is not None else None
        if not isinstance(context, dict):
            return None
        user_id = _verified_help_user(db, sid, mid, context, verified)
        if user_id is None:
            if context.get('response_mode') != lookup.MODE:
                return None
            receipt = context.get(lookup.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            if not isinstance(plan, dict) or plan.get('policy') != paired_handoff_export.PARTIAL_POLICY:
                return None
            user_id = _verified_export_user(db, sid, mid, context, verified)
        previous = db.execute('SELECT max(id) FROM messages WHERE session_id=? AND id<?', (sid, mid)).fetchone()
        # Skip a read-only question and answer only when no other message intervened.
        if previous[0] != user_id:
            return None
        before = user_id


def capture(db, sid, request, before, *, remaining=_MAX_FILLS, verified_selections=None):
    match = reply(request)
    if not match or (parent := pending(db, sid, before, remaining=remaining, verified_selections=verified_selections)) is None:
        return None
    mid, evidence, target = parent
    field = evidence['欄位']
    if match['field'] not in (None, field):
        raise ValueError(f'上一則只在等「{target}」的「{field}」，請回覆這個欄位。')
    scope = {'欄位': field, '工作': [
        {**row, '狀態': '本次補答', '值': match['value'], '原話': request, '訊息': before}
        if row['名稱'] == target else row for row in evidence['工作']]}
    return {'policy': POLICY, 'request': request, 'anchor': {'answer': mid}, 'selected': target, 'scope': scope}


def output(plan):
    return current_handoff_context.render(plan['scope'])


def validate(plan, answer, request):
    try:
        match = reply(request)
        scope = plan['scope']
        selected = next(row for row in scope['工作'] if row['名稱'] == plan['selected'])
        parent = plan['anchor']['answer']
        if (set(plan) != {'policy', 'request', 'anchor', 'selected', 'scope'}
                or plan['policy'] != POLICY or plan['request'] != request or not match
                or match['field'] not in (None, scope['欄位'])
                or type(parent) is not int or not 0 < parent < selected['訊息']
                or selected['值'] != match['value'] or selected['原話'] != request or selected['狀態'] != '本次補答'
                or output(plan) != answer):
            raise ValueError(ERROR)
    except (AttributeError, KeyError, TypeError, StopIteration):
        raise ValueError(ERROR) from None


def validate_origin(db, sid, before, plan, *, remaining=_MAX_FILLS, verified_selections=None):
    if capture(db, sid, plan['request'], before, remaining=remaining, verified_selections=verified_selections) != plan:
        raise ValueError(ERROR)


def still_current(db, sid, before, plan):
    later = db.execute('SELECT 1 FROM messages WHERE session_id=? AND role=\'user\' AND id>? LIMIT 1',
                       (sid, before)).fetchone()
    return later is None and capture(db, sid, plan['request'], before) == plan


def source_detail(plan):
    lines = [f'承接答覆 #{plan["anchor"]["answer"]}']
    lines.extend(current_handoff_context.source_lines(plan['scope']))
    return '\n'.join(lines)
