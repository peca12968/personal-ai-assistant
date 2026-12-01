"""Version a confirmed chat schedule using its verified answer number."""
import re

from . import local_answer_receipts, schedule_confirmation, schedule_updates


POLICY = 'chat_schedule_versions_v1'
_ERROR = '改期版本與保存的定案及原話不符。'
_COMMAND = re.compile(
    r'(?:(?P<read>查(?:閱)?|比較)改期定案 #(?P<reference>[1-9][0-9]{0,18})[。.]?'
    r'|修訂改期 #(?P<parent>[1-9][0-9]{0,18})[:：][ \t]*(?P<change>.+))'
)


def parse(request):
    match = _COMMAND.fullmatch(request) if isinstance(request, str) else None
    if match is None:
        return None
    reference = int(match['reference'] or match['parent'])
    if reference >= 2**63 or (match['change'] and not schedule_updates.matches(match['change'])):
        return None
    if match['change']:
        return 'revise', reference, match['change']
    return ('compare' if match['read'] == '比較' else 'history'), reference, None


def _checked(db, sid, answer_id):
    from . import confirmed_answer_read as lookup

    row = db.execute('''SELECT r.user_message_id,
            CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.answer_message_id=? AND r.status='succeeded' LIMIT 2''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, answer_id)).fetchall()
    if len(row) != 1:
        return None
    uid, raw = row[0]
    context = local_answer_receipts.load_context(raw)
    if not isinstance(context, dict) or context.get('response_mode') != lookup.MODE:
        return None
    saved = local_answer_receipts.checked_row(db, answer_id, context, lookup.MODE, lookup.FIELD, lookup.validate)
    return uid, saved['plan']


def _root_snapshot(db, sid, answer_id, checked):
    from . import schedule_add

    if checked is None:
        return None
    uid, plan = checked
    policy = plan.get('policy')
    if policy == schedule_confirmation.POLICY:
        schedule_confirmation.validate_origin(db, sid, uid, plan)
        source = plan['selected']
    elif policy in schedule_updates.POLICIES:
        schedule_updates.validate_origin(db, sid, uid, plan)
        source = uid
    elif policy == schedule_add.POLICY:
        source = uid
    else:
        return None
    change = plan['change']
    if not change or change['status'] != 'confirmed':
        return None
    fields = change['fields']
    time = plan.get('retained_time')
    dates = [fields.get('日期'), source if fields.get('日期') else None]
    if time and time['state'] == 'found':
        times = [time['answer'], time['source']]
    else:
        times = [fields.get('時間'), source if fields.get('時間') else None]
    return {'answer': answer_id, 'message': uid, 'item': change['item'], 'date': dates, 'time': times}


def _replacement(plan, current, uid, body, sent):
    if current['answer'] != plan['target']:
        return {**plan, 'state': 'stale'}
    change = schedule_updates.confirmed_revision(body, sent)
    if change is None:
        return {**plan, 'state': 'invalid'}
    if change['item'] != current['item']:
        return {**plan, 'state': 'different'}
    result = {**current, 'answer': None, 'message': uid}
    for label, key in (('日期', 'date'), ('時間', 'time')):
        if label in change['fields']:
            value = change['fields'][label]
            result[key] = [value, uid if value is not None else None]
    return {**plan, 'state': 'updated', 'result': result}


def _versions(db, sid, root_id, through, first):
    from .confirmed_answer_read import FIELD

    # Scan only affirmative revision receipts for this lineage. Each receipt is checked both
    # against its conversational run and against the preceding verified schedule version.
    rows = db.execute("""SELECT r.answer_message_id,u.id,u.content,u.created_at
        FROM answer_runs r JOIN messages u ON u.id=r.user_message_id
        JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.status='succeeded' AND r.answer_message_id>? AND r.answer_message_id<?
          AND u.content GLOB '修訂改期 #*'
          AND CASE WHEN json_valid(c.payload) THEN
            json_extract(c.payload, '$.' || ? || '.plan.root')=? AND
            json_extract(c.payload, '$.' || ? || '.plan.state')='updated' END
        ORDER BY r.answer_message_id""", (sid, root_id, through, FIELD, root_id, FIELD))
    versions = {root_id: first}
    latest = first
    for answer_id, uid, request, sent in rows:
        parsed = parse(request)
        if parsed is None or parsed[0] != 'revise' or not latest['answer'] < uid < answer_id:
            raise ValueError(_ERROR)
        _, target, body = parsed
        checked = _checked(db, sid, answer_id)
        expected = _replacement(_plan(request, uid, target, root_id, latest, latest, 'stale'), latest, uid, body, sent)
        if checked != (uid, expected) or expected['state'] != 'updated':
            raise ValueError(_ERROR)
        latest = {**expected['result'], 'answer': answer_id}
        versions[answer_id] = latest
    return versions, latest


def _plan(request, uid, target, root, reference, current, state):
    return {'policy': POLICY, 'request': request, 'message_id': uid, 'target': target, 'root': root,
            'reference': reference, 'current': current, 'state': state, 'result': None}


def capture(db, sid, uid, request):
    parsed = parse(request)
    row = db.execute("SELECT content,created_at FROM messages WHERE id=? AND session_id=? AND role='user'",
                     (uid, sid)).fetchone()
    if parsed is None or row is None or row[0] != request:
        return None
    operation, target, body = parsed
    missing = _plan(request, uid, target, None, None, None, 'missing')
    if target >= uid or (checked := _checked(db, sid, target)) is None:
        return missing
    saved = checked[1]
    root_id = target
    if saved.get('policy') == POLICY and saved['state'] == 'updated':
        root_id = saved['root']
        checked = _checked(db, sid, root_id)
    root = _root_snapshot(db, sid, root_id, checked)
    if root is None:
        return missing
    cutoff = target + 1 if operation == 'history' else uid
    versions, latest = _versions(db, sid, root_id, cutoff, root)
    if (reference := versions.get(target)) is None:
        return missing
    plan = _plan(request, uid, target, root_id, reference, latest, operation)
    if operation == 'revise':
        return _replacement(plan, latest, uid, body, row[1])
    return plan


def confirmed_roots(db, sid, item, through):
    from .confirmed_answer_read import FIELD
    from .schedule_add import POLICY as ADD_POLICY

    return db.execute('''SELECT r.answer_message_id
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.status='succeeded' AND r.answer_message_id<?
          AND CASE WHEN json_valid(c.payload) THEN
            json_extract(c.payload, '$.' || ? || '.plan.change.item')=? AND
            json_extract(c.payload, '$.' || ? || '.plan.change.status')='confirmed' AND
            json_extract(c.payload, '$.' || ? || '.plan.policy') IN (?,?,?,?) END
        ORDER BY r.answer_message_id''',
        (sid, through, FIELD, item, FIELD, FIELD, *schedule_updates.POLICIES, schedule_confirmation.POLICY, ADD_POLICY))


def confirmed_slots(db, sid, item, through):
    for (answer_id,) in confirmed_roots(db, sid, item, through):
        first = _root_snapshot(db, sid, answer_id, _checked(db, sid, answer_id))
        if first is None:
            raise ValueError(_ERROR)
        versions, _ = _versions(db, sid, answer_id, through, first)
        yield list(versions.values())


def current_slot(db, sid, root_id, through):
    first = _root_snapshot(db, sid, root_id, _checked(db, sid, root_id))
    if first is not None:
        _, latest = _versions(db, sid, root_id, through, first)
        return latest
    return None


def slot_text(snapshot):
    date, clock = snapshot['date'][0], snapshot['time'][0]
    return f'{date or "日期待確認"} · {clock or "時間待確認"}'


def output(plan):
    state = plan['state']
    if state == 'missing':
        return '在這段對話找不到該編號的已確認改期定案。請核對回答編號。'
    reference, latest = plan['reference'], plan['current']
    if state == 'stale':
        return f'「{latest["item"]}」已有新版，請使用目前定案回答 #{latest["answer"]} 修訂。'
    if state == 'invalid':
        return '請明確確認新日期或時間，並提供有效的日期或時間。'
    if state == 'different':
        return f'該定案的場次是「{reference["item"]}」。請核對場次名稱和回答編號。'
    if state == 'updated':
        return f'已修訂「{reference["item"]}」的改期定案 #{reference["answer"]}\n{slot_text(plan["result"])}'
    if state == 'history':
        return f'「{reference["item"]}」歷史定案 #{reference["answer"]}\n{slot_text(reference)}'
    return (f'「{reference["item"]}」的改期定案\n'
            f'指定回答 #{reference["answer"]} · {slot_text(reference)}\n'
            f'當時最新定案 #{latest["answer"]} · {slot_text(latest)}')


def validate(plan, delivered, request):
    try:
        if (not isinstance(plan, dict) or plan.get('policy') != POLICY or plan['request'] != request
                or type(plan['message_id']) is not int
                or (parsed := parse(request)) is None or plan['target'] != parsed[1]
                or plan['state'] not in ('missing', 'stale', 'different', 'invalid', 'updated', 'history', 'compare')
                or (plan['root'] is not None and (type(plan['root']) is not int or not 0 < plan['root'] <= plan['target']))
                or (plan['state'] == 'updated' and plan['root'] is None)
                or delivered != output(plan)):
            raise ValueError(_ERROR)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(_ERROR) from exc


def validate_origin(db, sid, uid, plan):
    if capture(db, sid, uid, plan['request']) != plan:
        raise ValueError(_ERROR)


def still_current(db, sid, uid, plan):
    newer = db.execute("""SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
        AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1""", (sid, uid)).fetchone()
    return newer is None and capture(db, sid, uid, plan['request']) == plan


def source_detail(plan):
    lines = []
    for label, snapshot in (('指定定案', plan['reference']), ('當時最新定案', plan['current']),
                            ('此次修訂', plan['result'])):
        if snapshot is None or (label == '當時最新定案' and snapshot == plan['reference']):
            continue
        answer = f'回答 #{snapshot["answer"]} · ' if snapshot['answer'] is not None else ''
        lines.append(f'{label} · {answer}原話 #{snapshot["message"]}')
        for field, key in (('日期', 'date'), ('時間', 'time')):
            _, source = snapshot[key]
            if source is not None and source != snapshot['message']:
                lines.append(f'{field}來源 · 訊息 #{source}')
    return '\n'.join(lines)
