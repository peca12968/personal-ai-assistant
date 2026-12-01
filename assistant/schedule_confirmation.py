"""Bind a follow-up confirmation to verified schedule proposals in this chat."""
import re

from . import local_answer_receipts, schedule_updates


POLICY = 'chat_schedule_confirmation_v1'
_ERROR = '改期確認與保存的提案或候選不符。'
_REQUEST = re.compile(
    r'(?:就照這個改期|確認這個改期|我確認「(?P<item>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48})」的改期提案'
    r'|採用改期訊息 #(?P<selected>[1-9][0-9]{0,18}))[。.]?'
)
_MAX_OFFERS = 6
_MAX_PAIRS = 24


def parse(text):
    match = _REQUEST.fullmatch(text) if isinstance(text, str) else None
    if match and (match['item'] is None or match['item'].strip()):
        if match['selected'] is None or int(match['selected']) < 2**63:
            return match
    return None


def _checked_reply(db, sid, uid, mid):
    from . import confirmed_answer_read

    row = db.execute('''SELECT c.payload FROM answer_contexts c JOIN answer_runs r ON r.answer_message_id=c.message_id
                        WHERE c.message_id=? AND r.session_id=? AND r.user_message_id=?''', (mid, sid, uid)).fetchone()
    if row is None:
        return None
    try:
        context = local_answer_receipts.load_context(row[0])
        if isinstance(context, dict) and context.get('response_mode') == confirmed_answer_read.MODE:
            return local_answer_receipts.checked_row(db, mid, context, confirmed_answer_read.MODE,
                                                     confirmed_answer_read.FIELD, confirmed_answer_read.validate)['plan']
    except ValueError:
        pass
    return None


def _proposal_set(db, sid, anchor):
    from . import current_chat_field

    rows = list(db.execute('''SELECT id,role FROM messages WHERE session_id=? AND id<=?
                        ORDER BY id DESC LIMIT ?''', (sid, anchor, 2 * _MAX_PAIRS)))
    if not rows or rows[0][0] != anchor:
        return [], None
    item, offers = None, []
    for answer, user in zip(rows[::2], rows[1::2]):
        if answer[1] != 'assistant' or user[1] != 'user':
            break
        saved = _checked_reply(db, sid, user[0], answer[0])
        if not saved:
            break
        policy = saved.get('policy')
        if item is not None and policy in current_chat_field.POLICIES:
            continue
        if policy not in schedule_updates.POLICIES or saved['change']['status'] != 'proposed':
            break
        try:
            schedule_updates.validate_origin(db, sid, user[0], saved)
        except ValueError:
            return [], None
        item = item or saved['change']['item']
        if saved['change']['item'] == item:
            offers.append({'id': user[0], 'answer': answer[0], 'request': saved['request'], 'created_at': saved['created_at']})
            if len(offers) > _MAX_OFFERS:
                return [], item
    else:
        if len(rows) == 2 * _MAX_PAIRS:
            return [], item
    return offers, item


def capture(db, sid, uid, request, *, include_retained=True):
    choice = parse(request)
    source = db.execute("SELECT content FROM messages WHERE id=? AND session_id=? AND role='user'",
                        (uid, sid)).fetchone()
    if choice is None or source is None or source[0] != request:
        return None
    plan = {'policy': POLICY, 'request': request, 'message_id': uid, 'anchor': None, 'item': choice['item'],
            'offers': [], 'selected': None, 'change': None, 'retained_time': None}
    rows = list(db.execute('''SELECT id,role FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 2''',
                           (sid, uid)))
    if len(rows) != 2 or rows[0][1] != 'assistant' or rows[1][1] != 'user':
        return plan
    anchor, previous_user = rows[0][0], rows[1][0]
    previous = _checked_reply(db, sid, previous_user, anchor)
    if previous and previous.get('policy') == POLICY and previous['selected'] is None and previous['offers']:
        # Recheck the original adjacent proposal group instead of following a chain of choices.
        anchor = previous['anchor']
        offers, item = _proposal_set(db, sid, anchor)
        if offers != previous['offers'] or item != previous['item']:
            return plan
    elif choice['selected'] is None:
        offers, item = _proposal_set(db, sid, anchor)
    else:
        return plan
    if not offers or choice['item'] not in (None, item):
        return plan
    plan.update(anchor=anchor, item=item, offers=offers)
    selected = int(choice['selected']) if choice['selected'] else offers[0]['id'] if len(offers) == 1 else None
    if offer := next((offer for offer in offers if offer['id'] == selected), None):
        change = schedule_updates.approve_proposal(offer['request'], offer['created_at'])
        plan.update(selected=selected, change=change)
        if include_retained:
            plan['retained_time'] = schedule_updates.retained_time(db, sid, uid, change)
    return plan


def output(plan):
    if plan['change']:
        return schedule_updates.output(plan)
    if not plan['offers']:
        return '請先在這段對話提供一份有效的改期提案，並寫出要改期的場次。'
    lines = [f'請確認「{plan["item"]}」要採用哪一份改期提案。']
    for offer in plan['offers']:
        lines.append(f'訊息 #{offer["id"]} · {offer["request"]}')
    lines.append('請回覆「採用改期訊息 #編號」。')
    return '\n'.join(lines)


def validate(plan, delivered, request):
    keys = {'policy', 'request', 'message_id', 'anchor', 'item', 'offers', 'selected', 'change', 'retained_time'}
    if (not isinstance(plan, dict) or set(plan) != keys or plan['policy'] != POLICY or plan['request'] != request
            or parse(request) is None or type(plan['message_id']) is not int or not 0 < plan['message_id'] < 2**63
            or not isinstance(plan['offers'], list) or len(plan['offers']) > _MAX_OFFERS):
        raise ValueError(_ERROR)
    offers = {}
    for offer in plan['offers']:
        if (not isinstance(offer, dict) or set(offer) != {'id', 'answer', 'request', 'created_at'}
                or any(type(offer[key]) is not int for key in ('id', 'answer'))
                or not 0 < offer['id'] < offer['answer'] < plan['message_id'] or offer['id'] in offers
                or not isinstance(offer['created_at'], str)
                or not (change := schedule_updates.approve_proposal(offer['request'], offer['created_at']))
                or change['item'] != plan['item']):
            raise ValueError(_ERROR)
        offers[offer['id']] = change
    if (list(offers) != sorted(offers, reverse=True)
            or (bool(offers) and plan['anchor'] != plan['offers'][0]['answer'])
            or (not offers and plan['anchor'] is not None)):
        raise ValueError(_ERROR)
    selected = plan['selected']
    if selected is not None and (type(selected) is not int or selected not in offers):
        raise ValueError(_ERROR)
    if plan['change'] != offers.get(selected):
        raise ValueError(_ERROR)
    if plan['change']:
        schedule_updates.validate_retained_time(plan['change'], plan['retained_time'])
    elif plan['retained_time'] is not None:
        raise ValueError(_ERROR)
    if delivered != output(plan):
        raise ValueError(_ERROR)


def validate_origin(db, sid, uid, plan):
    if capture(db, sid, uid, plan['request']) != plan:
        raise ValueError(_ERROR)


def still_current(db, sid, uid, plan):
    newer = db.execute('''SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
                          AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1''', (sid, uid)).fetchone()
    return newer is None and capture(db, sid, uid, plan['request']) == plan


def saved_projection(db, sid, uid, request):
    row = db.execute('''SELECT answer_message_id FROM answer_runs WHERE session_id=? AND user_message_id=?
                        AND status='succeeded' LIMIT 2''', (sid, uid)).fetchall()
    if len(row) != 1:
        return None
    plan = _checked_reply(db, sid, uid, row[0][0])
    if not plan or plan.get('policy') != POLICY or plan['request'] != request:
        return None
    if capture(db, sid, uid, request, include_retained=False) != {**plan, 'retained_time': None}:
        return None
    return plan


def source_detail(plan):
    detail = f'確認原話 · 訊息 #{plan["message_id"]}'
    if plan['selected'] is not None:
        detail += f'\n採用提案 · 訊息 #{plan["selected"]}'
        if calendar := plan['change']['calendar_basis']:
            detail += '\n' + schedule_updates.calendar_detail(calendar)
    return detail
