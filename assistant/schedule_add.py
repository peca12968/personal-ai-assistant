"""Bind an added occurrence to the exact confirmed preview in the current chat."""
import re

from . import date_tools, schedule_intent, schedule_versions

POLICY = 'chat_schedule_add_confirmation_v1'
REVISED = 'chat_schedule_add_preview_v1'
_ERROR = '加場定案與已核對的預覽或來源不符。'
_COMMIT = re.compile(r'採用加場預覽 #([1-9][0-9]{0,18})[。.]?')
_REVISE = re.compile(r'加場改到[ \t]*([0-9]{4}-[0-9]{2}-[0-9]{2})[，,][ \t]*時間照舊[。.]?')


def parse(text):
    if not isinstance(text, str):
        return None
    if match := _COMMIT.fullmatch(text):
        mid = int(match[1])
        return (POLICY, mid) if mid < 2**63 else None
    if match := _REVISE.fullmatch(text):
        return REVISED, match[1]
    return None


def draft(plan, mid):
    if plan['operation'] == '加場':
        return f'採用加場預覽 #{mid}。' if mid and schedule_intent._slots(plan) else None
    return schedule_intent.confirmation(plan)


def _previous(db, sid, uid):
    while (row := db.execute('SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1',
                            (sid, uid)).fetchone()):
        mid = row[0]
        checked = schedule_versions._checked(db, sid, mid)
        if checked is None or checked[1].get('policy')!=POLICY or checked[1]['state'] not in ('missing','stale'):
            return mid
        # A rejected confirmation leaves the most recent valid preview available.
        uid = checked[0]
    return None


def _preview(db, sid, mid, *, revising=False):
    checked = schedule_versions._checked(db, sid, mid) if mid else None
    if not checked:
        return None
    plan = checked[1]
    if revising and plan.get('policy') == REVISED and plan['state'] == 'invalid_date':
        plan = {**plan,'state':'found'}
    if (plan.get('policy') in (schedule_intent.POLICY, REVISED) and plan['operation']=='加場'
            and schedule_intent._slots(plan)):
        return plan
    return None


def _applied(db, sid, mid, uid):
    from .confirmed_answer_read import FIELD

    row = db.execute("""SELECT r.answer_message_id FROM answer_runs r
        JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.status='succeeded' AND r.answer_message_id<? AND CASE WHEN json_valid(c.payload)
            THEN json_extract(c.payload,?)=? AND json_extract(c.payload,?)=?
                AND json_extract(c.payload,?)='confirmed' END
        ORDER BY r.answer_message_id LIMIT 1""",
        (sid, uid, f'$.{FIELD}.plan.policy', POLICY, f'$.{FIELD}.plan.preview', mid,
         f'$.{FIELD}.plan.change.status')).fetchone()
    return row[0] if row else None


def _current(db, sid, candidate, uid):
    root = candidate['original']['answer']
    return schedule_versions.current_slot(db, sid, root, uid) == candidate['latest']


def related(db, sid, root, before):
    from .confirmed_answer_read import FIELD

    checked = schedule_versions._checked(db, sid, root) if root else None
    if checked and checked[1].get('policy')==POLICY and checked[1]['state']=='confirmed':
        return checked[1]['original'], [root]
    if root is None:
        return None, []
    rows = db.execute("""SELECT r.answer_message_id FROM answer_runs r
        JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.status='succeeded' AND r.answer_message_id<? AND CASE WHEN json_valid(c.payload)
            THEN json_extract(c.payload,?)=? AND json_extract(c.payload,?)=?
                AND json_extract(c.payload,?)='confirmed' END ORDER BY r.answer_message_id""",
        (sid,before,f'$.{FIELD}.plan.policy',POLICY,f'$.{FIELD}.plan.original',root,
         f'$.{FIELD}.plan.change.status'))
    return root, [row[0] for row in rows]


def capture(db, sid, uid, text):
    parsed = parse(text)
    if parsed is None:
        return None
    policy, argument = parsed
    previous = _previous(db, sid, uid)
    if policy == REVISED:
        if (plan := _preview(db, sid, previous, revising=True)) is None:
            return {'policy':REVISED,'request':text,'message_id':uid,'state':'no_preview'}
        if not _current(db, sid, plan['candidates'][0], uid):
            return {'policy':REVISED,'request':text,'message_id':uid,'state':'stale'}
        try:
            date = date_tools.parse_date(argument).isoformat()
        except ValueError:
            return {**plan,'policy':REVISED,'request':text,'message_id':uid,'state':'invalid_date',
                    'previous_preview':previous,'compact':False}
        return {**plan,'policy':REVISED,'request':text,'message_id':uid,'compact':False,
                'previous_preview':previous,'new_date':date}
    target = argument
    plan = {'policy':POLICY,'request':text,'message_id':uid,'preview':target,'state':'missing',
            'change':None,'original':None,'applied':None}
    prior = _preview(db,sid,target) if target < uid else None
    if prior is None:
        return plan
    if applied := _applied(db,sid,target,uid):
        return {**plan,'state':'already_applied','applied':applied}
    candidate, = prior['candidates']
    if target != previous or not _current(db,sid,candidate,uid):
        return {**plan,'state':'stale'}
    date, clock = prior['new_date'], prior['new_time']
    return {**plan, 'state':'confirmed', 'original':candidate['original']['answer'],
            'change':{'item':prior['scope']['item'], 'status':'confirmed', 'fields':{'日期':date, '時間':clock}}}


def output(plan):
    state = plan['state']
    if plan['policy']==REVISED:
        if state == 'found':
            return schedule_intent.output(plan)
        if state == 'invalid_date':
            return '請提供有效的加場日期。預覽仍保留已核對的時間。'
    if state in ('missing','no_preview'):
        return '請先在這段對話建立加場預覽，再採用或修改。'
    if state == 'stale':
        return '加場預覽或原定案已變更，請重新核對後再採用。'
    if state == 'already_applied':
        return f'這份預覽已採用。新增場次的定案回答為 #{plan["applied"]}。'
    change = plan['change']
    fields = change['fields']
    return f'已確認新增「{change["item"]}」 · {fields["日期"]} · {fields["時間"]}'


def validate(plan, delivered, text):
    try:
        request = parse(text)
        if (request is None or request[0]!=plan['policy'] or plan['request']!=text
                or type(plan['message_id']) is not int or not 0 < plan['message_id'] < 2**63
                or delivered!=output(plan)):
            raise ValueError(_ERROR)
    except (KeyError,TypeError,IndexError) as error:
        raise ValueError(_ERROR) from error


def validate_origin(db, sid, uid, plan):
    if capture(db, sid, uid, plan['request']) != plan:
        raise ValueError(_ERROR)


def still_current(db, sid, uid, plan):
    return schedule_intent.still_current(db,sid,uid,plan,validator=validate_origin)
