"""Resolve current slots from verified same-chat schedule lineages."""
import json
import re

from . import schedule_versions


POLICY = 'chat_schedule_lookup_v1'
_ERROR = '行程查閱與保存的定案來源不符。'
_TITLE = r'(?:「(?P<title>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48})」|(?P<bare>[\u3400-\u9fffA-Za-z0-9_-]{2,32}?))'
_DAY = r'[0-9]{4}-[0-9]{2}-[0-9]{2}'
_TIME = r'(?:[01][0-9]|2[0-3]):[0-5][0-9]'
_POSITION = rf'(?P<date>{_DAY})(?:[ \t]+(?P<time>{_TIME}))?'
_OCCURRENCE = r'(?:的)?[ \t]*(?:那|這)(?:場|筆|次)'
_WHEN = r'幾點|哪一天|哪天|什麼時候|何時|哪個時段'
_REQUEST = re.compile(
    rf'(?:請問[，,]?[ \t]*)?{_TITLE}'
    rf'(?:[ \t]*(?P<original>原定)?[ \t]*{_POSITION}[ \t]*{_OCCURRENCE})?[ \t]*'
    rf'(?:目前|現在)(?P<verb>定在|改到|安排在|排在|排)?(?:是)?(?P<field>{_WHEN})[？?]'
)
_CHOICE = re.compile(
    rf'(?:是)?[ \t]*(?:(?:{_POSITION}|(?P<clock_only>{_TIME}))(?:[ \t]*{_OCCURRENCE})?'
    rf'|(?:定案[ \t]*)?#(?P<id>[1-9][0-9]{{0,18}}))[。.]?'
)
_SHOWN = 8


def _request(text):
    match = _REQUEST.fullmatch(text) if isinstance(text, str) else None
    return match if match and (match['title'] or match['bare']).strip() else None


def accepts(store, sid, request, before):
    match = _request(request)
    if match is None:
        return False
    if match['title'] or match['date'] or match['verb']:
        return True
    if store is None or sid is None:
        return False
    with store.connect() as db:
        return schedule_versions.confirmed_roots(db, sid, match['bare'], before).fetchone() is not None


def parse(request):
    match = _request(request)
    if match is None:
        return None
    item = match['title'] or match['bare']
    field = {'幾點': 'time', '哪一天': 'date', '哪天': 'date'}.get(match['field'], 'both')
    return {'item': item, 'date': match['date'], 'time': match['time'], 'original': bool(match['original']), 'field': field}


def _coordinate(slot):
    return [slot['date'][0], slot['time'][0]]


def _matching(slots, date, clock):
    return any((date is None or date == slot[0]) and (clock is None or clock == slot[1]) for slot in slots)


def _state(candidates):
    return 'choose_schedule' if len(candidates) > 1 else 'found' if candidates else 'missing'


def capture(db, sid, uid, request):
    scope = parse(request)
    if scope is None:
        return None
    candidates = []
    for versions in schedule_versions.confirmed_slots(db, sid, scope['item'], uid):
        original, latest = versions[0], versions[-1]
        known = [_coordinate(slot) for slot in versions]
        matching = known[:1] if scope['original'] else known
        if _matching(matching, scope['date'], scope['time']):
            candidates.append({'original': original, 'latest': latest, 'slots': known})
    return {'policy': POLICY, 'request': request, 'message_id': uid, 'parent': None, 'scope': scope,
            'state': _state(candidates), 'candidates': candidates}


def choose(plan, request):
    match = _CHOICE.fullmatch(request) if isinstance(request, str) else None
    if match is None or plan['state'] != 'choose_schedule':
        return None
    if match['id']:
        expected = int(match['id'])
        matches = [candidate for candidate in plan['candidates'][:_SHOWN]
                   if candidate['latest']['answer'] == expected]
    else:
        date = match['date'] or plan['scope']['date']
        clock = match['time'] or match['clock_only']
        matches = [candidate for candidate in plan['candidates']
                   if _matching(candidate['slots'], date, clock)]
    return matches[0] if len(matches) == 1 else None


def followup(prior, request, parent, uid):
    candidate = choose(prior, request)
    if candidate is None:
        return None
    return {**prior, 'request': request, 'message_id': uid, 'parent': parent,
            'state': 'found', 'candidates': [candidate]}


def output(plan):
    item = plan['scope']['item']
    candidates = plan['candidates']
    if not candidates:
        return f'在這段對話找不到符合條件的「{item}」已確認行程。'
    if len(candidates) == 1:
        latest = candidates[0]['latest']
        field = plan['scope']['field']
        if field == 'time':
            value = latest['time'][0] or '時間待確認'
        elif field == 'date':
            value = latest['date'][0] or '日期待確認'
        else:
            value = schedule_versions.slot_text(latest)
        return f'「{item}」目前定案 · {value}'
    lines = [f'「{item}」有 {len(candidates)} 筆符合條件的定案，你指哪一場？']
    for option in candidates[:_SHOWN]:
        original, current = option['original'], option['latest']
        line = f'定案 #{current["answer"]} · {schedule_versions.slot_text(current)}'
        if _coordinate(current) != _coordinate(original):
            line += '（原定 ' + schedule_versions.slot_text(original) + '）'
        lines.append(line)
    if len(candidates) > _SHOWN:
        lines.append(f'另有 {len(candidates) - _SHOWN} 筆。')
    lines.append('請回覆可區分的日期、時間、日期加時間，或上列定案編號。')
    return '\n'.join(lines)


def validate(plan, delivered, request):
    try:
        if (not isinstance(plan, dict) or set(plan) != {
                'policy', 'request', 'message_id', 'parent', 'scope', 'state', 'candidates'}
                or plan['policy'] != POLICY or plan['request'] != request
                or type(plan['message_id']) is not int or not 0 < plan['message_id'] < 2**63
                or not isinstance(plan['candidates'], list) or plan['state'] != _state(plan['candidates'])
                or (plan['parent'] is None and parse(request) != plan['scope'])
                or (plan['parent'] is not None and (type(plan['parent']) is not int
                    or not 0 < plan['parent'] < plan['message_id'] or not _CHOICE.fullmatch(request)
                    or plan['state'] != 'found'))
                or delivered != output(plan)):
            raise ValueError(_ERROR)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(_ERROR) from exc


def validate_origin(db, sid, uid, plan):
    if (parent_id := plan['parent']) is None:
        expected = capture(db, sid, uid, plan['request'])
    else:
        from . import confirmed_answer_read
        parent = confirmed_answer_read.named_parent(db, sid, uid)
        expected = (followup(parent[1], plan['request'], parent_id, uid)
                    if parent is not None and parent[0] == parent_id and parent[1]['policy'] == POLICY else None)
    if expected != plan:
        raise ValueError(_ERROR)


def still_current(db, sid, uid, plan):
    newer = db.execute("""SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
        AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1""", (sid, uid)).fetchone()
    if newer is not None:
        return False
    try:
        validate_origin(db, sid, uid, plan)
    except ValueError:
        return False
    return True


def source_detail(plan):
    lines = []
    if plan['parent'] is not None:
        lines.append(f'候選問題 · 回答 #{plan["parent"]}')
    for option in plan['candidates'][:_SHOWN]:
        latest = option['latest']
        lines.append(f'定案回答 #{latest["answer"]} · 確認原話 #{latest["message"]}')
        original = option['original']
        if original['answer'] != latest['answer']:
            lines.append(f'原定回答 #{original["answer"]} · 原話 #{original["message"]}')
        for key, label in (('date', '日期'), ('time', '時間')):
            _, source = latest[key]
            if source is not None and source != latest['message']:
                lines.append(f'{label}來源 · 訊息 #{source}')
    return '\n'.join(lines)


def downloadable(plan):
    if not isinstance(plan, dict) or plan.get('policy') != POLICY or plan.get('state') != 'found':
        return False
    if plan['scope']['field'] != 'both':
        return False
    current = plan['candidates'][0]['latest']
    return bool(current['date'][0] and current['time'][0])


def download_json(store, sid, answer_id):
    from . import confirmed_answer_read, local_answer_receipts
    from .chat_history import assert_active, session_id

    sid = session_id(sid)
    unavailable = '請先查詢並選定完整的行程日期與時間。'
    if not 0 < answer_id < 2**63:
        raise ValueError(unavailable)
    with store.connect() as db:
        db.execute('BEGIN')
        assert_active(db, sid)
        row = db.execute("""SELECT c.payload FROM answer_contexts c JOIN messages m ON m.id=c.message_id
            WHERE m.session_id=? AND m.id=? AND m.role='assistant'""", (sid, answer_id)).fetchone()
        if row is None:
            raise ValueError(unavailable)
        context = local_answer_receipts.load_context(row[0])
        if not isinstance(context, dict) or context.get('response_mode') != confirmed_answer_read.MODE:
            raise ValueError(unavailable)
        receipt = local_answer_receipts.checked_row(
            db, answer_id, context, confirmed_answer_read.MODE, confirmed_answer_read.FIELD,
            confirmed_answer_read.validate, validate_origin=confirmed_answer_read.validate_origin)
        plan = receipt['plan']
        if not downloadable(plan):
            raise ValueError(unavailable)
        selected, = plan['candidates']
        slot = selected['latest']
        if schedule_versions.current_slot(db, sid, selected['original']['answer'], 2**63 - 1) != slot:
            raise ValueError('本場次的定案已變更，請重新查詢再下載。')
    return json.dumps({
        '場次': slot['item'],
        '日期': slot['date'][0],
        '時間': slot['time'][0],
        '來源': {'定案回答': slot['answer'], '日期原話': slot['date'][1], '時間原話': slot['time'][1]},
    }, ensure_ascii=False, indent=2) + '\n'
