"""Preview short scheduling replies against saved, confirmed occurrences."""
import re

from . import date_tools, local_answer_receipts, schedule_confirmation, schedule_lookup, schedule_updates, schedule_versions

POLICY = 'chat_schedule_intent_v1'
SOURCE_CHANGED = '排程的前一則回答已變更，請重新查詢場次。'
_INVALID = '排程預覽與當時的定案來源不符。'
_ISO = r'[0-9]{4}-[0-9]{2}-[0-9]{2}'
_DAY_NUMBER = r'(?:[1-9]|[12][0-9]|3[01]|[一二兩三四五六七八九十]|十[一二三四五六七八九])號'
_CLOCK = schedule_updates._CLOCK
_ROUTES = (
    ('調整', rf'(?P<added>改新增那場(?:到|為))[ \t]*(?P<date>{_ISO})[，,][ \t]*(?:原本的)?時間(?:照舊|不變)'),
    ('調整', rf'(?:(?P<original>改原本那場(?:到|為)|原本那場(?:挪|改)到)|那場(?:挪|改)到)[ \t]*(?P<date>{_ISO})[，,][ \t]*(?:原本的)?時間(?:照舊|不變)'),
    ('調整', rf'(?P<day>{_DAY_NUMBER})是(?:挪|改)原本那場的日期[，,][ \t]*(?:原本的)?時間(?:照舊|不變)'),
    ('加場', rf'(?:(?P<date>{_ISO})|(?P<day>{_DAY_NUMBER}))[ \t]*(?P<clock>{_CLOCK})[ \t]*(?:另外|另)加一場[，,][ \t]*原本那場(?:先)?(?:照走|不變)'),
    ('保留', rf'(?P<day>{_DAY_NUMBER})?先暫緩[，,][ \t]*原本那場(?:先)?(?:照走|不變)'),
)
_REQUESTS = [(name, re.compile(pattern + r'[。.]?')) for name, pattern in _ROUTES]
_PREFIX = re.compile(r'排程預覽[：:][ \t]*')
_KEEP_TIME = re.compile(r'(?:原本的)?時間(?:照舊|不變)[。.]?')
_FORMAT = re.compile(
    r'(?:依本段對話，判定這句話的實際結果。)?只回一行「動作｜原場定案｜另加場次」。'
    r'(?:動作只用「調整」「加場」「保留」「釐清」。)?'
    r'(?:兩個場次欄用 YYYY-MM-DD HH:MM，沒有另加填「無」。)?'
    r'(?:如果無法確定指哪一場，兩個場次欄都填「待確認」。)?'
)


def parse(text):
    if not isinstance(text, str) or len(text) > 360:
        return None
    body, separator, format_text = text.partition('\n\n')
    if separator and not _FORMAT.fullmatch(format_text):
        return None
    body = _PREFIX.sub('', body, count=1)
    if not separator and _KEEP_TIME.fullmatch(body):
        return {'operation': '沿用', 'compact': False, 'keep_time': True}
    for operation, grammar in _REQUESTS:
        if match := grammar.fullmatch(body):
            return {'operation': operation, 'compact': bool(separator), **match.groupdict()}
    return None


def anchor(db, sid, before=2**63 - 1, *, keep_time=False):
    from . import confirmed_answer_read as lookup
    from . import schedule_add

    row = db.execute("""SELECT m.id,c.payload FROM messages m
        LEFT JOIN answer_contexts c ON c.message_id=m.id AND m.role='assistant'
        WHERE m.id=(SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1)""",
        (sid, before)).fetchone()
    if row is None or row[1] is None:
        return None
    context = local_answer_receipts.load_context(row[1])
    if not isinstance(context, dict) or context.get('response_mode') != lookup.MODE:
        return None
    plan = context.get(lookup.FIELD, {}).get('plan', {})
    policy = plan.get('policy')
    if policy not in (schedule_lookup.POLICY, schedule_versions.POLICY, schedule_confirmation.POLICY,
                      schedule_add.POLICY, *schedule_updates.POLICIES):
        return None
    local_answer_receipts.checked_row(db, row[0], context, lookup.MODE, lookup.FIELD, lookup.validate,
                                     validate_origin=lookup.validate_origin)
    if policy == schedule_add.POLICY:
        added = plan['applied'] if plan['state']=='already_applied' else row[0]
        if added != row[0]:
            checked = schedule_versions._checked(db, sid, added)
            if checked is None:
                return None
            plan = checked[1]
        if plan['policy']==schedule_add.POLICY and plan['state']=='confirmed':
            return {'answer':row[0], 'item':plan['change']['item'], 'root':added if keep_time else plan['original'],
                    'added_root':added, 'proposal_date':None}
        return None
    if policy == schedule_lookup.POLICY and plan['state'] in ('found', 'choose_schedule'):
        root = plan['candidates'][0]['original']['answer'] if plan['state']=='found' else None
        return {'answer':row[0], 'item':plan['scope']['item'], 'root':root, 'proposal_date':None}
    if policy == schedule_versions.POLICY and plan['state'] == 'updated':
        return {'answer':row[0], 'item':plan['result']['item'], 'root':plan['root'], 'proposal_date':None}
    if keep_time and policy == schedule_versions.POLICY and plan['state'] == 'history':
        history = plan['reference']
        return {'answer': row[0], 'item': history['item'], 'root': plan['root'], 'proposal_date': None,
                'historical': history}
    change = plan.get('change')
    if change:
        proposal = change['fields'].get('日期') if change['status']=='proposed' else None
        root = None
        if keep_time and change['status'] == 'confirmed':
            root = row[0]
        elif keep_time and change['status'] == 'proposed':
            earlier = anchor(db, sid, plan['message_id'])
            if earlier and earlier['item'] == change['item']:
                root = earlier.get('added_root', earlier['root'])
        return {'answer':row[0], 'item':change['item'], 'root':root, 'proposal_date':proposal}
    return None


def accepts(store, sid, text, before):
    if (parsed := parse(text)) is None:
        return False
    if _PREFIX.match(text):
        return True
    if store is None or sid is None:
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        return anchor(db, sid, before, keep_time=bool(parsed.get('keep_time'))) is not None


def _new_date(parsed, origin):
    if date := parsed.get('date'):
        try:
            return date_tools.parse_date(date).isoformat()
        except ValueError:
            return None
    if day := parsed.get('day'):
        value = day[:-1]
        if value.startswith('十') and len(value) == 2:
            number = 10 + schedule_updates._NUMBERS[value[1]]
        else:
            number = int(value) if value.isascii() else schedule_updates._NUMBERS[value]
        proposal = origin['proposal_date']
        if proposal and int(proposal[-2:]) == number:
            return proposal
    return None


def capture(db, sid, uid, text):
    from . import schedule_add

    parsed = parse(text)
    if parsed is None:
        return None
    keep_time = bool(parsed.get('keep_time'))
    origin = anchor(db, sid, uid, keep_time=keep_time)
    if origin is None and _PREFIX.match(text) is None:
        return None
    candidates = []
    operation, change_date = parsed['operation'], _new_date(parsed, origin) if origin else None
    if origin and (historical := origin.get('historical')):
        operation = '回顧'
        candidates.append({'original': historical, 'latest': historical,
                           'slots': [[historical['date'][0], historical['time'][0]]]})
    elif origin:
        if keep_time and origin['proposal_date']:
            operation, change_date = '調整', origin['proposal_date']
        root = origin['root']
        roots = [root] if root is not None else None
        if parsed.get('added'):
            added = origin.get('added_root')
            roots = [added] if added is not None else schedule_add.related(db,sid,root,uid)[1]
        elif parsed.get('original') or (parsed['operation']=='調整' and parsed.get('day')):
            original, _ = schedule_add.related(db,sid,root,uid)
            if original is not None:
                roots = [original]
        for versions in schedule_versions.confirmed_slots(db, sid, origin['item'], uid):
            if roots is None or versions[0]['answer'] in roots:
                candidates.append({'original': versions[0], 'latest': versions[-1],
                                   'slots': [[slot['date'][0], slot['time'][0]] for slot in versions]})
    return {'policy': POLICY, 'request': text, 'message_id': uid, 'parent': None, 'anchor': origin,
            'scope': {'item': origin['item'] if origin else '', 'date': None}, 'candidates': candidates,
            'state': 'choose_schedule' if len(candidates)>1 else 'found' if candidates else 'missing',
            'operation': operation, 'compact': parsed['compact'],
            'new_date': change_date,
            'new_time': schedule_updates._time(parsed['clock']) if parsed.get('clock') else None}


def followup(prior, text, parent, uid):
    candidate = schedule_lookup.choose(prior, text)
    if candidate is None:
        return None
    return {**prior, 'request': text, 'message_id': uid, 'parent': parent,
            'state':'found', 'candidates':[candidate], 'compact':False}


def _slots(plan):
    if plan['state'] != 'found':
        return None
    reference = plan['candidates'][0]['latest']
    date, clock = reference['date'][0], reference['time'][0]
    prior = (date, clock)
    changed, added = prior, None
    if plan['operation']=='調整':
        changed = (plan['new_date'], clock)
    if plan['operation']=='加場':
        added = (plan['new_date'], plan['new_time'])
    if not all(prior) or not all(changed) or (added is not None and not all(added)):
        return None
    return prior, changed, added


def confirmation(plan):
    if plan['operation']!='調整' or (slots := _slots(plan)) is None:
        return None
    _, changed, _ = slots
    name = plan['scope']['item']
    mid = plan['candidates'][0]['latest']['answer']
    return f'修訂改期 #{mid}：「{name}」確定改到 {changed[0]}，時間照舊。'


def output(plan):
    if plan['operation'] == '回顧':
        historical = plan['candidates'][0]['latest']
        return f'「{historical["item"]}」歷史定案 #{historical["answer"]} · {schedule_versions.slot_text(historical)}'
    if plan['operation'] == '沿用' and plan['state'] == 'found':
        slot = plan['candidates'][0]['latest']
        if not slot['time'][0]:
            return f'請確認「{slot["item"]}」原場次的時間。'
        coordinates = ' · '.join(value for value in (slot['date'][0], slot['time'][0]) if value)
        return f'「{slot["item"]}」保留原定案 · {coordinates}'
    slots = _slots(plan)
    if plan['compact']:
        if slots is None:
            return '釐清｜待確認｜待確認'
        _, changed, added = slots
        return f'{plan["operation"]}｜{" ".join(changed)}｜{" ".join(added) if added else "無"}'
    if plan['state']=='missing':
        return '請先在這段對話查詢最近的排程或確認原場次，再提出改期、加場或暫緩。'
    if plan['state']=='choose_schedule':
        return schedule_lookup.output(plan)
    if slots is None:
        reference = plan['candidates'][0]['latest']
        needed = [f'原場次的{label}' for key,label in (('date','日期'),('time','時間')) if not reference[key][0]]
        if plan['operation'] in ('調整','加場') and not plan['new_date']:
            needed.append('完整的新日期')
        if plan['operation']=='加場' and not plan['new_time']:
            needed.append('另加場次的時間')
        return '請提供' + '、'.join(needed) + '。'
    prior, changed, added = slots
    name = plan['scope']['item']
    if plan['operation']=='保留':
        return f'「{name}」保留原定案 · {" · ".join(prior)}'
    if added:
        return (f'加場預覽 · 「{name}」{" · ".join(added)}\n'
                f'原場次保留 · {" · ".join(prior)}')
    return (f'改期預覽 · 「{name}」{" · ".join(changed)}\n'
            f'原定案 · {" · ".join(prior)}')


def validate(plan, delivered, text):
    try:
        if (plan['policy'] != POLICY or plan['request'] != text
                or type(plan['message_id']) is not int or not 0 < plan['message_id'] < 2**63
                or plan['operation'] not in ('調整','加場','保留','沿用','回顧') or delivered != output(plan)):
            raise ValueError(_INVALID)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError(_INVALID) from error


def validate_origin(db, sid, uid, plan):
    if (mid := plan['parent']) is None:
        expected = capture(db, sid, uid, plan['request'])
    else:
        from . import confirmed_answer_read
        parent = confirmed_answer_read.named_parent(db, sid, uid)
        expected = (followup(parent[1], plan['request'], mid, uid)
                    if parent and parent[0]==mid and parent[1]['policy']==POLICY else None)
    if expected != plan:
        raise ValueError(_INVALID)


def still_current(db, sid, uid, plan, *, validator=validate_origin):
    if db.execute("""SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
        AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1""", (sid, uid)).fetchone():
        return False
    try:
        validator(db, sid, uid, plan)
    except ValueError:
        return False
    return True
