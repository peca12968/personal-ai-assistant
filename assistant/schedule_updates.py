"""Interpret clearly scoped changes to a date or time stated in chat."""
from datetime import datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import date_tools


ZONE = 'Asia/Taipei'
FIRST_POLICY = 'chat_schedule_update_v1'
POLICY = 'chat_schedule_update_v2'
POLICIES = (FIRST_POLICY, POLICY)
RETAINED_TIME_POLICY = 'current_chat_field_v5'
_ERROR = '改期紀錄與原訊息或保存的日期基準不符。'
_WEEKDAY_INDEX = dict(zip('一二三四五六日天', (0, 1, 2, 3, 4, 5, 6, 6), strict=True))
_WEEK = r'(?:這|本|下下|下)(?:週|周|星期)[一二三四五六日天]'
_DAY = rf'(?:[0-9]{{4}}-[0-9]{{2}}-[0-9]{{2}}|今天|明天|後天|{_WEEK})'
_CLOCK = r'(?:上午|下午|晚上|中午)?[ \t]*(?:[0-9]{1,2}:[0-9]{2}|(?:[0-9]{1,2}|十[一二]|[一二兩三四五六七八九十])點(?:半|整)?)'
_KEEP = r'(?P<field>日期|時間|負責人|場地|其他)(?:照舊|不變|維持原定)'
_UPDATE = re.compile(
    r'(?P<confirmation>我(?:已)?(?:確認|確定))?'
    r'「(?P<item>[^「」\x00-\x1f\x7f-\x9f\u2028\u2029]{1,48})」'
    r'(?P<status>已經|確定|已|可能|擬|提議|建議)?(?:改期(?:到|至|為)|改(?:到|至|在|為|成))[ \t]*'
    rf'(?P<day>{_DAY})?[ \t]*(?P<clock>{_CLOCK})?'
    r'(?P<pending>[，,][ \t]*(?:(?:尚未|還沒)(?:核准|確認|定案)|仍在討論|只是提議))?'
    rf'(?P<keep>(?:[，,][ \t]*(?:日期|時間|負責人|場地|其他)(?:照舊|不變|維持原定)){{0,4}})[。.]?'
)
_CLOCK_PARTS = re.compile(
    r'(?P<period>上午|下午|晚上|中午)?[ \t]*(?:(?P<hour>[0-9]{1,2}):(?P<minute>[0-9]{2})'
    r'|(?P<spoken>[0-9]{1,2}|十[一二]|[一二兩三四五六七八九十])點(?P<half>半|整)?)'
)
_NUMBERS = {**dict(zip('一二三四五六七八九十', range(1, 11), strict=True)), '兩': 2, '十一': 11, '十二': 12}
_CREATED = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}')


def relative_day(expression, created_at):
    offsets = {'今天': 0, '明天': 1, '後天': 2}
    if expression not in offsets and re.fullmatch(_WEEK, expression) is None:
        return None, None
    if not isinstance(created_at, str) or _CREATED.fullmatch(created_at) is None:
        return None, None
    try:
        sent = datetime.fromisoformat(created_at).replace(tzinfo=timezone.utc)
        anchor = sent.astimezone(ZoneInfo(ZONE)).date()
        days = offsets.get(expression)
        if days is None:
            week = 14 if expression.startswith('下下') else 7 if expression.startswith('下') else 0
            days = week - anchor.weekday() + _WEEKDAY_INDEX[expression[-1]]
        resolved = anchor + timedelta(days=days)
    except (ValueError, OverflowError, ZoneInfoNotFoundError):
        return None, None
    return resolved.isoformat(), {'expression': expression, 'created_at': created_at,
                                 'anchor_date': anchor.isoformat(), 'zone': ZONE}


def _date(value, created_at):
    if value[0].isascii() and value[0].isdigit():
        try:
            return date_tools.parse_date(value).isoformat(), None
        except ValueError:
            return None, None
    return relative_day(value, created_at)


def _time(value):
    match = _CLOCK_PARTS.fullmatch(value)
    period = match['period']
    if match['hour'] is not None:
        hour, minute = int(match['hour']), int(match['minute'])
    else:
        spoken = match['spoken']
        hour = int(spoken) if spoken.isascii() else _NUMBERS[spoken]
        minute = 30 if match['half'] == '半' else 0
    if minute >= 60 or (period and not 1 <= hour <= 12) or (not period and hour >= 24):
        return None
    if (period == '中午' and hour != 12) or (period in ('上午', '晚上') and hour == 12):
        return None
    if period == '上午':
        hour %= 12
    elif period in ('下午', '晚上'):
        hour = hour % 12 + 12
    return f'{hour:02}:{minute:02}'


def _interpretation(text):
    match = _UPDATE.fullmatch(text) if isinstance(text, str) else None
    if not match or not match['item'].strip() or not (match['day'] or match['clock']):
        return None
    approved = bool(match['confirmation'] or match['status'] in ('已經', '確定', '已'))
    proposed = bool(match['pending'] or match['status'] in ('可能', '擬', '提議', '建議'))
    retained = {entry['field'] for entry in re.finditer(_KEEP, match['keep'])}
    if (approved and proposed or (match['day'] and '日期' in retained)
            or (match['clock'] and '時間' in retained)):
        return None
    return match, 'confirmed' if approved else 'proposed' if proposed else 'undecided', retained


def matches(text):
    return _interpretation(text) is not None


def parse(text, created_at):
    if (interpreted := _interpretation(text)) is None:
        return None
    match, status, retained = interpreted
    return _change(match, status, retained, created_at)


def confirmed_revision(text, created_at):
    parts = _interpretation(text)
    if parts is None or parts[1] != 'confirmed':
        return None
    match, status, retained = parts
    change = _change(match, status, retained, created_at)
    if any(match[key] and change['fields'][field] is None for key, field in (('day', '日期'), ('clock', '時間'))):
        return None
    return change


def approve_proposal(text, created_at):
    parts = _interpretation(text)
    if parts and parts[1] == 'proposed':
        match, _, retained = parts
        return _change(match, 'confirmed', retained, created_at)
    return None


def _change(match, status, retained, created_at):
    approved, proposed = status == 'confirmed', status == 'proposed'
    fields = {}
    calendar_basis = None
    if match['day']:
        fields['日期'], calendar_basis = _date(match['day'], created_at) if approved else (match['day'], None)
    if match['clock']:
        clock = match['clock'].strip()
        fields['時間'] = _time(clock) if approved else clock
    elif match['day'] and not proposed and not ({'時間', '其他'} & retained):
        fields['時間'] = None
    if not approved and not proposed:
        fields = dict.fromkeys(fields)
    return {'item': match['item'], 'fields': fields, 'status': status, 'calendar_basis': calendar_basis}


def _retained_time_request(change):
    if change['status'] == 'confirmed' and '日期' in change['fields'] and '時間' not in change['fields']:
        return f'依我在這段對話的原話，「{change["item"]}」目前生效的「時間」是什麼？'
    return None


def _time_policy(policy):
    return 'current_chat_field_v4' if policy == FIRST_POLICY else RETAINED_TIME_POLICY


def retained_time(db, sid, uid, change, *, policy=RETAINED_TIME_POLICY):
    if followup := _retained_time_request(change):
        from . import current_chat_field
        return current_chat_field.capture(db, sid, followup, uid, policy=policy)
    return None


def capture(db, sid, uid, request, *, policy=POLICY):
    row = db.execute('''SELECT content,created_at FROM messages WHERE id=? AND session_id=? AND role='user' ''',
                     (uid, sid)).fetchone()
    if row is None or row[0] != request or (change := parse(request, row[1])) is None:
        return None
    return {'policy': policy, 'request': request, 'message_id': uid, 'created_at': row[1], 'change': change,
            'retained_time': retained_time(db, sid, uid, change, policy=_time_policy(policy))}


def output(plan):
    change = plan['change']
    item = change['item']
    if change['status'] == 'proposed':
        return f'已記下「{item}」的改期提案，等你確認。'
    if change['status'] == 'undecided':
        return f'請確認「{item}」的改期是否已定案。'
    lines = [f'已在這段對話記下「{item}」的改期。']
    missing = []
    for field, value in change['fields'].items():
        if value is None:
            missing.append(f'「{field}」')
        else:
            lines.append(f'{field}：{value}')
    if time := plan['retained_time']:
        if time['state'] == 'found':
            lines.append(f'時間（照舊）：{time["answer"]}')
        else:
            missing.append('「時間」')
    if missing:
        lines.append(f'請確認「{item}」的' + '與'.join(missing) + '。')
    return '\n'.join(lines)


def validate(plan, delivered, request):
    if (not isinstance(plan, dict) or set(plan) != {'policy', 'request', 'message_id', 'created_at', 'change', 'retained_time'}
            or plan['policy'] not in POLICIES or plan['request'] != request
            or type(plan['message_id']) is not int or not 0 < plan['message_id'] < 2**63
            or not isinstance(plan['created_at'], str)
            or (change := parse(request, plan['created_at'])) is None or plan['change'] != change):
        raise ValueError(_ERROR)
    validate_retained_time(change, plan['retained_time'], policy=_time_policy(plan['policy']))
    if delivered != output(plan):
        raise ValueError(_ERROR)


def validate_retained_time(change, time, *, policy=RETAINED_TIME_POLICY):
    if followup := _retained_time_request(change):
        from . import current_chat_field
        try:
            if not isinstance(time, dict) or time.get('policy') != policy:
                raise ValueError(_ERROR)
            current_chat_field.validate(time, current_chat_field.output(time), followup)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(_ERROR) from exc
    elif time is not None:
        raise ValueError(_ERROR)


def validate_origin(db, sid, uid, plan):
    if capture(db, sid, uid, plan['request'], policy=plan['policy']) != plan:
        raise ValueError(_ERROR)


def source_detail(plan):
    detail = f'改期原話 · 訊息 #{plan["message_id"]}'
    if calendar := plan['change']['calendar_basis']:
        detail += '\n' + calendar_detail(calendar)
    if (time := plan['retained_time']) and time['source'] is not None:
        detail += f'\n時間核對 · 訊息 #{time["source"]}'
    return detail


def calendar_detail(calendar):
    return f'「{calendar["expression"]}」以原訊息的臺北日期 {calendar["anchor_date"]} 換算'
