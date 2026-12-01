"""Read confirmed fields for a named subject or a verified conversation choice."""
import re

from . import confirmed_subject_reference


POLICY = 'named_field_reference_v1'
REPLY = 'named_field_reference_reply_v1'
PAIR = 'named_field_pair_v1'
PAIR_REPLY = 'named_field_pair_reply_v1'
START_POLICIES = (POLICY, PAIR)
PAIR_POLICIES = (PAIR, PAIR_REPLY)
POLICIES = (POLICY, REPLY, *PAIR_POLICIES)
_REQUEST = re.compile(
    r'(?:請問[，,]?)?(?:那一份|那份|這一份|這份)(?:的)?「(?P<field>[^「」\x00-\x1f]{1,60})」'
    r'(?:(?:要|該)(?:填|寫|用)(?:什麼|哪個|哪一個)|是什麼|為何|在哪裡)[？?]'
    r'(?:[ \t]*(?P<subject_line>請(?:用「完整名稱｜欄名」單行回答|按「完整名稱｜欄名」輸出一行)[。.]?)'
    r'(?:[ \t]*若無有效欄值[，,]只回「待補｜(?P<missing_line>[^「」\x00-\x1f]{1,60})」[。.]?)?)?'
)
_LINE_SEPARATOR = re.compile(r'[\x00-\x1f\x7f-\x9f\u2028\u2029|｜]')
_PAIR_LABEL = r'[^「」\x00-\x1f\x7f-\x9f\u2028\u2029|｜]{1,60}'
_PAIR_REQUEST = re.compile(
    rf'(?:請問[，,]?)?(?:那一份|那份|這一份|這份|「(?P<subject>{_PAIR_LABEL})」)(?:的)?'
    rf'「(?P<first>{_PAIR_LABEL})」(?:和|與|及|、)「(?P<second>{_PAIR_LABEL})」'
    r'各(?:是什麼|(?:要|該)(?:填|寫|用)什麼)[？?][ \t]*(?:請)?(?:依序)?(?:用|按)「欄名｜欄值」'
    r'(?:各回一行|各寫一行|每欄一行|逐行回答|逐行輸出)[。.]?'
    r'(?:[ \t]*(?:若|如果)有缺值[，,]只問缺的欄位[。.]?)?'
)
_FORMATS = ('subject_line', 'missing_line')
_FIELDS = {'policy', 'request', 'through', 'field', 'subject', 'focus', 'state', 'choices', 'item', 'correction'}
_PAIR_FIELDS = {'policy', 'request', 'through', 'subject', 'focus', 'state', 'choices', 'entries'}
_ERROR = '接續查閱的對象、欄位或保存來源不符。'


def _match_request(request):
    match = _REQUEST.fullmatch(request)
    if match is None or not (label := match['field'].strip()):
        return None
    missing = match['missing_line']
    if missing is not None and (missing != label or _LINE_SEPARATOR.search(missing)):
        return None
    return match


def field(request):
    match = _match_request(request)
    return match['field'].strip() if match else None


def _pair(request):
    if match := _PAIR_REQUEST.fullmatch(request):
        subject = None if match['subject'] is None else match['subject'].strip()
        first, second = (match[key].strip() for key in ('first', 'second'))
        if subject != '' and first and second and first != second:
            return subject, (first, second)
    return None


def matches(request):
    return bool(field(request) or _pair(request))


def same_format(first, second):
    return all(first.get(key) == second.get(key) for key in _FORMATS)


def continues(plan, prior):
    if prior.get('policy') == PAIR:
        return (plan.get('policy') == PAIR_REPLY and plan.get('focus') == prior.get('focus')
                and _pair_labels(plan) == _pair_labels(prior))
    return (prior.get('policy') == POLICY and plan.get('policy') == REPLY
            and plan.get('field') == prior.get('field') and plan.get('focus') == prior.get('focus')
            and same_format(plan, prior))


def _item(db, subject, label, through):
    from . import confirmed_answer_read as answers

    query = f'「{subject}」已確認的「{label}」是什麼？'
    return answers._capture_named(db, query, (subject, label), through)


def _pair_labels(plan):
    return tuple(entry['field'] for entry in plan['entries'])


def _focus(db, sid, before):
    return confirmed_subject_reference.resolve(db, sid, before, include_replies=True, include_field_replies=True)


def _pair_binding(db, sid, request, before, parent):
    from . import confirmed_answer_read as answers

    if parent is not None:
        _, prior = parent
        subject = answers.selected_field(request, prior['choices'])
        return (subject, _pair_labels(prior), prior['focus']) if subject else None
    info = _pair(request)
    if info is None:
        return None
    subject, labels = info
    focus = _focus(db, sid, before) if subject is None else None
    return (focus['subject'] if focus else subject), labels, focus


def _capture_pair(store, db, sid, request, before, through, binding, parent):
    from . import confirmed_answer_read as answers

    subject, labels, focus = binding
    choices = focus['candidates'] if subject is None else []
    entries = []
    for label in labels:
        entry = {'field': label, 'item': None, 'correction': None}
        if subject is not None:
            record, = answers._scoped_named_records(db, sid, (subject,), label, before, through)
            entry.update(item=_item(db, subject, label, through), correction=answers._scoped_correction(store, db, record))
        entries.append(entry)
    state = 'resolved' if subject is not None else ('choose_subject' if choices else 'unknown_subject')
    plan = {'policy': PAIR_REPLY if parent else PAIR, 'request': request, 'through': through,
            'subject': subject, 'focus': focus, 'state': state, 'choices': choices, 'entries': entries}
    if parent:
        plan['parent'] = parent[0]
    return plan


def capture(store, db, sid, request, before, through, *, parent=None):
    from . import confirmed_answer_read as answers

    if (parent is not None and parent[1]['policy'] == PAIR) or (parent is None and _pair(request)):
        binding = _pair_binding(db, sid, request, before, parent)
        return _capture_pair(store, db, sid, request, before, through, binding, parent) if binding else None
    if parent is None:
        match = _match_request(request)
        if match is None:
            return None
        focus = _focus(db, sid, before)
        subject, label = focus['subject'], match['field'].strip()
        formats = {key: True for key in _FORMATS if match[key] is not None}
        extra = {}
    else:
        mid, prior = parent
        focus, label = prior['focus'], prior['field']
        subject = answers.selected_field(request, prior['choices'])
        if not subject:
            return None
        formats = {key: True for key in _FORMATS if prior.get(key) is True}
        extra = {'parent': mid}
    plan = {'policy': REPLY if parent else POLICY, 'request': request, 'through': through, 'field': label,
            'subject': subject, 'focus': focus, 'state': 'resolved', 'choices': [], 'item': None,
            'correction': None, **formats, **extra}
    if subject is None:
        choices = focus['candidates']
        return {**plan, 'state': 'choose_subject' if choices else 'unknown_subject', 'choices': choices}
    record, = answers._scoped_named_records(db, sid, (subject,), label, before, through)
    return {**plan, 'item': _item(db, subject, label, through),
            'correction': answers._scoped_correction(store, db, record)}


def output(plan):
    from . import confirmed_answer_read as answers

    if plan['state'] == 'choose_subject':
        first, second = plan['choices']
        return f'你指的是「{first}」還是「{second}」？'
    if plan['state'] == 'unknown_subject':
        return '你指的是哪一份？請提供要查的完整名稱。'
    if plan['policy'] in PAIR_POLICIES:
        return _pair_output(plan)
    item, correction = plan['item'], plan['correction']
    if plan.get('missing_line') and (correction if correction is not None else item)['state'] in ('missing', 'withdrawn'):
        return f'待補｜{plan["field"]}'
    if plan.get('subject_line'):
        return answers._comparison_value(item, correction,
                                         render=lambda value: _render_subject_line(plan['subject'], value))
    return answers._comparison_value(item, correction)


def _render_subject_line(subject, value):
    if _LINE_SEPARATOR.search(subject) or _LINE_SEPARATOR.search(value):
        return '完整名稱或確認欄值含有換行或分隔符號，請改用其他格式。'
    return f'{subject}｜{value}'


def _pair_output(plan):
    from . import confirmed_answer_read as answers

    lines, missing, issues = [], [], []
    for entry in plan['entries']:
        label, item, correction = (entry[key] for key in ('field', 'item', 'correction'))
        if (correction or item)['state'] in ('missing', 'withdrawn'):
            missing.append(f'「{label}」')
            continue
        line = answers._comparison_value(item, correction, render=lambda value: (
            '確認欄值含有換行或分隔符號，請改用其他格式。' if _LINE_SEPARATOR.search(value) else f'{label}｜{value}'))
        if line.startswith(f'{label}｜'):
            lines.append(line)
        else:
            issues.append(f'「{label}」：{line}')
    subject = plan['subject']
    clarification = f'請確認「{subject}」的' + '及'.join(missing) + '。' if missing else None
    if issues:
        return '\n'.join(filter(None, (f'「{subject}」', *issues, clarification)))
    return clarification or '\n'.join(lines)


def _validate_pair(plan, delivered, question):
    from . import confirmed_answer_read as answers

    reply = plan['policy'] == PAIR_REPLY
    request = None if reply else _pair(question)
    subject, entries, choices = (plan.get(key) for key in ('subject', 'entries', 'choices'))
    if (set(plan) != _PAIR_FIELDS | ({'parent'} if reply else set()) or plan['request'] != question
            or type(plan['through']) is not int or not 0 <= plan['through'] < 2**63
            or not isinstance(entries, list) or len(entries) != 2
            or not all(isinstance(entry, dict) and set(entry) == {'field', 'item', 'correction'}
                       and isinstance(entry['field'], str) and re.fullmatch(_PAIR_LABEL, entry['field'])
                       and entry['field'].strip() == entry['field'] and entry['field'] for entry in entries)
            or len(set(_pair_labels(plan))) != 2):
        raise ValueError(_ERROR)
    if reply:
        bound = type(plan['parent']) is int and 1 <= plan['parent'] < 2**63 and isinstance(plan['focus'], dict)
    else:
        bound = (request is not None and request[1] == _pair_labels(plan)
                 and (isinstance(plan['focus'], dict) if request[0] is None else
                      plan['focus'] is None and subject == request[0]))
    if not bound:
        raise ValueError(_ERROR)
    state = plan['state']
    if state == 'resolved':
        if not isinstance(subject, str) or not 1 <= len(subject) <= 60 or choices != []:
            raise ValueError(_ERROR)
        for entry in entries:
            item = entry['item']
            if (not isinstance(item, dict) or item.get('policy') != answers._NAMED_POLICY
                    or item.get('through') != plan['through'] or not answers._valid_scoped_correction(entry['correction'])):
                raise ValueError(_ERROR)
            try:
                query = f'「{subject}」已確認的「{entry["field"]}」是什麼？'
                answers.validate({'plan': item}, answers.output(item), query)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(_ERROR) from exc
    elif (reply or subject is not None or state not in ('choose_subject', 'unknown_subject')
          or not isinstance(choices, list) or len(choices) != (2 if state == 'choose_subject' else 0)
          or not all(isinstance(value, str) and 1 <= len(value) <= 60 for value in choices)
          or any(entry['item'] is not None or entry['correction'] is not None for entry in entries)):
        raise ValueError(_ERROR)
    if output(plan) != delivered:
        raise ValueError(_ERROR)


def validate(plan, delivered, question):
    from . import confirmed_answer_read as answers

    if plan['policy'] in PAIR_POLICIES:
        return _validate_pair(plan, delivered, question)
    reply = plan['policy'] == REPLY
    formats = set(_FORMATS) & plan.keys()
    fields = _FIELDS | formats | ({'parent'} if reply else set())
    match = None if reply else _match_request(question)
    if (set(plan) != fields or plan['request'] != question
            or any(plan[key] is not True for key in formats)
            or ('missing_line' in formats and 'subject_line' not in formats)
            or type(plan['through']) is not int or not 0 <= plan['through'] < 2**63
            or not isinstance(plan['focus'], dict)
            or not isinstance(plan['field'], str) or not 1 <= len(plan['field']) <= 60
            or (type(plan['parent']) is not int or not 1 <= plan['parent'] < 2**63 if reply
                else match is None or match['field'].strip() != plan['field']
                or {key for key in _FORMATS if match[key] is not None} != formats)):
        raise ValueError(_ERROR)
    choices = plan['choices']
    subject = plan['subject']
    if plan['state'] == 'resolved':
        if (not isinstance(subject, str) or not 1 <= len(subject) <= 60 or choices != []
                or not isinstance(plan['item'], dict) or plan['item'].get('policy') != answers._NAMED_POLICY
                or plan['item'].get('through') != plan['through'] or not answers._valid_scoped_correction(plan['correction'])):
            raise ValueError(_ERROR)
        item = plan['item']
        query = f'「{subject}」已確認的「{plan["field"]}」是什麼？'
        try:
            answers.validate({'plan': item}, answers.output(item), query)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(_ERROR) from exc
    elif (reply or subject is not None or plan['item'] is not None or plan['correction'] is not None
          or not isinstance(choices, list) or plan['state'] not in ('choose_subject', 'unknown_subject')
          or len(choices) != (2 if plan['state'] == 'choose_subject' else 0)
          or any(not isinstance(value, str) or not 1 <= len(value) <= 60 for value in choices)):
        raise ValueError(_ERROR)
    if output(plan) != delivered:
        raise ValueError(_ERROR)


def validate_origin(db, sid, uid, plan):
    from . import confirmed_answer_read as answers

    if plan['policy'] in PAIR_POLICIES:
        return _validate_pair_origin(db, sid, uid, plan)
    if plan['policy'] == REPLY:
        parent = answers.named_parent(db, sid, uid)
        if parent is None or parent[0] != plan['parent'] or parent[1]['policy'] != POLICY:
            raise ValueError(_ERROR)
        prior = parent[1]
        focus, label = prior['focus'], prior['field']
        subject = answers.selected_field(plan['request'], prior['choices'])
        if (not subject or prior['through'] > plan['through']
                or not same_format(prior, plan)):
            raise ValueError(_ERROR)
    else:
        label = field(plan['request'])
        focus = _focus(db, sid, uid)
        subject = focus['subject']
    if (label != plan['field'] or focus != plan['focus'] or subject != plan['subject']
            or plan['through'] > answers._tip(db)):
        raise ValueError(_ERROR)
    if subject is None:
        expected = focus['candidates']
        if plan['choices'] != expected or plan['state'] != ('choose_subject' if expected else 'unknown_subject'):
            raise ValueError(_ERROR)
        return
    record, = answers._scoped_named_records(db, sid, (subject,), label, uid, plan['through'])
    if (plan['state'] != 'resolved' or _item(db, subject, label, plan['through']) != plan['item']
            or not answers._comparison_correction_matches(record, plan['correction'])):
        raise ValueError(_ERROR)


def _validate_pair_origin(db, sid, uid, plan):
    from . import confirmed_answer_read as answers

    parent = None
    if plan['policy'] == PAIR_REPLY:
        parent = answers.named_parent(db, sid, uid)
        if (parent is None or parent[0] != plan['parent'] or parent[1]['policy'] != PAIR
                or parent[1]['through'] > plan['through']):
            raise ValueError(_ERROR)
    binding = _pair_binding(db, sid, plan['request'], uid, parent)
    if binding != (plan['subject'], _pair_labels(plan), plan['focus']) or plan['through'] > answers._tip(db):
        raise ValueError(_ERROR)
    subject = plan['subject']
    if subject is None:
        choices = plan['focus']['candidates']
        if plan['choices'] != choices or plan['state'] != ('choose_subject' if choices else 'unknown_subject'):
            raise ValueError(_ERROR)
        return
    for entry in plan['entries']:
        label = entry['field']
        record, = answers._scoped_named_records(db, sid, (subject,), label, uid, plan['through'])
        if (plan['state'] != 'resolved' or _item(db, subject, label, plan['through']) != entry['item']
                or not answers._comparison_correction_matches(record, entry['correction'])):
            raise ValueError(_ERROR)


def still_current(plan, current):
    if current is None or current.get('policy') != plan['policy']:
        return False
    through = plan['through']
    if plan['policy'] in PAIR_POLICIES:
        entries = [{**entry, 'item': {**entry['item'], 'through': through} if entry['item'] else None}
                   for entry in current['entries']]
        return {**current, 'through': through, 'entries': entries} == plan
    item = {**current['item'], 'through': through} if current['item'] is not None else None
    return {**current, 'through': through, 'item': item} == plan
