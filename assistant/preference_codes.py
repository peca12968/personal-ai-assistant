"""Resolve a user's explicit option table and amendments in an ordinary chat."""
import re


_TABLE = re.compile(r'(?P<intent>[^\n]{1,600}?[。！？?])\s*(?:(?:代號對照表|對照表)[：:]|填表時[，,])\s*'
                    r'(?P<body>.+?)[。.]\s*(?:請)?只(?:回覆?|填|寫|給|輸出)(?:對應的?)?(?:代號|代碼)[。.！!]?\s*',
                    re.S)
_LITERAL = r'[^「」\r\n]+'
_CODE = r'[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*'
_NAME = r'[\u3400-\u9fff]{1,24}?'
_FORM = r'票|件|張|筆|份|次'
_SHIP_OR_SELECT = r'寄|選用|選|使用|用'
_PLAIN_INTENT = re.compile(rf'這(?P<form>{_FORM})(?:我)?(?:{_SHIP_OR_SELECT})(?P<value>{_NAME})[。.]')
_PLAIN_TABLE = re.compile(rf'(?P<intent>{_PLAIN_INTENT.pattern})(?:表單上|表格上)(?P<body>.+?)[。.]'
                          r'(?:幫我|請)?(?:只)?(?:回|給|填)(?:代號|代碼)(?:就好)?[。.]?')
_PLAIN_ROW = re.compile(rf'(?P<value>{_NAME})要填\s*(?P<code>{_CODE})')
_PAIR = re.compile(rf'「(?P<value>{_LITERAL})」\s*(?:→|對應到?|填)\s*「(?P<code>{_LITERAL})」')
_PLAIN_PAIR = re.compile(rf'「(?P<value>{_LITERAL})」\s*填\s*(?P<code>{_CODE})')
_SEP = re.compile(r'\s*(?:[、，,；;]|\r?\n)\s*')
_PAST = re.compile(r'(?:請)?(?:按|依照?|根據)我(?:原先|之前|先前|上次|當時|原本)(?:選定|選擇|選|決定|指定)的'
                   r'(?P<subject>[\u3400-\u9fff]{2,24}?)[，,]?'
                   r'(?:替我填(?:寫)?(?:申請)?(?:代碼|代號)|選(?:擇)?(?:一個[\u3400-\u9fff]{1,8})?)[。.]')
_CURRENT = re.compile(rf'我(?:這次|本次)(?:特別指定|指定|改用|要)「(?P<value>{_LITERAL})」[。.]'
                      r'(?:請)?(?:按|依照?)(?:這次|本次)的(?:方案|風格|偏好|選擇|方式)(?:來)?填(?:寫)?(?:代碼|代號)[。.]')
_REFILL = r'[。.，,](?:其他|其餘)(?:照舊|不變)[，,。](?:請)?(?:重填|重新填寫?)(?:代號|代碼)[。.]?'
_ADD = re.compile(rf'補上「(?P<value>{_LITERAL})」的(?:代號|代碼)是「(?P<code>{_LITERAL})」' + _REFILL)
_CHANGE = re.compile(rf'(?:只)?(?:把|將)「(?P<value>{_LITERAL})」的(?:代號|代碼)(?:改成|改為)「(?P<code>{_LITERAL})」' + _REFILL)
_PICK = re.compile(rf'(?:我)?(?:這次|本次)(?:改選|改用)「(?P<value>{_LITERAL})」[，,](?:請)?(?:沿用|照)剛才的(?:對照表|表)(?:重填|重新填寫?)(?:代號|代碼)[。.]?')
_SUPPLY = re.compile(rf'(?:代號|代碼)是「(?P<quoted>{_LITERAL})」[。.]?|(?P<bare>(?=[A-Za-z0-9_-]*[0-9]){_CODE})')
_NOTE = re.compile(rf'(?:剛看到新版表[，,])?(?P<value>{_NAME})那格現在要寫\s*(?P<code>{_CODE})[，,]'
                   rf'(?P<untouched>{_NAME})沒改[。.]那我這(?P<form>{_FORM})填什麼[？?]只給(?:代碼|代號)[。.]?')
_KEEP = re.compile(rf'(?:更正一下[，,])?(?P<value>{_NAME})的(?:號碼|代碼|代號)換成\s*(?P<code>{_CODE})[。.]'
                   rf'這(?P<form>{_FORM})還是(?:{_SHIP_OR_SELECT})(?P<chosen>{_NAME})[，,]回(?:代碼|代號)就好[。.]?')

_PROPOSED_EDIT = rf'把「(?P<value>{_LITERAL})」的(?:代號|代碼)(?:改成|改為)「(?P<code>{_LITERAL})」'
_PROPOSAL = re.compile(rf'(?:提議|有人提議){_PROPOSED_EDIT}[，,](?:尚未|還沒)核准[。.]'
                       r'先(?:依|按)目前有效的(?:對照表|表格)重填(?:代號|代碼)[。.]?')
_DECIDE = re.compile(rf'我(?:已)?(?P<decision>核准|否決){_PROPOSED_EDIT}這個提案' + _REFILL)


_CONFIRM = re.compile(rf'「(?P<value>{_LITERAL})」以「(?P<code>{_LITERAL})」為準[。.](?:請)?重填(?:代號|代碼)[。.]?')


def _current(intent):
    return _CURRENT.fullmatch(intent) or _PLAIN_INTENT.fullmatch(intent)


def _plain_name(value):
    return not re.search(r'如果|假設|也許|可能|暫時|應該|或者|以及|和|跟|或|與|還是|不|別|改|並|也', value)


def _missing(value):
    return f'對照表缺少「{value}」的代號，請提供這一項的代號。'


def _unique(mapping):
    return len(set(mapping.values())) == len(mapping) and mapping.keys().isdisjoint(mapping.values())


def _parse_rows(question):
    if not isinstance(question, str):
        return None
    text = question.strip()
    match = _TABLE.fullmatch(text)
    natural = None if match else _PLAIN_TABLE.fullmatch(text)
    if natural and not _plain_name(natural['value']):
        return None
    match = match or natural
    if not match:
        return None
    body = match['body'].strip()
    rows = []
    position = 0
    while position < len(body):
        if natural:
            pair = _PLAIN_ROW.match(body, position)
        else:
            pair = _PAIR.match(body, position) or _PLAIN_PAIR.match(body, position)
        if not pair:
            return None
        value, code = pair.groups()
        if (natural and not _plain_name(value) or not value.strip() or value != value.strip()
                or not code.strip() or code != code.strip()):
            return None
        rows.append((value, code))
        position = pair.end()
        if position < len(body):
            sep = _SEP.match(body, position)
            if not sep or sep.end() == len(body):
                return None
            position = sep.end()
    return match['intent'], rows


def parse(question):
    parsed = _parse_rows(question)
    if not parsed:
        return None
    intent, rows = parsed
    mapping = dict(rows)
    natural = _PLAIN_INTENT.fullmatch(intent)
    if natural and natural['value'] not in mapping:
        return None
    if len(mapping) < 2 or len(mapping) != len(rows) or not _unique(mapping):
        return None
    return intent, mapping


def _selected_conflict(question):
    """Recognize a complete table with exactly two codes for the chosen row."""
    parsed = _parse_rows(question)
    if not parsed:
        return None
    intent, rows = parsed
    choice = _current(intent)
    if not choice or not preference_lookup((intent, {})):
        return None
    name = choice['value']
    alternatives = [code for value, code in rows if value == name]
    other = [(value, code) for value, code in rows if value != name]
    mapping = dict(other)
    values = [code for _, code in rows]
    if (len(alternatives) != 2 or not mapping or len(mapping) != len(other)
            or len(set(values)) != len(values) or not {name, *mapping}.isdisjoint(values)):
        return None
    return intent, name, tuple(alternatives), mapping


def _conflict_question(name, alternatives):
    first, second = alternatives
    return f'「{name}」有兩個代號「{first}」和「{second}」。請確認這次用哪一個。'


def clarification(question):
    conflict = _selected_conflict(question)
    if conflict:
        _, name, alternatives, _ = conflict
        return _conflict_question(name, alternatives)
    return None


def _confirm_conflict(conflict, change, reply):
    intent, name, alternatives, mapping = conflict
    if (change.re is not _CONFIRM or change['value'] != name or change['code'] not in alternatives
            or reply.get('truncated') is not False or reply.get('content') != _conflict_question(name, alternatives)):
        return None
    return intent, {**mapping, name: change['code']}


def preference_lookup(table):
    """Only a complete request to encode a previous choice or an explicit current one."""
    intent, _ = table
    past = _PAST.fullmatch(intent)
    if past:
        return not re.search(r'是否|能否|如何|怎麼|目前|現在|順便|同時|並且|幫我|請', past['subject'])
    current = _current(intent)
    return bool(current and current['value'] == current['value'].strip())


def _amendment(text):
    if isinstance(text, str):
        text = text.strip()
        for pattern in (_ADD, _CHANGE, _PICK, _SUPPLY, _KEEP, _NOTE, _PROPOSAL, _DECIDE, _CONFIRM):
            if match := pattern.fullmatch(text):
                return match
    return None


def _apply(table, change, reply, proposed):
    intent, mapping = table
    if change.re is _CONFIRM:
        return None
    if change.re in (_PROPOSAL, _DECIDE):
        value, code = change['value'], change['code']
        if value not in mapping or not code or code != code.strip():
            return None
        if change.re is _PROPOSAL:
            return table
        if proposed != (value, code):
            return None
        if change['decision'] == '否決':
            return table
    elif change.re in (_KEEP, _NOTE):
        original = _PLAIN_INTENT.fullmatch(intent)
        if not original or change['form'] != original['form'] or change['value'] not in mapping:
            return None
        if change.re is _KEEP and change['chosen'] != original['value']:
            return None
        if change.re is _NOTE and (change['untouched'] not in mapping or change['untouched'] == change['value']):
            return None
        value, code = change['value'], change['code']
    elif change.re is _SUPPLY:
        choice = _current(intent)
        if not choice or choice['value'] in mapping:
            return None
        value = choice['value']
        if reply.get('truncated') is not False or reply['content'] != _missing(value):
            return None
        code = change['quoted'] or change['bare']
    else:
        value = change['value']
        if value != value.strip():
            return None
        if change.re is _PICK:
            return f'我這次指定「{value}」。按這次的方案填代號。', mapping
        if (value in mapping) != (change.re is _CHANGE):
            return None
        code = change['code']
    if code != code.strip():
        return None
    updated = {**mapping, value: code}
    return (intent, updated) if _unique(updated) else None


def lookup(context):
    """Replay only consecutive table amendments back to a complete user-supplied table."""
    question = context['current_request']
    change = _amendment(question)
    if not change:
        table = parse(question)
        return (table, []) if table and preference_lookup(table) else None
    changes = []
    table_rows = []
    history = context.get('recent_conversation', [])
    if not isinstance(history, list):
        return None
    for end in range(len(history), 1, -2):
        user, reply = history[end-2:end]
        if (not isinstance(reply, dict) or not isinstance(user, dict) or reply.get('role') != 'assistant'
                or user.get('role') != 'user' or user.get('truncated') is not False):
            return None
        table_rows.append(user)
        changes.append((change, reply))
        text = user['content']
        previous = _amendment(text)
        if previous:
            change = previous
            continue
        table = parse(text)
        if not table:
            conflict = _selected_conflict(text)
            if not conflict:
                return None
            amendment, original_reply = changes.pop()
            table = _confirm_conflict(conflict, amendment, original_reply)
            table_rows.append(original_reply)
        if not table or not preference_lookup(table):
            return None
        proposed = None
        for amendment, reply in reversed(changes):
            intent, mapping = table
            choice = _current(intent)
            if (choice and choice['value'] not in mapping and reply.get('truncated') is False
                    and reply.get('content') == _missing(choice['value'])):
                table_rows.append(reply)
            table = _apply(table, amendment, reply, proposed)
            # A decision can refer to the one proposal in the immediately preceding user turn.
            proposed = (amendment['value'], amendment['code']) if amendment.re is _PROPOSAL else None
            if table is None:
                return None
        return table, table_rows
    return None


def guidance(table):
    if _PLAIN_INTENT.fullmatch(table[0]):
        return ''  # The user already supplied the selection and the spelling of each code.
    past = _PAST.fullmatch(table[0])
    if past:
        return ('程式會依對照表轉寫代號。本輪先回答：使用者之前選定的' + past['subject']
                + '是哪一項？請只寫當時選定的完整選項原文。')
    return '先確定當次指定或先前選定的原值，再用本題對照表的同一列給出代號。代號保留前導零。'


def encode_answer(table, draft):
    """Use an explicit current selection even when the table lacks the requested code."""
    intent, mapping = table
    current = _current(intent)
    if current:
        value = current['value']
        return mapping.get(value, _missing(value))
    return mapping.get(draft.strip(), draft)
