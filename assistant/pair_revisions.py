"""Replay an explicitly ordered two-field withdrawal and its next confirmed replacement."""
import re


NAME = r'[\u3400-\u9fffA-Za-z0-9]{1,24}'
VALUE = r'[^「」\x00-\x1f]{1,100}'
ORDER = rf'(?P<first>{NAME})(?P<mark>[／、])(?P<second>{NAME})'
FORMAT = r'中間用(?P<format>全形斜線|頓號)[。.]?'
WITHDRAW = re.compile(
    rf'(?:回到|說回)(?P<topic>{NAME})。(?P<removed>{NAME}?)(?:的(?:名字|人名|名稱|花色|題名|標題|字樣|文字|字))?(?:先)?(?:撤回|撤掉)'
    r'(?:，(?:接手的人還在問|還沒決定|還沒定案))?。'
    rf'(?P<kept>{NAME}?)(?:那邊)?(?:照常|照舊|維持原樣)。'
    rf'(?:請)?給我{ORDER}兩(?P<unit>[格欄])的內容，空著那(?P=unit)寫「(?P<missing>{VALUE})」，' + FORMAT)
REPLACE = re.compile(
    rf'(?:接手的人剛回我了，)?(?P<field>{NAME}?)(?:確定用|確定是|改用|改成|是)「(?P<value>{VALUE})」。'
    rf'(?:照剛才的兩(?P<unit>[格欄])再給我一次[。.]?|這次依{ORDER}的順序，只交兩欄，{FORMAT})')
INITIAL = re.compile(
    rf'(?:這回|這次)(?P<topic>{NAME})，(?P<a>{NAME}?)(?:交接)?(?:寫|印|用)「(?P<x>{VALUE})」，'
    rf'(?P<b>{NAME}?)(?:交接)?(?:寫|印|用)「(?P<y>{VALUE})」[。.]?')
UNAVAILABLE = re.compile(
    rf'(?P<absent>{NAME}?)(?:今天|臨時)?(?:沒空|不能來|請假了)，(?P<removed>{NAME}?)先(?:空下來|留白|空著)。'
    rf'(?:{NAME}單(?:得交了|要交了)，)?把(?P<first>{NAME}?)(?:跟|和)(?P<second>{NAME})照這個順序給我，'
    rf'(?P<style>斜線要全形|用全形斜線|用頓號)，空位填「(?P<missing>{VALUE})」[。.]?')
ASSIGNMENT = re.compile(
    rf'(?P<a>{NAME}?)(?:配音|值班|接待)?(?:找|請|由|交給)「(?P<x>{VALUE})」(?:錄|錄音|負責|值班)?，'
    rf'(?P<b>{NAME}?)(?:配音|值班|接待)?(?:找|請|由|交給)「(?P<y>{VALUE})」(?:錄|錄音|負責|值班)?[。.]?')
NEW_ASSIGNEE = re.compile(
    rf'(?:剛)?(?:連絡上|聯絡上|找到)「(?P<value>{VALUE})」，(?:他|她|這位)?(?:來)?接(?P<field>{NAME})。'
    r'再(?:貼|給)一次剛才那一行(?:就好)?[。.]?')
PENDING = re.compile(
    rf'(?P<field>{NAME}?)(?:我(?:問了|問過)「{VALUE}」，(?:還沒收到答覆|對方還沒確認|對方尚未答應)'
    r'|還沒找到接手的人|還沒有人接手)。再(?:貼|給)一次剛才那一行(?:就好)?[。.]?')
ASIDE = re.compile(rf'(?:插播一下|岔開一下|另外說一件事)，{NAME}(?:放在|在){NAME}[。.]?')
QUALIFIER = re.compile(r'不|別|勿|若|假設|可能|也許|或者|暫時|建議|聽說|據說|原本|還沒|還在|未定|有可能')
SEPARATORS = {'全形斜線': '／', '頓號': '、'}
GUIDANCE = '\n「本輪接續」列出兩欄的最新值，依本輪要求逐字交付其中的「交件原文」。'


def _order(form, fields):
    names = [form['first'], form['second']]
    separator = SEPARATORS[form['format']]
    if len(fields) == 2 and set(names) == fields and form['mark'] == separator:
        return names, separator
    return None


def _withdrawal(text):
    formal = WITHDRAW.fullmatch(text)
    if formal:
        return formal.groupdict()
    spoken = UNAVAILABLE.fullmatch(text)
    if not spoken or spoken['removed'] not in (spoken['first'], spoken['second']) or QUALIFIER.search(spoken['absent']):
        return None
    fmt = '頓號' if spoken['style'] == '用頓號' else '全形斜線'
    kept = spoken['second'] if spoken['removed'] == spoken['first'] else spoken['first']
    return {**spoken.groupdict(), 'topic': None, 'kept': kept, 'format': fmt, 'mark': SEPARATORS[fmt], 'unit': None}


def _initial(history, form, fields):
    for row in reversed(history):
        if row['role'] != 'user':
            continue
        text = row['content'].strip()
        initial = INITIAL.fullmatch(text) if form['topic'] else ASSIGNMENT.fullmatch(text)
        if initial and initial.groupdict().get('topic') == form['topic'] and {initial['a'], initial['b']} == fields:
            values = {initial['a']: initial['x'], initial['b']: initial['y']}
            if 'absent' in form and (values[form['removed']] != form['absent'] or values[form['kept']] == form['absent']):
                return None
            return row['message_id'], values
        if (not ASIDE.fullmatch(text) or QUALIFIER.search(text)
                or any(name and name in text for name in (*fields, form['topic']))):
            break
    return None


def _prior_withdrawal(history, field):
    pending_ids = []
    for end in range(len(history), 1, -2):
        user, reply = history[end - 2:end]
        if user['role'] != 'user' or reply['role'] != 'assistant':
            break
        text = user['content'].strip()
        form = _withdrawal(text)
        if form and form['removed'] == field:
            # Pending staffing updates are scoped to the original absence.
            if pending_ids and 'absent' not in form:
                break
            return form, history[:end - 2], user['message_id'], list(reversed(pending_ids))
        pending = PENDING.fullmatch(text)
        if not pending or pending['field'] != field:
            break
        pending_ids.append(user['message_id'])
    return None


def for_request(question, history):
    """The caller supplies complete, ordered recent messages from one text conversation."""
    change = REPLACE.fullmatch(question) or NEW_ASSIGNEE.fullmatch(question) or PENDING.fullmatch(question)
    withdrawal_id = None
    pending_ids = []
    if change:
        prior = _prior_withdrawal(history, change['field'])
        if prior is None:
            return None
        form, history, withdrawal_id, pending_ids = prior
    else:
        form = _withdrawal(question)
    if not form:
        return None
    fields = {form['removed'], form['kept']}
    order = _order(form, fields)
    if not order or any(name and QUALIFIER.search(name) for name in (*fields, form['topic'])):
        return None
    if change:
        if change.re in (NEW_ASSIGNEE, PENDING) and 'absent' not in form:
            return None
        if change.groupdict().get('unit') and form['unit'] and change['unit'] != form['unit']:
            return None
        if change.groupdict().get('first'):
            order = _order(change, fields)
            if not order:
                return None
    original = _initial(history, form, fields)
    if not original:
        return None
    source_id, values = original
    values[form['removed']] = change['value'] if change and change.re is not PENDING else form['missing']
    names, separator = order
    result = {'起始訊息': source_id}
    if form['topic']:
        result['工作'] = form['topic']
    result['撤回欄位'] = form['removed']
    if change:
        result['撤回訊息'] = withdrawal_id
    if pending_ids:
        result['待覆訊息'] = pending_ids
    result['目前各欄'] = {name: values[name] for name in names}
    result['交件原文'] = separator.join(values[name] for name in names)
    return result
