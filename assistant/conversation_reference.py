"""Reading aids for a named return to an ordered choice or an answer to a clarification."""
import json
import re
from unicodedata import normalize

from . import pair_revisions
from .acceptance import strict_json
from .context import _instruction_text


GUIDANCE = (
    '\n接續工作時，按 recent_conversation 的先後讀使用者的定案。先對準是哪一件事，'
    '再把「前面、後面、另一個」對回當時看到的選項順序。'
    '使用者補說對象時，把上一輪尚待指定的改動套到那個對象。'
    '逐欄套用撤回與更正，照指定順序交付各欄的值。'
    '若有多個可能對象且仍未指明，依本輪要求追問。'
)
_RETURN = re.compile(r'^(?:回到|回頭看|回來看|說回|接續剛才|接著剛才|繼續剛才)')
_SWITCH = re.compile(r'(?:換成|改用|改選|換)(?:原來)?(?:的)?另(?:外)?(?:一個|一款|一項|一件|一張|一條)')
_DECIDED = re.compile(r'剛[剛才]定|當時選|選好|定下來|原本選')
_QUALIFIED = re.compile(r'假設|如果|假如|也許|可能|不是|不要|不想|舉例|聽說|轉述|例如|不確定|比較|兩個都')
_QUESTION = re.compile(r'(?:你(?:是指|指的是|說的是)|請問(?:你指的是)?)?哪(?:一)?[個項款種條張件欄組份本色位](?:呢)?[？?]')
_REPLY = re.compile(r'^(?:是|我指的是|我說的是|指的是|要改的是)[\w、，「」 ]{1,36}[。！!]')
_VALUE = r'「([^「」\x00-\x1f]{1,100})」'
_PAIR = re.compile(r'我在' + _VALUE + r'(?:跟|和|與)' + _VALUE + r'之間(?:挑|選|猶豫)[。！!]?$')
_DISPLAY = re.compile(r'(?:我(?:剛)?列的順序是|依序是)' + _VALUE + r'[、，]' + _VALUE + r'[。][^「」。？！]{0,24}[？?]')
_PICK = re.compile(r'(?P<shown>照你排的[，,])?(?:這[款張件條]先用|先用|就用|就選|就)(?P<side>前|後)面那[個款項件張條](?:吧)?[。！!]')
_ORDERED_NAME = r'[\w][\w -]{1,31}'
_ORDER_CHINESE = '一二三四五六'
_ORDINAL_NUMBER = rf'[{_ORDER_CHINESE}1-6１-６]'
_ORDER_COUNTER = r'[個項筆份張]'
_ORDER_RETURN = re.compile(
    rf'^(?:回到|接續)(?:「(?P<quoted>{_ORDERED_NAME})」|(?P<name>{_ORDERED_NAME}))[。.]\s*'
    rf'(?:請)?(?:選|用|採用)(?:撤回後|當時)?你列出的(?:第(?P<ordinal>{_ORDINAL_NUMBER})|最後一)'
    rf'{_ORDER_COUNTER}(?:[。.]|$)')
_ORDER_CANCEL = re.compile(rf'^正式撤回「(?P<name>{_ORDERED_NAME})」(?:選定的|的)(?:站點|位置|地點|選擇)[。.]')
_ORDER_OPTION = r'(?:「[\w -]{1,24}」|(?:(?!還是|或)[\w -]){1,24})'
_ORDER_OPTIONS = (rf'(?P<options>{_ORDER_OPTION}(?:[ \t]*[、，,][ \t]*{_ORDER_OPTION}){{0,4}}'
                  rf'[ \t]*(?:還是|或|[、，,])[ \t]*{_ORDER_OPTION})')
_ORDER_TERMS = re.compile(rf'還是|或|(?P<option>{_ORDER_OPTION})')
_ORDER_LIST = re.compile(rf'(?:^|[。！？；，,])\s*(?:最後一欄)?(?P<ask>只問(?:要)?選){_ORDER_OPTIONS}[。.]?\s*$')
_ORDER_DISPLAY = re.compile(rf'(?:請問你指的是|請問要選|要選|你要選|請選){_ORDER_OPTIONS}[？?]')
_ORDER_UPDATE = re.compile(r'(?:^|[。！？；，,:：])\s*(?:(?:我(?:已|就)?|就)?(?:改選|選(?:了|定)?|採用|就用)'
                           rf'|(?:第{_ORDINAL_NUMBER}|最後一){_ORDER_COUNTER}(?:[。. ]|$))')
_RETAINED_ORDER_FIELDS = {'工作名稱', '撤回訊息', '顯示訊息', '選項原句', '本輪所指', '該項原文'}
_RETAINED_ORDER_GUIDANCE = (
    '\n本輪接續的該項原文已依當時顯示順序核對。只套用於工作名稱所指的選擇，'
    '其他欄位及別件工作依仍有效的使用者原文交付。')


def retained_order_request(context):
    question = context.get('current_request', '')
    if (len(question) <= 1000 and not any(context.get(key) for key in (
            'image_inputs', 'context_scope', 'calculation_mode', 'named_topic', 'scoped_named_topics',
            'scoped_handoff_reply', 'decision_sources')) and not any(context.get('documents', {}).values())):
        return _ORDER_RETURN.match(question.strip())
    return None


def _order_options(match):
    return tuple(term['option'].strip().strip('「」') for term in _ORDER_TERMS.finditer(match['options'])
                 if term['option'] and term['option'].strip())


def retained_order(request, history):
    """Find the shown order for a named, still-pending choice after an explicit withdrawal."""
    name = request['quoted'] or request['name']
    for index in range(len(history) - 1, -1, -1):
        row = history[index]
        if row['role'] != 'user':
            continue
        text = row['content']
        recorded = _ORDER_CANCEL.match(text)
        if recorded and recorded['name'] == name:
            break
        remaining = text[recorded.end():] if recorded else text
        if name in remaining or _ORDER_UPDATE.search(_instruction_text(remaining, mask_unclosed=True)):
            return None
    else:
        return None
    if index + 1 == len(history) or history[index + 1]['role'] != 'assistant':
        return None
    listed = _ORDER_LIST.search(text)
    if not listed:
        return None
    source = _instruction_text(text, mask_unclosed=True)
    start = len(normalize('NFKC', text[:listed.start('ask')]))
    end = start + len(normalize('NFKC', listed['ask']))
    if source[start:end] != listed['ask']:
        return None
    options = _order_options(listed)
    shown = history[index + 1]
    if len(set(options)) != len(options) or not all(value.strip() for value in options) or len(shown['content']) > 1200:
        return None
    try:
        payload = strict_json(shown['content'])
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    questions = [value for value in payload.values() if isinstance(value, str) and value.endswith(('？', '?'))]
    display = _ORDER_DISPLAY.fullmatch(questions[0]) if len(questions) == 1 else None
    if not display:
        return None
    order = _order_options(display)
    if len(order) != len(options) or set(order) != set(options):
        return None
    ordinal = normalize('NFKC', request['ordinal'] or '')
    if not ordinal:
        position = len(order) - 1
    else:
        position = int(ordinal) - 1 if ordinal.isascii() else _ORDER_CHINESE.index(ordinal)
    if position >= len(order):
        return None
    return {'工作名稱': name, '撤回訊息': row['id'], '顯示訊息': shown['id'], '選項原句': questions[0],
            '本輪所指': f'當時顯示的第{_ORDER_CHINESE[position]}個選項', '該項原文': order[position]}


def _previous_choice(history, question):
    prior = history[-2]['content']
    switch = _SWITCH.search(question)
    direct = _RETURN.match(question)
    topic = question if direct else prior
    cue = _RETURN.match(topic)
    # A request to omit spaces is a format constraint, not a negated choice.
    if (not cue or not _DECIDED.search(topic) or _QUALIFIED.search(topic.replace('不要空格', ''))
            or _QUALIFIED.search(question.replace('不要空格', ''))):
        return None
    # A named return must match the proposal itself, even with a different
    # discussion between the decision and this request.
    phrase = re.split(r'[。，,！？?]', topic[cue.end():], maxsplit=1)[0].strip()
    names = [s for s in re.split(r'的|那[個張條款件項]', phrase) if s]
    if not names or any(not re.fullmatch(r'\w{2,16}', s) for s in names):
        return None
    if switch and not any(name in question[:switch.start()] for name in names):
        return None
    match = None
    seen_subject = False
    for i, (proposal, display, pick) in enumerate(zip(history, history[1:], history[2:])):
        if [row['role'] for row in (proposal, display, pick)] != ['user', 'assistant', 'user']:
            continue
        pair = _PAIR.search(proposal['content'])
        choice = _PICK.match(pick['content'])
        if not pair or not all(name in proposal['content'][:pair.start()] for name in names):
            continue
        if seen_subject:
            return None
        seen_subject = True
        if not choice or pair[1] == pair[2] or _QUALIFIED.search(proposal['content']):
            continue
        rest = pick['content'][choice.end():]
        if any(s in rest for s in (*names, *pair.groups())) or re.search(r'改口|反悔|撤回|取消|不算|不要|改選', rest):
            continue
        intervening = history[i + 3:] if direct else history[i + 3:-2]
        if any(r['role'] == 'user' and (any(s in r['content'] for s in (*names, *pair.groups()))
                                       or _SWITCH.search(r['content']) or _PICK.match(r['content'])
                                       or re.search(r'撤回|取消|反悔|先別定|不算|改口', r['content']))
               for r in intervening):
            continue
        order = pair.groups()
        shown = _DISPLAY.fullmatch(display['content'])
        if shown:
            if set(shown.groups()) != set(order):
                continue
            order = shown.groups()
        elif (choice['shown'] or not re.fullmatch(r'(?:要先留|這次想用|要用|你想選|你想用)哪一?[個款項件張條][？?]',
                                                  display['content'])):
            continue
        selected, other = order if choice['side'] == '前' else order[::-1]
        match = {'選項訊息': proposal['message_id'], '顯示訊息': display['message_id'],
                 '選擇訊息': pick['message_id'], '選擇原句': choice[0],
                 '本輪所指': '同組的另一項' if switch else '當時選定的項目',
                 '該項原文': other if switch else selected}
    return match


def for_request(context):
    history = context.get('recent_conversation', [])
    question = context.get('current_request', '')
    if (not 2 <= len(history) <= 16 or len(question) > 1000 or context.get('image_inputs')
            or any(context.get('documents', {}).values()) or context.get('context_scope')
            or context.get('named_topic') or context.get('scoped_named_topics') or context.get('scoped_handoff_reply')
            or context.get('decision_sources')
            or context.get('calculation_mode')
            or any(r.get('role') not in ('user', 'assistant') or r.get('truncated') is not False
                   or type(r.get('message_id')) is not int or r['message_id'] <= 0
                   or not isinstance(r.get('content'), str) for r in history)
            or any(a['message_id'] >= b['message_id'] for a, b in zip(history, history[1:]))
            or sum(len(r['content']) for r in history) > 2200):
        return None
    old, answer = history[-2:]
    if old['role'] != 'user' or answer['role'] != 'assistant':
        return None
    clarify = _REPLY.match(question) and _QUESTION.fullmatch(answer['content'].strip())
    resume = _RETURN.match(question) or (_RETURN.match(old['content']) and _SWITCH.search(question))
    pair = pair_revisions.for_request(question, history)
    if not (clarify or resume or pair):
        return None
    # The optional reading aid should not crowd existing evidence out of the
    # model's input window. Budget in UTF-8 bytes before duplicating any turns.
    original = {k: v for k, v in context.items() if k != '本輪接續'}
    if len(json.dumps(original, ensure_ascii=False).encode('utf8')) > 10000:
        return None
    if pair:
        return pair
    if clarify:
        speakers = {'user': '使用者', 'assistant': '助理'}
        turns = '\n'.join(speakers[r['role']] + '：' + json.dumps(r['content'], ensure_ascii=False) for r in history)
        return {'先前對話': turns, '現在使用者說': question}
    return _previous_choice(history, question)


def retained_order_guidance(context):
    reference = context.get('本輪接續')
    if isinstance(reference, dict) and reference.keys() == _RETAINED_ORDER_FIELDS:
        return _RETAINED_ORDER_GUIDANCE
    return ''


def guidance(context):
    reference = context['本輪接續']
    if order := retained_order_guidance(context):
        return order
    return pair_revisions.GUIDANCE if '目前各欄' in reference else GUIDANCE


def describe_pair(context):
    reference = context.get('本輪接續')
    if not isinstance(reference, dict) or '目前各欄' not in reference or for_request(context) != reference:
        return None
    sources = {reference['起始訊息'], reference.get('撤回訊息'), *reference.get('待覆訊息', [])}
    parts = [f"使用者訊息 #{r['message_id']}\n{r['content']}" for r in context['recent_conversation']
             if r['message_id'] in sources]
    parts.append('本輪原句\n' + context['current_request'])
    parts.append('\n'.join(name + '：' + value for name, value in reference['目前各欄'].items()))
    parts.append('送給模型的交件原文\n' + reference['交件原文'])
    return '\n\n'.join(parts)


def omit_pair_header(context, raw):
    reference = context.get('本輪接續')
    if not isinstance(reference, dict) or '目前各欄' not in reference:
        return raw
    lines = raw.splitlines()
    if len(lines) != 2 or lines[1] != reference.get('交件原文') or for_request(context) != reference:
        return raw
    fields = reference['目前各欄']
    for sep in pair_revisions.SEPARATORS.values():
        if lines[0].rstrip(' \t') == sep.join(fields) and lines[1] == sep.join(fields.values()):
            return lines[1]
    return raw
