"""Read a named one-field handoff from the actual reply before a recorded change."""
import json
import re
from unicodedata import normalize

from .context import _instruction_text
from .json_documents import Parser


_NAME = r'[^「」\r\n。！？；;\x00-\x1f]{1,40}'
_CHOICE = r'[\w][\w -]{0,23}?'
_ONE_LINE = r'(?:單行|一行)[ \t]*JSON'
_MESSAGE_ID = r'[1-9１-９][0-9０-９]{0,18}'
_REQUEST = re.compile(
    rf'(?:請)?回顧「(?P<work>{_NAME})」改選(?:「(?P<new_quote>{_CHOICE})」|(?P<new>{_CHOICE}))前的交付。'
    rf'只查(?:訊息[ \t]*[#＃](?P<message_id>{_MESSAGE_ID})[ \t]*)?那則選'
    rf'(?:「(?P<old_quote>{_CHOICE})」|(?P<old>{_CHOICE}))後只交「(?P<field>{_NAME})」的實際舊回覆[，,]'
    rf'(?:請)?交{_ONE_LINE}[，,]只用「(?P<output>{_NAME})」欄填當時交付的(?P<value_name>[\w ]{{1,20}})[。.]?',
    re.I)
_HISTORY_LIMIT = 64
_SOURCE_FIELDS = {'message_id', 'request_message_id', 'revision_message_id', 'field', 'content'}
_ID_REPLY = re.compile(rf'(?:是|用|查|改用)?[ \t]*(?:訊息[ \t]*)?#(?P<id>{_MESSAGE_ID})[。.]?')
MISSING_REPLY = '請提供這則舊回覆的訊息編號。'


def target(question):
    match = _REQUEST.fullmatch(question.strip()) if isinstance(question, str) and len(question) <= 256 else None
    if match and (match['value_name'] in ('值', '原值', '欄值', '原文', '內容')
                  or match['field'].endswith(match['value_name'])):
        return match
    return None


def followup_id(question):
    if isinstance(question, str) and len(question) <= 32:
        match = _ID_REPLY.fullmatch(normalize('NFKC', question.strip()))
        if match:
            return int(match['id'])
    return None


def value_literal(text, field):
    if not isinstance(text, str) or len(text.splitlines()) != 1:
        return None
    try:
        parser = Parser(text, None)
        row = parser.parse()
    except (ValueError, RecursionError):
        return None
    if (row.kind != 'object' or parser.space(row.end) != len(text) or len(row.children) != 1
            or row.children[0][0] != field):
        return None
    value = row.children[0][1]
    if value.kind in ('string', 'number', 'boolean'):
        return text[value.start:value.end]
    return None


def _literal(name):
    escaped = re.escape(name)
    return rf'(?:「{escaped}」|{escaped})'


def _visible_change(text, match):
    start = len(normalize('NFKC', text[:match.start('change')]))
    visible = _instruction_text(text, mask_unclosed=True)
    return visible[start:start + len(match['change'])] == match['change']


def _numbered_source(db, sid, before, message_id, handoff, job, new, field, max_bytes):
    if not 0 < message_id < before:
        return None
    rows = db.execute('''SELECT id,role,CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
                         FROM messages WHERE session_id=? AND id<=? ORDER BY id DESC LIMIT 2''',
                      (max_bytes, sid, message_id)).fetchall()
    if len(rows) != 2:
        return None
    (reply_id, role, answer), (user_id, owner_role, user) = rows
    handoff_match = handoff.match(user) if user else None
    if (reply_id != message_id or role != 'assistant' or owner_role != 'user' or not user
            or handoff_match is None or value_literal(answer, field) is None):
        return None
    selected = handoff_match['selected'].strip('「」')
    change = re.compile(rf'(?:^|[。！？；;\n])[ \t]*「{job}」(?P<change>正式(?:改選|改用|採用|選定|選擇))'
                        rf'(?P<choice>「{_CHOICE}」|{_CHOICE})(?=$|[。，,！？；;\n])')
    for revision, text in db.execute('''SELECT id,CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
                                         FROM messages WHERE session_id=? AND id>? AND id<? AND role='user'
                                         AND instr(content,'正式')>0 ORDER BY id''',
                                      (max_bytes, sid, reply_id, before)):
        if text is None:
            return None
        changes = [(match['change'], match['choice'].strip('「」'))
                   for match in change.finditer(text) if _visible_change(text, match)]
        if changes:
            if (len(changes) != 1 or changes[0][0] != '正式改選'
                    or (changes[0][1] == selected if new is None else changes[0][1] != new)):
                return None
            return {'message_id':reply_id, 'request_message_id':user_id, 'revision_message_id':revision,
                    'field':field, 'content':answer}
    return None


def _handoff_pattern(work, field, choice):
    selected = _literal(choice) if choice is not None else rf'(?:「{_CHOICE}」|{_CHOICE})'
    return re.compile(rf'^(?:我)?(?:正式)?選(?:擇|定)?(?P<selected>{selected})[。.]\s*{_literal(work)}'
                      rf'只交{_ONE_LINE}[，,]\s*(?:欄名|欄位)「{re.escape(field)}」(?=$|[。，,；;\n])', re.I)


def capture_named_reply(db, sid, before, message_id, work, field, *, max_bytes):
    return _numbered_source(db, sid, before, message_id, _handoff_pattern(work, field, None),
                            re.escape(work), None, field, max_bytes)


def capture(db, sid, before, request, *, max_bytes, message_id=None):
    job = re.escape(request['work'])
    old = request['old_quote'] or request['old']
    new = request['new_quote'] or request['new']
    if old == new:
        return None
    field = request['field']
    change = re.compile(rf'(?:^|[。！？；;\n])[ \t]*「{job}」(?P<change>正式改選){_literal(new)}(?=$|[。，,！？；;\n])')
    handoff = _handoff_pattern(request['work'], field, old)
    if message_id is None and request['message_id']:
        message_id = int(request['message_id'])
    if message_id is not None:
        return _numbered_source(db, sid, before, message_id, handoff, job, new, field, max_bytes)
    rows = db.execute('''SELECT id, role, CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
                         FROM (SELECT id,role,content FROM messages WHERE session_id=? AND id<?
                               ORDER BY id DESC LIMIT ?) ORDER BY id''', (max_bytes, sid, before, _HISTORY_LIMIT)).fetchall()
    revisions = [mid for mid, role, text in rows if role == 'user' and text
                 for match in change.finditer(text) if _visible_change(text, match)]
    if len(revisions) != 1:
        return None
    revision, = revisions
    replies = [{'message_id': reply_id, 'request_message_id': user_id, 'revision_message_id': revision,
                'field': field, 'content': answer}
               for (user_id, role, user), (reply_id, reply_role, answer) in zip(rows, rows[1:])
               if reply_id < revision and role == 'user' and reply_role == 'assistant' and user
               and handoff.match(user) and value_literal(answer, field) is not None]
    return replies[0] if len(replies) == 1 else None


def output(source, request):
    if source is None:
        return MISSING_REPLY
    value = value_literal(source['content'], request['field'])
    return '{' + json.dumps(request['output'], ensure_ascii=False) + ':' + value + '}'


def valid_source(source, request):
    if source is None:
        return True
    return (isinstance(source, dict) and source.keys() == _SOURCE_FIELDS and source['field'] == request['field']
            and all(type(source[key]) is int for key in ('request_message_id', 'message_id', 'revision_message_id'))
            and 0 < source['request_message_id'] < source['message_id'] < source['revision_message_id']
            and value_literal(source['content'], request['field']) is not None)
