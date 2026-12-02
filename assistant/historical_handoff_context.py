"""Supply native chat with verified past deliveries for an explicitly scoped comparison."""
import json
import re

from . import historical_handoff_read as history
from .context import _instruction_text
from .json_documents import Parser


FIELD = '歷史交付證據'
ERROR = '歷史交付證據與原提問的對話來源不符。'
METHOD = 'historical_handoff_clarification_v1'
GUIDANCE = (
    '\n歷史交付證據只適用於列出的工作及欄位。按各版次的原回覆提取歷史值。'
    '來源為 null 的版次沒有可核對的舊回覆，依本輪要求填 null，並只問這筆。'
    '目前定案依同一工作的有效使用者紀錄。現行紀錄、草稿與別的工作都不能填入歷史欄。'
)
_MAX_ROWS = 64
_MAX_BYTES = 4096
_MAX_CANDIDATES = 4
_PAST = re.compile(r'交過|交出去|舊交付|先前.*交付|當時.*交接|實際舊回覆')
_ACTIVE = re.compile(r'(?:現在|目前|現行)(?:的|正式)?(?:定案|核定|生效)')
_CHANGE = re.compile(r'(?:請|幫我)(?:正式)?(?:更正|撤回|改選|改為|改用|更新定案)|正式登錄為')
_POSSIBLE_CHANGE = re.compile(r'改成|改為|改用|改選|更正|撤回|撤銷|登錄|更新|'
                              r'我(?:已|正式)?(?:確認|核准|決定)|(?:定案|採用|核准)(?:為|成)|'
                              r'目前正式(?:使用|採用)|原本已確認為|(?:尚未|還沒)(?:決定|確認)|'
                              r'有兩(?:份|筆)(?:都還|仍)有效')
_LABELS = re.compile(
    rf'「(?P<left>{history._CHOICE})」[ \t、，,]*「(?P<right>{history._CHOICE})」[ \t、，,]*'
    r'「(?P<current>現在|目前|現行|現況|目前定案)」'
    r'(?:[ \t、，,]*「(?P<pending>待確認|須確認|請確認|要補的資料)」)?')
_HEADER = re.compile(
    rf'^(?:我)?(?:正式)?選(?:擇|定)?(?P<choice>「{history._CHOICE}」|{history._CHOICE})[。.][ \t]*'
    rf'(?P<work>「{history._NAME}」|{history._NAME})只交{history._ONE_LINE}[，,][ \t]*'
    rf'(?:欄名|欄位)「(?P<field>{history._NAME})」(?=$|[。，,；;\n])', re.I)


def requested_choices(question):
    if not isinstance(question, str) or len(question) > 480:
        return None
    visible = _instruction_text(question, mask_unclosed=True)
    labels = list(_LABELS.finditer(question))
    if (len(labels) != 1 or not re.search(r'\bJSON\b', visible, re.I)
            or not _PAST.search(visible) or not _ACTIVE.search(visible) or _CHANGE.search(visible)):
        return None
    left, right = labels[0]['left'], labels[0]['right']
    if left != right and left in visible and right in visible:
        return left, right
    return None


def read_only_request(question):
    return (requested_choices(question) is not None
            and not _POSSIBLE_CHANGE.search(_instruction_text(question, mask_unclosed=True)))


def _named_field(question, work, field):
    title = history._literal(work)
    named = re.match(rf'^[ \t]*(?:請)?(?:回到|關於|回顧|再看|整理)?[ \t]*{title}'
                     r'(?=這件|那件|這項|那項|的|[ \t，,。；;])', question)
    return named and re.search(rf'「{re.escape(field)}」|{re.escape(field)}'
                               r'(?=$|[ \t，,、。？；;]|和|跟|與|及|放|並|的)', question[named.end():])


def capture(db, sid, before, context, *, version=2, recent_only=False):
    question = context['current_request']
    choices = requested_choices(question)
    if choices is None:
        return None
    from .topic_window import FIELD as TOPIC_WINDOW

    since = context.get(TOPIC_WINDOW, 0)
    rows = db.execute('''SELECT id,role,CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
                         FROM messages WHERE session_id=? AND id>=? AND id<?
                         AND id NOT IN (SELECT message_id FROM local_memory_messages)
                         ORDER BY id DESC LIMIT ?''', (_MAX_BYTES, sid, since, before, _MAX_ROWS)).fetchall()[::-1]
    scopes = {}
    for (uid, role, request), (mid, reply_role, answer) in zip(rows, rows[1:]):
        if role != 'user' or reply_role != 'assistant' or not request or answer is None:
            continue
        if not (opening := _HEADER.match(request)):
            continue
        work, field, choice = opening['work'].strip('「」'), opening['field'], opening['choice'].strip('「」')
        if choice not in choices or not _named_field(question, work, field):
            continue
        source = history.capture_named_reply(db, sid, before, mid, work, field, max_bytes=_MAX_BYTES)
        if source is not None and source['request_message_id'] == uid:
            scopes.setdefault((work, field), {}).setdefault(choice, []).append(source)
    if len(scopes) != 1:
        return None
    (work, field), matches = next(iter(scopes.items()))
    recent = {row.get('message_id') for row in context.get('recent_conversation', ()) if not row.get('truncated')}
    versions = []
    for choice in choices:
        candidates = matches.get(choice, ())
        entry = {'版次': choice, '來源': candidates[0] if len(candidates) == 1 else None}
        if version == 2 and entry['來源'] is None:
            entry.update(候選數=len(candidates), 候選=list(candidates[:_MAX_CANDIDATES]))
        versions.append(entry)
    both_recent = all(entry['來源'] and entry['來源']['message_id'] in recent for entry in versions)
    if both_recent != recent_only:
        return None
    result = {'工作': work, '欄位': field, '版次': versions}
    if version == 2 and any(entry['來源'] is None for entry in versions):
        result['version'] = 2
    return result


def _question_for(entry):
    choice = entry['版次']
    count = entry['候選數']
    if count == 0:
        return f'能提供「{choice}」當時舊交付的回覆訊息編號嗎？'
    if count > _MAX_CANDIDATES:
        return f'「{choice}」查到 {count} 筆舊交付，這次要採用哪個回覆訊息編號？'
    candidates = [f'訊息 #{source["message_id"]}' for source in entry['候選']]
    return f'「{choice}」的舊交付要採用{"、".join(candidates[:-1])}還是{candidates[-1]}？'


def guidance(context):
    evidence = context.get(FIELD)
    if not evidence:
        return ''
    if evidence.get('version') != 2:
        return GUIDANCE
    guide = GUIDANCE + (
        '每個待確認版次有「追問」原句。使用者要求追問欄時，把原句放入該欄。'
        '直接用可回答的問句，保留列出的候選訊息編號。'
    )
    if sum(entry['來源'] is None for entry in evidence['版次']) > 1:
        guide += '歷史欄有多個缺口時，先把各缺口填 null，依原欄位順序只問第一個。'
    return guide


def model_evidence(evidence):
    if evidence.get('version') != 2:
        return evidence
    versions = []
    for entry in evidence['版次']:
        if entry['來源'] is not None:
            versions.append(entry)
            continue
        candidates = ([source['message_id'] for source in entry['候選']]
                      if entry['候選數'] <= _MAX_CANDIDATES else [])
        versions.append({'版次': entry['版次'], '來源': None,
                         '候選訊息': candidates, '追問': _question_for(entry)})
    return {'工作': evidence['工作'], '欄位': evidence['欄位'], '版次': versions}


def pending_delivery(context, raw):
    evidence = context.get(FIELD)
    if not evidence or evidence.get('version') != 2 or not isinstance(raw, str) or len(raw.splitlines()) != 1:
        return None
    question = context['current_request']
    labels = _LABELS.search(question)
    if not labels or not labels['pending'] or not re.search(r'\bnull\b', _instruction_text(question, mask_unclosed=True), re.I):
        return None
    pending = [entry for entry in evidence['版次'] if entry['來源'] is None]
    if not pending:
        return None
    try:
        parser = Parser(raw, None)
        result = parser.parse()
    except (ValueError, RecursionError):
        return None
    if (result.kind != 'object' or parser.space(result.end) != len(raw)
            or [name for name, _ in result.children] != [labels[k] for k in ('left', 'right', 'current', 'pending')]):
        return None
    fields = dict(result.children)
    current_kinds = ('string', 'number', 'boolean', 'null') if len(pending) > 1 else ('string', 'number', 'boolean')
    if (any(fields[entry['版次']].kind != 'null' for entry in pending)
            or fields[labels['current']].kind not in current_kinds
            or fields[labels['pending']].kind not in ('string', 'null')):
        return None
    for known in evidence['版次']:
        if known['來源'] is not None:
            literal = history.value_literal(known['來源']['content'], evidence['欄位'])
            expected = Parser(literal, None).parse()
            actual = fields[known['版次']]
            if (actual.kind, actual.value) != (expected.kind, expected.value):
                return None
    return pending, labels, fields


def clarify_delivery(context, raw):
    if not (parsed := pending_delivery(context, raw)):
        return None
    pending, labels, fields = parsed
    leaf = fields[labels['pending']]
    clarification = _question_for(pending[0])
    if leaf.value == clarification:
        return None
    return raw[:leaf.start] + json.dumps(clarification, ensure_ascii=False) + raw[leaf.end:]


def validate_origin(db, sid, before, context):
    evidence = context.get(FIELD)
    if (not isinstance(evidence, dict) or evidence.get('version', 1) not in (1, 2)
            or capture(db, sid, before, context, version=evidence.get('version', 1)) != evidence):
        raise ValueError(ERROR)


def _saved_request(db, mid, context):
    from .local_answer_receipts import load_context

    rows = db.execute('''SELECT m.session_id,m.role,u.id,u.content,u.role,u.session_id,r.status,r.session_id,r.context_json,
                         CASE WHEN length(CAST(m.content AS BLOB))<=? THEN m.content END
                         FROM answer_runs r JOIN messages m ON m.id=r.answer_message_id
                         JOIN messages u ON u.id=r.user_message_id WHERE m.id=? LIMIT 2''', (_MAX_BYTES, mid)).fetchall()
    if len(rows) != 1:
        raise ValueError(ERROR)
    sid, role, uid, question, user_role, user_sid, state, run_sid, raw, answer = rows[0]
    initial = load_context(raw)
    if (role != 'assistant' or user_role != 'user' or state != 'succeeded' or not sid == user_sid == run_sid
            or uid >= mid or context.get('current_request') != question or not isinstance(initial, dict)
            or initial.get(FIELD) != context.get(FIELD)):
        raise ValueError(ERROR)
    return sid, uid, initial, answer


def validate_saved(db, mid, context):
    sid, uid, _, _ = _saved_request(db, mid, context)
    validate_origin(db, sid, uid, context)


def saved_recent_read(db, mid, context):
    from .topic_window import FIELD as TOPIC_WINDOW

    sid, uid, initial, answer = _saved_request(db, mid, context)
    recent = initial.get('recent_conversation')
    if (not isinstance(recent, list) or recent != context.get('recent_conversation')
            or initial.get(TOPIC_WINDOW) != context.get(TOPIC_WINDOW)
            or not answer or len(answer.splitlines()) != 1):
        return False
    evidence = capture(db, sid, uid, context, recent_only=True)
    if evidence is None:
        return False
    labels = _LABELS.search(context['current_request'])
    order = [labels[name] for name in ('left', 'right', 'current', 'pending') if labels[name] is not None]
    try:
        parser = Parser(answer, None)
        result = parser.parse()
    except (ValueError, RecursionError):
        return False
    if (result.kind != 'object' or parser.space(result.end) != len(answer)
            or [name for name, _ in result.children] != order):
        return False
    fields = dict(result.children)
    if (fields[labels['current']].kind not in ('string', 'number', 'boolean', 'null')
            or (labels['pending'] and fields[labels['pending']].kind != 'null')):
        return False
    for entry in evidence['版次']:
        source = entry['來源']
        copies = [row for row in recent if row.get('message_id') == source['message_id']]
        if (len(copies) != 1 or copies[0].get('truncated') is not False or copies[0].get('role') != 'assistant'
                or copies[0].get('content') != source['content']):
            return False
        expected = Parser(history.value_literal(source['content'], evidence['欄位']), None).parse()
        actual = fields[entry['版次']]
        if (actual.kind, actual.value) != (expected.kind, expected.value):
            return False
    return True
