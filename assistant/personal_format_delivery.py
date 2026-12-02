"""Deliver literal personal preferences in a declared format and work scope."""
import csv
import io
import re
from typing import NamedTuple

from . import local_answer_receipts
from .goal_guidance_sources import standalone_clauses


POLICY = 'personal_confirmation_format_v1'
REPLY_POLICY = 'personal_confirmation_format_reply_v1'
CHOICE_POLICY = 'personal_confirmation_format_choice_v1'
CHOICE_REPLY_POLICY = 'personal_confirmation_format_choice_reply_v1'
HANDOFF_REPLY_POLICY = 'personal_confirmation_handoff_reply_v1'
OPENING_POLICIES = (POLICY, CHOICE_POLICY)
REPLY_POLICIES = (REPLY_POLICY, CHOICE_REPLY_POLICY, HANDOFF_REPLY_POLICY)
POLICIES = (*OPENING_POLICIES, *REPLY_POLICIES)
MAX_CHOICES = 8
MAX_MESSAGES = 48
MAX_BYTES = 16_384
ERROR = '個人設定交付的格式、來源或對話範圍不符。'
PARENT_CHANGED = '待回覆的交付問題已變更。請核對原本的欄位或工作後再送出。'
CHOICES_CHANGED = '候選的來源或順序已變更。請重新查詢後再選擇。'
_TONE = r'(?:平常|平時|日常)(?:回覆方式|說話方式|語氣|回覆風格)'
_TRAINING = r'(?:長期|原定)(?:訓練|微調)方案'
_TOPIC = rf'(?:{_TONE}|{_TRAINING})'
_KEY = r'[A-Za-z_][A-Za-z0-9_]{0,31}'
_WORK = r'[\u3400-\u9fffA-Za-z0-9_ -]{2,32}?'
_LABEL = r'[\u3400-\u9fffA-Za-z_][\u3400-\u9fffA-Za-z0-9_]{0,24}'
_CSV = re.compile(
    rf'(?:換班報表|交接報表|值班交接)(?:要|請)(?:登錄|填入|填寫)我(?:自己)?的(?P<topic>{_TOPIC})。'
    rf'(?:請)?只(?:回|交|輸出)一列[ \t]*CSV[，,][ \t]*兩欄依序為[ \t]*(?P<key>{_KEY})[、，,][ \t]*'
    r'我(?:先前|原先|已)(?:核准|確認|定案)的(?:完整)?(?:措辭|原句|原文)。'
    r'(?:欄間用半形逗號[，,][ \t]*)?(?:不附|不要加)表頭(?:或|及|和)說明[。.]?')
_LINE = re.compile(
    rf'(?:請)?(?:編|留|交|輸出)一行交接文字[，,][ \t]*用「(?P<key>{_LABEL})=內容」[，,][ \t]*'
    rf'只填(?:這次|本次)(?P<work>{_WORK})應採用的完整方案。(?:不要列|不附)歷史(?:或|及|和)解釋[。.]?')
_VALUE = r'「(?P<value>(?:[^「」\r\n\x00]|「[^「」\r\n\x00]*」)+)」'
_REPLY = re.compile(
    rf'(?:我確認[，,]?[ \t]*)?(?:(?:這次|本次)(?:「(?P<scope>[^「」\r\n\x00]{{1,32}})」)?|就)'
    rf'(?:填|用|採用){_VALUE}[。.!！]?')
_NUMBERS = dict(zip('一二三四五六七八12345678', (*range(1, 9), *range(1, 9)), strict=True))
_ORDINAL = re.compile(
    r'(?:請)?(?:(?:這次|本次)「(?P<scope>[^「」\r\n\x00]{1,32})」)?'
    r'(?:我選|選擇|選|用|採用)?第[ \t]*(?P<position>[一二三四五六七八1-8])[ \t]*(?:個|筆|項)[。.!！]?')
_LONG = re.compile(rf'我(?:自己)?的(?P<topic>{_TOPIC})已(?:正式)?(?:核准|確認|核定|定案)為{_VALUE}')
_WITHDRAW_LONG = re.compile(rf'我撤回(?:自己)?的?(?P<topic>{_TOPIC})|我的(?P<named>{_TOPIC})已撤回')
_LEAD = r'(?:另外[，,][ \t]*)?'
_OVERRIDE = re.compile(
    rf'{_LEAD}(?:這次|本次)(?P<work>{_WORK})已(?:正式)?(?:核准|確認|核定)(?:暫用|改用|採用){_VALUE}'
    r'[，,][ \t]*只適用(?:這次|本次)')
_PROPOSAL = re.compile(
    rf'{_LEAD}(?:這次|本次)(?P<work>{_WORK})(?:僅提議|暫議|提議)(?:暫用|改用|採用){_VALUE}'
    r'(?:[，,][ \t]*(?:尚未核准|尚未定案))?')
_EXPIRED = re.compile(rf'{_LEAD}{_VALUE}上次(?P<work>{_WORK})才適用[，,][ \t]*已結束')
_CLEAR = re.compile(
    rf'{_LEAD}(?:這次|本次)(?P<work>{_WORK})的單次例外已撤回[，,][ \t]*沿用長期定案')
_KEEP = re.compile(r'(?:這次|本次)沿用長期定案')
_OWN_CUE = re.compile(rf'我[^「」\r\n]{{0,18}}(?P<topic>{_TOPIC})')
_BOUNDARY = r'(?=的|已|尚|仍|要|想|改|不|需|只|暫|提|應|撤|[，,]|$)'
_BREAK = re.compile(r'[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]')
_QUESTIONS = {
    'missing': '找不到已確認的原句。請提供要填入的完整原句。',
    'withdrawn': '原本的設定已撤回。請提供這次可用的確認原句。',
    'ambiguous': '目前有多個確認版本。請提供這次要採用的原句。',
    'unverified': '還無法核對這次適用的設定。請確認這次要採用的原句。',
    'multiline': '確認原句含換行。請確認要保留原文換行，還是改用你指定的單行版本。',
}


class Contract(NamedTuple):
    format: str
    key: str
    topic: str
    work: str | None = None


class Reply(NamedTuple):
    scope: str | None
    value: str | None = None
    position: int | None = None


class Pending(NamedTuple):
    id: int
    opening: str
    contract: Contract
    original_user: int
    choices: list
    handoff: dict | None = None


def _topic(value):
    return 'tone' if re.fullmatch(_TONE, value) else 'training'


def parse(question):
    if not isinstance(question, str) or len(question) > 360:
        return None
    if match := _CSV.fullmatch(question):
        return Contract('csv', match['key'], _topic(match['topic']))
    if (match := _LINE.fullmatch(question)) and match['work'] == match['work'].strip():
        return Contract('line', match['key'], 'training', match['work'])
    return None


def reply(request):
    if not isinstance(request, str) or len(request) > 2100:
        return None
    if match := _ORDINAL.fullmatch(request):
        return Reply(match['scope'], position=_NUMBERS[match['position']])
    if (match := _REPLY.fullmatch(request)) and _usable_value(match['value']):
        return Reply(match['scope'], value=match['value'])
    return None


def _replies_to(match, contract):
    scope = match.scope
    if contract.format == 'settings_json':
        return scope == contract.key and match.position is None
    if scope is None:
        return True
    if contract.work:
        return scope == contract.work
    return scope == contract.key or (re.fullmatch(_TOPIC, scope) is not None and _topic(scope) == contract.topic)


def pending(db, sid, before=2**63 - 1, *, request=None, previous_fills=None):
    from . import confirmed_answer_read as confirmation

    match = reply(request) if request is not None else None
    if request is not None and match is None:
        return None
    row = db.execute('''SELECT m.id,m.role,r.user_message_id,
                         CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                         FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
                         LEFT JOIN answer_runs r ON r.answer_message_id=m.id
                         WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 1''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, before)).fetchone()
    if not row or row[1] != 'assistant' or row[3] is None:
        return None
    try:
        context = local_answer_receipts.load_context(row[3])
        if not isinstance(context, dict) or context.get('response_mode') != confirmation.MODE:
            return None
        receipt = context.get(confirmation.FIELD)
        plan = receipt.get('plan') if isinstance(receipt, dict) else None
        if not isinstance(plan, dict):
            return None
        handoff = plan.get('policy') in (confirmation._PERSONAL_HANDOFF_POLICY, HANDOFF_REPLY_POLICY)
        if handoff:
            fills = plan.get('fills', ())
            if (not confirmation.asks_handoff_missing(plan.get('opening', plan.get('request')))
                    or not isinstance(fills, (tuple, list)) or len(fills) >= 3
                    or previous_fills is not None and len(fills) != previous_fills):
                return None
        elif previous_fills is not None or plan.get('policy') not in OPENING_POLICIES or plan.get('state') == 'found':
            return None
        checked = local_answer_receipts.checked_row(
            db, row[0], context, confirmation.MODE, confirmation.FIELD, confirmation.validate,
            validate_origin=confirmation.validate_origin)['plan']
    except (ValueError, TypeError, KeyError):
        return None
    if handoff:
        item = confirmation.pending_handoff_item(checked)
        if item is None:
            return None
        contract = Contract('settings_json', item['key'], item['topic'])
    else:
        contract = parse(checked['request'])
    choices = checked.get('choices', [])
    if match is None or (_replies_to(match, contract) and
                         (match.position is None or match.position <= len(choices))):
        return Pending(row[0], checked['request'], contract, row[2], choices, checked if handoff else None)
    return None


def pending_view(db, sid):
    if result := pending(db, sid):
        contract = result.contract
        view = {'id': str(result.id), 'topic': contract.topic, 'work': contract.work,
                'key': contract.key, 'choices': len(result.choices)}
        if result.handoff is not None:
            view['format'] = contract.format
        return view
    return None


def choices_current(db, sid, pending_answer, through=None):
    from . import confirmed_answer_read as confirmation

    latest = confirmation._tip(db)
    revision = latest if through is None else through
    if revision > latest:
        return False
    observed = confirmation._capture_personal_format(
        db, sid, pending_answer.opening, pending_answer.original_user, revision, pending_answer.contract)
    return observed.get('choices') == pending_answer.choices


def capture_reply(db, sid, request, before, *, through=None, previous_fills=None):
    from . import confirmed_answer_read as confirmation

    result = pending(db, sid, before, request=request, previous_fills=previous_fills)
    if result is None:
        return None
    selected = reply(request)
    if result.handoff is not None:
        tip = confirmation._tip(db)
        if through is not None and not 0 <= through <= tip:
            return None
        plan = confirmation.capture_handoff_reply(db, result.handoff, request, before,
                                                   tip if through is None else through, selected.value)
        return {**plan, 'question_id': result.id}
    plan = {'policy': REPLY_POLICY, 'request': request, 'state': 'found', 'opening': result.opening,
            'question_id': result.id, 'source': {'id': before, 'quote': request}, 'answer': selected.value}
    if selected.position is not None:
        through = confirmation._tip(db) if through is None else through
        if not choices_current(db, sid, result, through):
            return None
        choice = result.choices[selected.position - 1]
        plan.update(policy=CHOICE_REPLY_POLICY, position=selected.position, choice=choice,
                    through=through, answer=choice['answer'])
    return plan


def _fact(state, source=None, answer=None):
    return {'state': state, 'source': source, 'answer': answer}


def _usable_value(value):
    return isinstance(value, str) and 1 <= len(value) <= 2000 and bool(value.strip()) and not _BREAK.search(value)


def _merge(events, old, allow_choices):
    if not events:
        return old
    event = events[-1]
    if any((row['state'], row['answer']) != (event['state'], event['answer']) for row in events[:-1]):
        ambiguous = _fact('ambiguous', event['source'])
        if allow_choices and all(row['state'] == 'found' and _usable_value(row['answer']) for row in events):
            options = {}
            for row in events:
                options.setdefault(row['answer'], {'answer': row['answer'], 'source': row['source'], 'record': None})
            if 2 <= len(options) <= MAX_CHOICES:
                ambiguous['choices'] = list(options.values())
        return ambiguous
    return event


def _events(contract, mid, text):
    defaults, work = [], []
    if parse(text.strip()):
        return defaults, work
    previous_expired = None
    clauses = standalone_clauses(text)
    # Quote boundaries are checked by the scanner. An incomplete statement
    # can make a relevant preference uncertain, but cannot act as authority.
    for _, clause, inquiry in clauses or [(0, text.strip(), True)]:
        expired, previous_expired = previous_expired, None
        source = {'id': mid, 'quote': clause}
        if not inquiry:
            if match := _LONG.fullmatch(clause):
                if _topic(match['topic']) == contract.topic:
                    defaults.append(_fact('found', source, match['value']))
                continue
            if match := _WITHDRAW_LONG.fullmatch(clause):
                if _topic(match['topic'] or match['named']) == contract.topic:
                    defaults.append(_fact('withdrawn', source))
                continue
            if match := _OVERRIDE.fullmatch(clause):
                if match['work'] == contract.work:
                    work.append(_fact('found', source, match['value']))
                continue
            if _PROPOSAL.fullmatch(clause):
                continue
            if match := _EXPIRED.fullmatch(clause):
                if match['work'] == contract.work:
                    previous_expired = source
                continue
            if match := _CLEAR.fullmatch(clause):
                if match['work'] == contract.work:
                    work.append(_fact('cleared', source))
                continue
            if expired and _KEEP.fullmatch(clause):
                work.append(_fact('cleared', {**source, 'expired': expired['quote']}))
                continue
        if (cue := _OWN_CUE.match(clause)) and _topic(cue['topic']) == contract.topic:
            defaults.append(_fact('unverified', source))
        if contract.work and re.match(rf'{_LEAD}(?:這次|本次){re.escape(contract.work)}{_BOUNDARY}', clause):
            work.append(_fact('unverified', source))
    return defaults, work


def capture(db, sid, request, before, through, contract, independent, *, allow_choices=True):
    rows = db.execute('''SELECT id, CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
                         FROM messages WHERE session_id=? AND role='user' AND id<?
                         AND id NOT IN (SELECT message_id FROM local_memory_messages)
                         ORDER BY id DESC LIMIT ?''', (MAX_BYTES, sid, before, MAX_MESSAGES + 1)).fetchall()
    baseline = _fact('unverified') if len(rows) > MAX_MESSAGES else None
    override = baseline if contract.work else None
    for mid, text in reversed(rows[:MAX_MESSAGES]):
        if text is None:
            baseline = _fact('unverified')
            override = baseline if contract.work else None
            continue
        defaults, work = _events(contract, mid, text)
        baseline = _merge(defaults, baseline, allow_choices)
        override = _merge(work, override, allow_choices)
    chosen = override if override and override['state'] != 'cleared' else baseline
    if chosen is None:
        chosen = _fact(independent['state'], answer=independent['answer'])
        if allow_choices and (choices := independent.get('choices')):
            chosen['choices'] = choices
        record = independent['record']
    else:
        record = None
    state, answer = chosen['state'], chosen['answer']
    if state == 'found' and (_BREAK.search(answer) or len(answer) > 2000 or not answer.strip()):
        state = 'multiline' if _BREAK.search(answer) else 'unverified'
    plan = {'policy': POLICY, 'request': request, 'through': through, 'state': state, 'record': record,
            'answer': answer if state == 'found' else None, 'source': chosen['source'],
            'scope_source': override['source'] if override and override['state'] == 'cleared' else None}
    if ((choices := chosen.get('choices'))
            and len(_choice_output(choices).encode('utf-8')) <= local_answer_receipts.MAX_TEXT_BYTES):
        plan.update(policy=CHOICE_POLICY, choices=choices)
    return plan


def _choice_output(choices):
    lines = [f'{rank}. {row["answer"]} · {_choice_source(row)}' for rank, row in enumerate(choices, 1)]
    return '\n'.join(['這次要用哪個已確認版本？', *lines, '可回覆「選第 1 個」或提供這次要填的完整原句。'])


def output(plan):
    if plan['policy'] == HANDOFF_REPLY_POLICY:
        from . import confirmed_answer_read
        return confirmed_answer_read.handoff_json_output(plan)
    if plan['policy'] == CHOICE_POLICY:
        return _choice_output(plan['choices'])
    if plan['state'] != 'found':
        return _QUESTIONS[plan['state']]
    contract = parse(plan.get('opening', plan['request']))
    if contract.format == 'line':
        return f'{contract.key}={plan["answer"]}'
    stream = io.StringIO(newline='')
    csv.writer(stream, lineterminator='\n').writerow((contract.key, plan['answer']))
    return stream.getvalue().removesuffix('\n')


def _valid_source(source):
    return (source is None or isinstance(source, dict) and set(source) in ({'id', 'quote'}, {'id', 'quote', 'expired'})
            and type(source['id']) is int and 1 <= source['id'] < 2**63
            and all(isinstance(text, str) and 0 < len(text) <= MAX_BYTES
                    for key, text in source.items() if key != 'id'))


def _valid_record(record):
    return (isinstance(record, dict) and set(record) == {'id', 'revision', 'fingerprint'}
            and isinstance(record['id'], str) and bool(re.fullmatch('[a-f0-9]{32}', record['id']))
            and type(record['revision']) is int and record['revision'] >= 1
            and isinstance(record['fingerprint'], str) and bool(re.fullmatch('[a-f0-9]{64}', record['fingerprint'])))


def _valid_choice(choice):
    if (not isinstance(choice, dict) or set(choice) != {'answer', 'record', 'source'}
            or not _usable_value(choice['answer'])):
        return False
    record, source = choice['record'], choice['source']
    if record is not None:
        return source is None and _valid_record(record)
    return source is not None and _valid_source(source) and 'expired' not in source


def _choice_source(choice):
    if record := choice['record']:
        return f'確認紀錄 {record["id"][:8]} · 版本 {record["revision"]}'
    return f'使用者訊息 #{choice["source"]["id"]}'


def validate(plan, delivered, question):
    policy = plan['policy']
    if policy == HANDOFF_REPLY_POLICY:
        from . import confirmed_answer_read
        return confirmed_answer_read.validate_handoff_reply(plan, delivered, question)
    if policy in REPLY_POLICIES:
        contract, match = parse(plan.get('opening')), reply(question)
        source = plan.get('source')
        keys = {'policy', 'request', 'state', 'opening', 'question_id', 'source', 'answer'}
        if policy == CHOICE_REPLY_POLICY:
            keys |= {'position', 'choice', 'through'}
        if (set(plan) != keys
                or plan['request'] != question or plan['state'] != 'found'
                or not contract or not match or not _replies_to(match, contract)
                or not _valid_source(source) or source is None or set(source) != {'id', 'quote'}
                or source['quote'] != question or type(plan['question_id']) is not int
                or not 1 <= plan['question_id'] < source['id']):
            raise ValueError(ERROR)
        if policy == CHOICE_REPLY_POLICY:
            if (type(plan['position']) is not int or plan['position'] != match.position
                    or type(plan['through']) is not int or not 0 <= plan['through'] < 2**63
                    or not _valid_choice(plan['choice']) or plan['answer'] != plan['choice']['answer']):
                raise ValueError(ERROR)
        elif match.position is not None or plan['answer'] != match.value:
            raise ValueError(ERROR)
        if output(plan) != delivered:
            raise ValueError(ERROR)
        return
    keys = {'policy', 'request', 'through', 'state', 'record', 'answer', 'source', 'scope_source'}
    if policy == CHOICE_POLICY:
        keys.add('choices')
    if (set(plan) != keys
            or plan.get('request') != question or not parse(question)
            or type(plan['through']) is not int or not 0 <= plan['through'] < 2**63
            or not _valid_source(plan['source']) or not _valid_source(plan['scope_source'])):
        raise ValueError(ERROR)
    state, answer, record = plan['state'], plan['answer'], plan['record']
    if policy == CHOICE_POLICY:
        choices = plan['choices']
        if (state != 'ambiguous' or record is not None or not isinstance(choices, list) or not 2 <= len(choices) <= MAX_CHOICES
                or not all(_valid_choice(choice) for choice in choices)
                or any(choice in choices[:index] for index, choice in enumerate(choices))):
            raise ValueError(ERROR)
    if (not isinstance(state, str) or state not in ('found', *_QUESTIONS)
            or (not isinstance(answer, str) or not 1 <= len(answer) <= 2000 or _BREAK.search(answer)
                if state == 'found' else answer is not None)
            or (record is not None and (plan['source'] is not None or not _valid_record(record)))
            or output(plan) != delivered):
        raise ValueError(ERROR)


def source_detail(plan):
    if plan['policy'] == HANDOFF_REPLY_POLICY:
        from . import confirmed_answer_read
        return confirmed_answer_read.personal_json_notice(plan)
    details = []
    if source := plan['source']:
        details.append(f'來源 · 本對話使用者訊息 #{source["id"]}')
    if plan['policy'] in REPLY_POLICIES:
        details.append(f'接續追問 #{plan["question_id"]} · 本次交付')
    if plan['policy'] == CHOICE_REPLY_POLICY:
        details.append(f'選用第 {plan["position"]} 個 · {_choice_source(plan["choice"])}')
    if record := plan.get('record'):
        details.append(f'確認紀錄 {record["id"][:8]} · 版本 {record["revision"]}')
    if scope := plan.get('scope_source'):
        details.append(f'適用範圍 · 使用者訊息 #{scope["id"]} 確認沿用長期定案')
    return '\n'.join(details)
