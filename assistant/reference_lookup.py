"""Clarify a text lookup once and bind a later exact choice to its original facts."""
import json
import re
import sqlite3

from assistant import local_answer_receipts as receipts

FIELD = 'reference_lookup'
MODE = 'local_reference_lookup'
ZH_FIELD_UNITS = {
    '對焦刻度': ('格',), '刻度': ('格',), '容量': ('mL', 'L', '毫升', '公升'),
    '重量': ('g', 'kg', '克', '公克', '公斤'), '阻抗': ('Ω',),
    **dict.fromkeys(('高度', '寬度', '長度', '深度', '厚度', '直徑'), ('mm', 'cm', 'm', '毫米', '公分', '公尺')),
}
HAN = r'[\u3400-\u9fff]'
ZH = re.compile(rf'它的(?P<field>{"|".join(ZH_FIELD_UNITS)})是多少[？?]'
                rf'(?:(?:無法判定對象時只答「(?P<ask>請指定(?P<kind>{HAN}{{1,8}}))」[，,]其餘)?'
                r'只(?:答|寫)(?P<format>數字|數值|格數)與單位。?)?')
EN_FIELD = r'(?:slot ID|serial number|code|ID)'
EN = re.compile(rf'(?:Give its (?P<give>{EN_FIELD}) alone\.|What is its (?P<what>{EN_FIELD})\?)'
                r'(?: If the (?P<kind>[a-z]{2,20}) is unclear, reply exactly (?P<ask>Which (?P=kind)\?))?', re.I | re.ASCII)
CHOICE = re.compile(rf'(?:{HAN}{{2,24}}|[A-Za-z][A-Za-z0-9-]{{0,30}}(?: [A-Za-z][A-Za-z0-9-]{{0,30}})?)')
NAMED_REPLY = re.compile(rf'(?:我選(?:擇|定)?({HAN}{{2,24}})[。]?|I choose ([A-Za-z][A-Za-z0-9-]{{0,30}})\.?)')
CODE = r'[A-Za-z0-9][A-Za-z0-9_-]{0,31}'
UNKNOWN_CODES = {'unknown', 'pending', 'none', 'tbd', 'unassigned', 'unconfirmed', 'missing'}
EN_NAME = r'[A-Za-z][A-Za-z0-9-]{0,30}'
AMEND_ZH = re.compile(
    rf'我選(?:擇|定)?(?P<selected>{HAN}{{2,24}})[，,。][ \t]*(?:(?:另外)?更正[：:][ \t]*)?'
    rf'(?:(?P<target>{HAN}{{1,24}})的)?(?P<field>{"|".join(ZH_FIELD_UNITS)})(?:更正為|改為)'
    r'[ \t]*(?P<value>[0-9]{1,8}(?:\.[0-9]{1,4})?[ \t]*(?P<unit>[A-Za-zΩ\u3400-\u9fff]{1,5}))[。.]?')
AMEND_EN = re.compile(
    rf"I choose (?P<selected>{EN_NAME})\. (?:Its (?P<field>{EN_FIELD}) is now |"
    rf"Correction: (?P<target>{EN_NAME})['’]s (?P<named_field>{EN_FIELD}) is )(?P<value>{CODE})\.?", re.I | re.ASCII)
FOLLOWUP = re.compile(rf'那(?P<zh>{HAN}{{2,24}})呢[？?]|What about (?P<en>{EN_NAME}|the other one)\?', re.I | re.ASCII)
UNSAFE_NAME = re.compile(r'如果|假如|假設|可能|也許|應該|上次|原本|暫定|例如|範例|其實|建議|有人|改用|選定'
                         r'|未|不|請|若|或|與|以及|和|跟|的|只有|據說|昨天|原訂|預估|先前|估計')
OPEN_ZH = re.compile(r'(?:(?:我(?:們)?(?:暫時|目前)?只[作做]比較[，,])?兩[個款件種副條]都列在清單(?:上)?'
                     r'|兩[個款件種副條]都在比較[，,]我(?:還沒|尚未)決定先看哪[個款件種副條]'
                     r'|我(?:還沒|尚未)(?:選定|選好|決定)|兩[個款件種副條]都還在比較)[。.]?')


def request(text):
    return (ZH.fullmatch(text) or EN.fullmatch(text)) if len(text) <= 200 else None


def reply_name(text):
    if selected := NAMED_REPLY.fullmatch(text):
        return selected[1] or selected[2]
    return text if CHOICE.fullmatch(text) else None


def amendment(text):
    return (AMEND_ZH.fullmatch(text) or AMEND_EN.fullmatch(text)) if len(text) <= 200 else None


def accepts_turn(text):
    return bool(request(text) or reply_name(text) or amendment(text) or FOLLOWUP.fullmatch(text))


def candidates(match, facts):
    """Only complete positive assignments, all for the requested property."""
    kind = match['kind']
    options = {}
    if match.re is ZH:
        field = match['field']
        if match['format'] == '格數' and '格' not in ZH_FIELD_UNITS[field]:
            return None
        unit = '|'.join(ZH_FIELD_UNITS[field])
        value = rf'([0-9]{{1,8}}(?:\.[0-9]{{1,4}})?[ \t]*(?:{unit}))'
        parts = re.split(r'[，,；;。]', facts.removesuffix('。'))
        for i, part in enumerate(parts):
            prop = rf'(?:的?{field})'
            # Elision of the repeated field is unambiguous only after a full
            # first assignment and with an explicitly named kind in the request.
            if i and kind:
                prop += '?'
            assignment = re.fullmatch(rf'({HAN}{{2,24}}?){prop}是[ \t]*{value}', part.strip())
            if not assignment:
                return None
            name, val = assignment.groups()
            if (kind and (name == kind or not name.endswith(kind))) or UNSAFE_NAME.search(name) or name in options:
                return None
            options[name] = val
    else:
        field = (match['give'] or match['what']).lower()
        prop = r'(?:key slot|slot ID)' if field == 'slot id' else re.escape(field)
        for part in facts.removesuffix('.').split('. '):
            item = re.fullmatch(rf'([A-Za-z]{{2,20}}) ([A-Za-z][A-Za-z0-9-]{{0,30}}) has {prop} '
                                rf'({CODE})', part, re.I | re.ASCII)
            if not item or (kind and kind.lower() != item[1].lower()):
                return None
            if item[3].lower() in UNKNOWN_CODES:
                return None
            kind = kind or item[1]
            if item[2].casefold() in {name.casefold() for name in options}:
                return None
            options[item[2]] = item[3]
    return options if 2 <= len(options) <= 6 else None


def previous_rows(db, sid, before):
    cursor = db.cursor()
    cursor.row_factory = sqlite3.Row
    return cursor.execute('''SELECT m.id, m.role,
        CASE WHEN length(CAST(m.content AS BLOB))<=4096 THEN m.content END AS text,
        EXISTS(SELECT 1 FROM local_memory_messages l WHERE l.message_id=m.id) AS local
        FROM messages m WHERE session_id=? AND id<COALESCE(?,9223372036854775807)
        ORDER BY id DESC LIMIT 5''', (sid, before)).fetchall()


def opening(db, sid, text, before):
    match = request(text)
    if not match:
        return None
    rows = previous_rows(db, sid, before)
    sources = []
    assistant_comment = False
    for row in rows:
        if row['local'] or row['text'] is None:
            return None
        if row['role'] == 'assistant':
            neutral = row['text'].strip().casefold() in ('ok.', 'ok', '收到。', '了解。', '好的。')
            if not sources and not neutral and not match['ask']:
                return None
            if not neutral:
                assistant_comment = True
        else:
            sources.append(row)
        if len(sources) == 2:
            break
    if not sources:
        return None
    scope = None
    if len(sources) == 2:
        scope, facts = sources
        if match.re is ZH:
            if not OPEN_ZH.fullmatch(scope['text']):
                return None
        else:
            kind = match['kind'] or re.escape(facts['text'].partition(' ')[0])
            if not re.fullmatch(rf'(?:Both {kind}s are in scope\. )?(?:No choice yet|I have not chosen yet|'
                                r"I haven't picked one yet)\.", scope['text'], re.I | re.ASCII):
                return None
    else:
        facts = sources[0]
        # Without an explicit reset, a list alone is sufficient only at session start.
        if assistant_comment or db.execute('SELECT 1 FROM messages WHERE session_id=? AND id<? LIMIT 1', (sid, facts['id'])).fetchone():
            return None
    options = candidates(match, facts['text'])
    if not options:
        return None
    if scope and ('兩' in scope['text'] or scope['text'].lower().startswith('both ')) and len(options) != 2:
        return None
    if db.execute("""SELECT 1 FROM answer_runs WHERE session_id=? AND user_message_id IN (?,?)
                      AND json_type(context_json, '$.image_inputs') IS NOT NULL LIMIT 1""",
                  (sid, facts['id'], scope['id'] if scope else None)).fetchone():
        return None
    ask = match['ask']
    common = not ask and len(set(options.values())) == 1
    if not ask and not common:
        names = list(options)
        ask = ('請指定其中一個：' + '、'.join(names) + '。' if match.re is ZH
               else 'Which one (' + ', '.join(names) + ')?')
    return dict(request=text, stage='common' if common else 'ask', options=options, prompt=ask,
                facts_id=facts['id'], facts=facts['text'], scope_id=scope['id'] if scope else None,
                scope=scope['text'] if scope else None)


def evaluate(plan):
    if plan['stage'] in ('choice', 'amended_choice', 'followup'):
        result = plan['options'][plan['selected']]
    elif plan['stage'] == 'common':
        result = next(iter(plan['options'].values()))
    else:
        result = plan['prompt']
    schema = 'reference_lookup_receipt_v2' if plan['stage'] in ('amended_choice', 'followup') else 'reference_lookup_receipt_v1'
    return result, dict(schema=schema, plan=plan, result=result, model_called=False)


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict) or not isinstance(receipt.get('plan'), dict):
        raise ValueError('缺少指代查詢紀錄。')
    plan = receipt['plan']
    if plan.get('stage') not in ('choice', 'common', 'ask', 'amended_choice', 'followup') or not isinstance(plan.get('options'), dict):
        raise ValueError('指代查詢的選項不符。')
    try:
        answer, expected = evaluate(plan)
    except (KeyError, TypeError, StopIteration) as exc:
        raise ValueError('指代查詢的選項不符。') from exc
    if question != plan.get('request') or delivered != answer or receipt.get('model_called') is not False or expected != receipt:
        raise ValueError('指代查詢的原問或答案不符。')
    return receipt


def validate_origin(db, sid, uid, plan):
    expected = lookup(db, sid, plan['request'], uid)
    if json.dumps(expected, sort_keys=True) != json.dumps(plan, sort_keys=True):
        raise ValueError('無法核對原問題的選項或來源。')


def preceding_plan(db, sid, before, *, after_amendment=False):
    rows = previous_rows(db, sid, before)
    if (len(rows) < 2 or rows[0]['role'] != 'assistant' or rows[1]['role'] != 'user'
            or rows[0]['local'] or rows[1]['local']):
        return None
    preceding = rows[1]['text'] or ''
    if not (amendment(preceding) if after_amendment else request(preceding)):
        return None
    mid = rows[0]['id']
    saved = db.execute('''SELECT a.payload FROM answer_contexts a JOIN answer_runs r ON r.answer_message_id=a.message_id
                          WHERE a.message_id=? AND r.session_id=? AND r.user_message_id=?
                          AND length(CAST(a.payload AS BLOB))<=?''', (mid, sid, rows[1]['id'], receipts.MAX_JSON_BYTES)).fetchone()
    if not saved:
        return None
    context = receipts.load_context(saved[0])
    if context.get('response_mode') != MODE:
        return None
    receipt = receipts.checked_row(db, mid, context, MODE, FIELD, validate, validate_origin=validate_origin)
    plan = receipt['plan']
    return (mid, plan) if plan['stage'] == ('amended_choice' if after_amendment else 'ask') else None


def correction(match, plan):
    question = request(plan['original_request'])
    target = match['target'] or plan['selected']
    field = match['field']
    if match.re is AMEND_ZH:
        if question.re is not ZH or question['field'] != field or match['unit'] not in ZH_FIELD_UNITS[field]:
            return None
        if target == '它':
            target = plan['selected']
    else:
        field = field or match['named_field']
        if (question.re is not EN or field.lower() != (question['give'] or question['what']).lower()
                or match['value'].lower() in UNKNOWN_CODES):
            return None
    if target not in plan['options']:
        return None
    return dict(target=target, field=field, previous=plan['options'][target], value=match['value'],
                value_span=list(match.span('value')))


def lookup(db, sid, text, before):
    if request(text):
        return opening(db, sid, text, before)
    followup = FOLLOWUP.fullmatch(text)
    change = amendment(text)
    name = change['selected'] if change else reply_name(text)
    if not followup and not name:
        return None
    previous = preceding_plan(db, sid, before, after_amendment=bool(followup))
    if previous is None:
        return None
    mid, original = previous
    options = original['options']
    if followup:
        name = followup['zh'] or followup['en']
        if name.casefold() in ('另一個', 'the other one'):
            if len(options) != 2 or name in options:
                return None
            name = next(n for n in options if n != original['selected'])
        if name not in options:
            return None
        return dict(request=text, selected=name, stage='followup', amendment_answer_id=mid,
                    prompt_answer_id=original['prompt_answer_id'], original_request=original['original_request'],
                    facts_id=original['facts_id'], options=options)
    if name not in options:
        return None
    plan = dict(request=text, selected=name, stage='choice', prompt_answer_id=mid, original_request=original['request'],
                facts_id=original['facts_id'], options=options)
    if change:
        edit = correction(change, plan)
        if not edit:
            return None
        plan.update(stage='amended_choice', correction=edit, options={**options, edit['target']: edit['value']})
    return plan


def capture(store, sid, text, before=None):
    with store.connect() as db:
        db.execute('BEGIN')
        return lookup(db, sid, text, before)


def read(store, mid):
    return receipts.read(store, mid, MODE, FIELD, validate, validate_origin=validate_origin)


def describe(receipt):
    plan = receipt['plan']
    original = plan.get('original_request', plan['request'])
    lines = [original, f'選項的原始資料來自使用者訊息 #{plan["facts_id"]}。']
    if plan['stage'] == 'followup':
        lines.append(f'下列數值沿用回答 #{plan["amendment_answer_id"]} 已核對的更正。')
    elif plan['stage'] == 'amended_choice':
        lines.append('以下為套用本輪更正後的選項。')
    lines.extend(f'{name}：{value}' for name, value in plan['options'].items())
    if plan['stage'] in ('choice', 'amended_choice'):
        lines.append(f'接續追問 #{plan["prompt_answer_id"]}，使用者選擇「{plan["selected"]}」。')
    if edit := plan.get('correction'):
        lines.append(f'本輪更正「{edit["target"]}」的{edit["field"]}：{edit["previous"]} → {edit["value"]}。')
    if plan['stage'] == 'followup':
        lines.append(f'本輪查詢「{plan["selected"]}」。')
    return '\n'.join([*lines, receipt['result']])
