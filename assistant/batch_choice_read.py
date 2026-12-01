"""Read an explicit batch decision at the requested point in its lifecycle."""
import json
import re
from decimal import Context, Decimal, localcontext
from fractions import Fraction

from . import exact_math, json_statistics, local_answer_receipts


MODE = 'local_batch_choice_read'
FIELD = 'batch_choice_read'
SCHEMA = 'batch_choice_read_v1'
SPOKEN_SCHEMA = 'batch_choice_read_spoken_v1'
QUESTION_SCHEMA = 'batch_choice_read_question_v1'
REPLY_SCHEMA = 'batch_choice_read_reply_v1'
OCCURRENCES_SCHEMA = 'batch_choice_read_occurrences_v1'
SELECTED_SCHEMA = 'batch_choice_read_selected_occurrence_v1'
CONFIRMATION_SCHEMA = 'batch_choice_read_confirmed_value_v1'
MULTI_SCHEMA = 'batch_choice_read_multi_json_v1'
PAIRED_HISTORY_SCHEMA = 'batch_choice_read_paired_history_v1'
MULTI_CONFIRMATION_SCHEMA = 'batch_choice_read_multi_confirmed_value_v1'
MULTI_REVISION_SCHEMA = 'batch_choice_read_multi_revision_v1'
MULTI_WITHDRAWAL_SCHEMA = 'batch_choice_read_multi_withdrawal_v1'
INVALID = '批次決定與保存時的來源不符。'
PARENT_CHANGED = '這項批次查閱的待確認問題已變更，請重新載入對話。'
SCOPE_CONFLICT = '補答和原查閱已確認的批名或時點不同。要改查另一個範圍，請另送完整查閱問題。'
OCCURRENCE_CHANGED = '這個編號不在該次追問核對的開批或結案紀錄中，請查對編號。'
WITHDRAWAL_CHANGED = '原批次已結案、重新開批或定案已變更。請重新查閱該批及欄位。'
MULTI_CHANGED = '其他欄位的有效來源已變更。請重新查閱這批的欄位，再核定待補值。'
REVISION_CHANGED = '批次或欄位的有效來源已變更。請先重新查閱最新 JSON，再送出更正。'
MAX_ID = 2**63 - 1
_NAME = r'[^「」\x00-\x1f\x7f]{1,64}'
_VALUE = r'[^「」\x00-\x1f\x7f]{1,100}'
_BATCH = rf'「(?P<batch>{_NAME})」'
_FIELD = rf'「(?P<field>{_NAME})」'
_REQUEST = re.compile(rf'(?:請)?(?:填|查閱|回查){_BATCH}(?P<scope>本批|結案時)的{_FIELD}'
                      r'[，,][ \t]*(?:請)?只(?:交|回|寫|填)(?:原文|名稱|代碼|編號)[。.]?')
_FIELDS = rf'「{_NAME}」(?:(?:、|與|和)「{_NAME}」){{1,5}}'
_TYPE = rf'「({_NAME})」[ \t]*須為[ \t]*JSON[ \t]*(數字|字串)'
_SUM = rf'另加「({_NAME})」為({_FIELDS})之和'
_TYPE_CLAUSE = re.compile(_TYPE, re.I)
_SUM_CLAUSE = re.compile(_SUM)
_MULTI = re.compile(rf'(?:請)?查閱{_BATCH}(?P<scope>本批|結案時)的'
                    rf'(?P<fields>{_FIELDS})[，,][ \t]*只(?:交|回)一行[ \t]*JSON'
                    rf'(?P<types>(?:[。.]\s*{_TYPE}){{0,6}})(?:[。.]\s*(?P<sum>{_SUM}))?[。.]?', re.I)
_PAIRED_HISTORY = re.compile(
    rf'(?:請)?(?:查閱|回查|比較){_BATCH}(?:結案時|結案當時)的{_FIELD}'
    r'(?:和|與|及)目前(?:的)?長期預設[，,][ \t]*只(?:交|回)一行[ \t]*JSON[。.]'
    r'[ \t]*缺值填[ \t]*null[。.]?', re.I
)
_CLOSING_RECORD = re.compile(
    rf'{_BATCH}結案[ \t]+#(?P<close>[1-9][0-9]{{0,18}})[ \t]+的{_FIELD}'
    rf'(?:實際採用「(?P<value>{_VALUE})」|沒有採用值)[。.]?'
)
_MULTI_SCHEMAS = {MULTI_SCHEMA, MULTI_CONFIRMATION_SCHEMA, MULTI_REVISION_SCHEMA, MULTI_WITHDRAWAL_SCHEMA}
_READY_STATES = {'adopted', 'default'}
_BATCH_NAME = rf'(?P<batch>「{_NAME}」|[\u3400-\u9fffA-Za-z0-9_-]{{1,39}}批)'
_FIELD_NAME = rf'(?P<field>「{_NAME}」|[\u3400-\u9fffA-Za-z0-9 _./-]{{2,64}}?)'
_NOW = r'現在|目前|本批|這批|現行'
_INTRO = r'(?:請問|想知道)?[ \t]*'
_WHICH = r'哪(?:一個|個|一種|種)'
_END = r'(?:呢)?[？?]?'
_SPOKEN = (
    re.compile(rf'{_INTRO}{_BATCH_NAME}[ \t]*(?P<scope>結案當時|結案時|{_NOW})[ \t]*'
               rf'(?:採用|使用|用)的{_FIELD_NAME}(?:是什麼|是{_WHICH}|用的是什麼){_END}'),
    re.compile(rf'{_INTRO}(?P<scope>現在|目前|現行)[ \t]*{_BATCH_NAME}[ \t]*'
               rf'(?:本批|這批)?(?:採用|使用|用){_WHICH}{_FIELD_NAME}{_END}'),
    re.compile(rf'{_INTRO}{_BATCH_NAME}[ \t]*(?P<scope>結案當時|結案時|{_NOW})[，,]?[ \t]*'
               rf'{_FIELD_NAME}(?:採用的是|用的是){_WHICH}{_END}'),
)
_WITHOUT_TIME = (
    re.compile(rf'{_INTRO}{_BATCH_NAME}[ \t]*(?:採用|使用|用)的{_FIELD_NAME}(?:是什麼|是{_WHICH}){_END}'),
    re.compile(rf'{_INTRO}{_BATCH_NAME}[ \t]*(?:採用|使用|用){_WHICH}{_FIELD_NAME}{_END}'),
)
_REPLY_PREFIX = r'(?:接續批次查閱[ \t]+#(?P<reference>[1-9][0-9]{0,18})[，,][ \t]*)?'
_REPLY_SCOPE_VALUE = rf'(?:查|看)?(?P<scope>結案當時|結案時|{_NOW})'
_REPLY_BATCH_VALUE = rf'(?:(?:批名|批次)(?:是|為)|是)?{_BATCH_NAME}'
_REPLY_TIME = re.compile(rf'{_REPLY_PREFIX}{_REPLY_SCOPE_VALUE}[。.]?')
_REPLY_BATCH = re.compile(rf'{_REPLY_PREFIX}{_REPLY_BATCH_VALUE}[。.]?')
_REPLY_BOTH = (
    re.compile(rf'{_REPLY_PREFIX}{_REPLY_BATCH_VALUE}[，,][ \t]*{_REPLY_SCOPE_VALUE}[。.]?'),
    re.compile(rf'{_REPLY_PREFIX}{_REPLY_SCOPE_VALUE}[，,][ \t]*{_REPLY_BATCH_VALUE}[。.]?'),
)
_FORMAL_VALUE = '正式核定為「'
_REPLY_DECISION = re.compile(rf'{_REPLY_PREFIX}{_FORMAL_VALUE}(?P<value>{_VALUE})」[。.]?')
_REPLY_REVISION = re.compile(rf'(?:更正這份批次[ \t]*JSON|更正批次[ \t]*JSON[ \t]+#(?P<reference>[1-9][0-9]{{0,18}}))'
                            rf'[ \t]*的{_FIELD}為「(?P<value>{_VALUE})」[，,][ \t]*沿用原規格重算[。.]?', re.I)
_REPLY_WITHDRAWAL = re.compile(rf'(?:撤回這份批次[ \t]*JSON|撤回批次[ \t]*JSON[ \t]+#(?P<reference>[1-9][0-9]{{0,18}}))'
                              rf'[ \t]*的{_FIELD}[。.]?', re.I)
_REPLY_OCCURRENCE = re.compile(rf'{_REPLY_PREFIX}(?:(?:用|依|以)?(?P<event>開批|結案)(?:訊息)?[ \t]+)?'
                               r'#(?P<id>[1-9][0-9]{0,18})[。.]?')
_EVENT_LABELS = {'opened': '開批', 'closed': '結案'}
_UNSPECIFIED_BATCHES = {'這批', '本批', '上批', '下批', '上一批', '下一批', '那批', '該批', '新批', '舊批'}
_MIXED_FIELD = re.compile(r'還要|還有|並且|順便|另外|同時|以及|再幫|再寫|然後')
_QUALIFIED_BATCH = re.compile(r'^(?:如果|假如|假設|萬一|可能|不是|不要|不確定|比較|請比較|例如|請改寫|改寫)')
_DEFAULT = re.compile(rf'(?P<field>[^「」，,；;。\r\n]{{1,64}}?)(?:平常|通常|固定)(?:改用|用)'
                      rf'「(?P<value>{_VALUE})」[。.]?')
_DEFAULT_WITHDRAWAL = re.compile(rf'{_FIELD}的預設已撤回[。.]?')
_LIFECYCLE = re.compile(rf'{_BATCH}(?P<state>已開批|已結案)[。.]?')
_ADOPT = re.compile(rf'{_BATCH}這批的{_FIELD}(?:確定|正式)改用「(?P<value>{_VALUE})」'
                    r'(?:[，,]只限這批)?[。.]?')
_PROPOSE = re.compile(rf'{_BATCH}這批的{_FIELD}考慮改用「(?P<value>{_VALUE})」'
                      r'[，,](?:尚未決定|還沒決定)[。.]?')
_REMOVE = re.compile(rf'{_BATCH}這批的{_FIELD}(?P<state>撤回本批例外|恢復預設)[。.]?')


def request(question):
    if not isinstance(question, str):
        return None
    if exact := _REQUEST.fullmatch(question):
        return exact
    spoken = _spoken(question, _SPOKEN)
    return spoken if spoken and spoken['batch'] not in _UNSPECIFIED_BATCHES else None


def _spoken(question, patterns):
    for pattern in patterns:
        if ((match := pattern.fullmatch(question))
                and (match['field'].startswith('「') or not _MIXED_FIELD.search(match['field']))):
            return match


def _name(raw):
    return raw.removeprefix('「').removesuffix('」')


def clarification(question):
    if not isinstance(question, str):
        return None
    if (match := _spoken(question, _SPOKEN)) and match['batch'] in _UNSPECIFIED_BATCHES:
        return {'batch': None, 'field': _name(match['field']), 'historical': match['scope'].startswith('結案'),
                'status': 'need_batch'}
    if (match := _spoken(question, _WITHOUT_TIME)) and not _QUALIFIED_BATCH.match(match['batch']):
        if match['batch'] in _UNSPECIFIED_BATCHES:
            return {'batch': None, 'field': _name(match['field']), 'historical': None, 'status': 'need_batch'}
        return {'batch': _name(match['batch']), 'field': _name(match['field']), 'historical': None,
                'status': 'need_scope'}


def lookup(question):
    return isinstance(question, str) and bool(_PAIRED_HISTORY.fullmatch(question) or _MULTI.fullmatch(question)
                                              or request(question) or clarification(question))


def reply(question):
    if not isinstance(question, str):
        return None
    if match := _REPLY_REVISION.fullmatch(question):
        return 'revision', (match['field'], match['value']), match['reference']
    if match := _REPLY_WITHDRAWAL.fullmatch(question):
        return 'withdrawal', (match['field'], None), match['reference']
    if match := _REPLY_DECISION.fullmatch(question):
        return 'value', match['value'], match['reference']
    if match := _REPLY_OCCURRENCE.fullmatch(question):
        event = {'開批': 'opened', '結案': 'closed'}.get(match['event'])
        return 'occurrence', (event, int(match['id'])), match['reference']
    if match := _REPLY_TIME.fullmatch(question):
        return 'scope', match['scope'].startswith('結案'), match['reference']
    for pattern in _REPLY_BOTH:
        if ((match := pattern.fullmatch(question)) and match['batch'] not in _UNSPECIFIED_BATCHES
                and not _QUALIFIED_BATCH.match(match['batch'])):
            return 'batch_scope', (_name(match['batch']), match['scope'].startswith('結案')), match['reference']
    if ((match := _REPLY_BATCH.fullmatch(question)) and match['batch'] not in _UNSPECIFIED_BATCHES
            and not _QUALIFIED_BATCH.match(match['batch'])):
        return 'batch', _name(match['batch']), match['reference']


def pending(db, sid, before=MAX_ID, reference=None):
    if reference is not None and not 0 < reference < before:
        return None
    lookup = '''SELECT m.id,m.role,c.payload FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id<?'''
    if reference is None:
        row = db.execute(lookup + ' ORDER BY m.id DESC LIMIT 1', (sid, before)).fetchone()
    else:
        row = db.execute(lookup + ' AND m.id=?', (sid, before, reference)).fetchone()
    if row is None:
        return None
    mid, role, raw = row
    if role != 'assistant' or raw is None:
        return None
    context = local_answer_receipts.load_context(raw)
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        return None
    preview = context[FIELD]['plan']
    missing = _missing(preview)
    if missing:
        plan = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate)['plan']
        if missing == 'occurrence' and plan['schema'] not in {OCCURRENCES_SCHEMA, PAIRED_HISTORY_SCHEMA, *_MULTI_SCHEMAS}:
            uid = db.execute('SELECT user_message_id FROM answer_runs WHERE answer_message_id=?', (mid,)).fetchone()[0]
            validate_origin(db, sid, uid, plan)
            plan = _offer_occurrences(db, sid, uid, dict(plan), None)
        return mid, plan, missing


def _missing(plan):
    if plan['status'] == 'ambiguous':
        return 'occurrence'
    if plan['status'] == 'need_batch' and plan['historical'] is None:
        return 'batch_scope'
    if plan['status'] == 'withdrawn' and plan['historical'] is False:
        return 'value'
    if plan['schema'] in _MULTI_SCHEMAS:
        if plan['status'] == 'ready' and not plan['historical']:
            return 'revision'
        if _next_field(plan):
            return 'value'
    return {'need_batch': 'batch', 'unknown_batch': 'batch', 'need_scope': 'scope', 'closed': 'scope'}.get(plan['status'])


def resolve(db, sid, question, before=MAX_ID):
    selection = reply(question)
    if selection is None:
        return None
    kind, value, reference = selection
    related = pending(db, sid, before, int(reference) if reference else None)
    if related:
        _, plan, missing = related
        if missing == kind or (missing == 'batch_scope' and kind in ('batch', 'scope')):
            return related
        if missing == 'revision' and kind == 'withdrawal':
            return related
        if kind == 'batch_scope' and missing in ('batch', 'scope'):
            batch, historical = value
            if (missing == 'scope' and batch != plan['batch']) or (missing == 'batch' and historical != plan['historical']):
                raise ValueError(SCOPE_CONFLICT)
            return related
    if reference:
        raise ValueError(PARENT_CHANGED)


def _events(db, sid, before, batch, field):
    rows = db.execute('''SELECT m.id,m.content,r.context_json,r.answer_message_id FROM messages m
        LEFT JOIN answer_runs r ON (instr(m.content, :formal)>0 OR instr(m.content,'沿用原規格重算')>0
                                   OR instr(m.content,'撤回這份批次')>0 OR instr(m.content,'撤回批次')>0)
        AND r.session_id=m.session_id AND r.user_message_id=m.id
        AND r.answer_message_id=(
            SELECT min(a.answer_message_id) FROM answer_runs a WHERE a.session_id=m.session_id
                AND a.user_message_id=m.id AND a.status='succeeded' AND m.id<a.answer_message_id
                AND a.answer_message_id<:before)
        WHERE m.session_id=:sid AND m.role='user' AND m.id<:before AND length(m.content)<=500
            AND (instr(m.content,:field)>0 OR instr(m.content,:batch)>0 OR r.answer_message_id IS NOT NULL)
        ORDER BY m.id''',
                      {'sid': sid, 'before': before, 'field': field, 'batch': f'「{batch}」', 'formal': _FORMAL_VALUE})
    events = []
    for mid, raw, stored, confirmed_at in rows:
        text = raw.strip()
        base = {'id': mid, 'text': raw}
        if stored is not None and (found := _REPLY_DECISION.fullmatch(text) or _REPLY_REVISION.fullmatch(text)
                                   or _REPLY_WITHDRAWAL.fullmatch(text)):
            initial = local_answer_receipts.load_context(stored)
            proof = initial.get(FIELD) if isinstance(initial, dict) and initial.get('response_mode') == MODE else None
            if isinstance(proof, dict) and proof.get('schema') in _MULTI_SCHEMAS:
                proof = next((row for row in proof.get('rows', []) if row['schema'] == CONFIRMATION_SCHEMA), None)
            state = 'withdrawn' if found.re is _REPLY_WITHDRAWAL else 'adopted'
            decision = base if state == 'withdrawn' else {**base, 'value': found['value']}
            if (isinstance(proof, dict) and proof.get('schema') == CONFIRMATION_SCHEMA
                    and proof.get('historical') is False and proof.get('status') == state
                    and (proof.get('batch'), proof.get('field')) == (batch, field)
                    and proof.get('sources', {}).get('decision') == decision):
                events.append((state, {**decision, 'confirmed_at': confirmed_at}))
            continue
        if (found := _DEFAULT.fullmatch(text)) and found['field'] == field:
            events.append(('default', {**base, 'value': found['value']}))
        if (found := _DEFAULT_WITHDRAWAL.fullmatch(text)) and found['field'] == field:
            events.append(('default', {**base, 'value': None}))
        if (found := _LIFECYCLE.fullmatch(text)) and found['batch'] == batch:
            events.append((('opened' if found['state'] == '已開批' else 'closed'), base))
        for kind, rule in (('adopted', _ADOPT), ('proposal', _PROPOSE), ('change', _REMOVE)):
            found = rule.fullmatch(text)
            if not found or found['batch'] != batch or found['field'] != field:
                continue
            if kind == 'change':
                events.append((('withdrawn' if found['state'] == '撤回本批例外' else 'reset'), base))
            else:
                events.append((kind, {**base, 'value': found['value']}))
    return sorted(events, key=lambda event: event[1].get('confirmed_at', event[1]['id']))


def _project(db, sid, question, before, schema, batch, field, historical, *, events=None):
    default = decision = proposal = closed = opened = reopened = None
    decision_kind = None
    for kind, row in _events(db, sid, before, batch, field) if events is None else events:
        if closed:
            if kind == 'opened':
                reopened = row
            continue
        if kind == 'default':
            default = row
        elif kind == 'opened':
            opened = opened or row
        elif kind == 'closed':
            closed = row
        elif kind == 'proposal':
            proposal = row
        else:
            decision_kind, decision = kind, row
            proposal = None
    plan = {'schema': schema, 'request': question, 'batch': batch, 'field': field,
            'historical': historical, 'sources': {}}
    sources = plan['sources']
    for key, row in (('opened', opened), ('closed', closed), ('reopened', reopened),
                     ('decision', decision), ('proposal', proposal)):
        if row is not None:
            sources[key] = row
    if reopened is not None:
        plan['status'] = 'ambiguous'
    elif historical and closed is None:
        plan['status'] = 'not_closed'
    elif not historical and closed is not None:
        plan['status'] = 'closed'
    elif opened is None and closed is None and decision is None:
        plan['status'] = 'unknown_batch'
    elif decision_kind == 'withdrawn':
        plan['status'] = 'withdrawn'
    elif decision_kind == 'adopted':
        plan.update(status='adopted', value=decision['value'])
    elif default is not None and default['value'] is not None:
        sources['default'] = default
        plan.update(status='default', value=default['value'])
    else:
        if default is not None:
            sources['default_withdrawal'] = default
        plan['status'] = 'missing_default'
    return plan


def _occurrences(events):
    result = []
    current = {}
    for kind, row in events:
        if kind == 'opened' and 'closed' in current:
            result.append(current)
            current = {'opened': row}
        elif kind in _EVENT_LABELS:
            current.setdefault(kind, row)
    if current:
        result.append(current)
    return result


def _offer_occurrences(db, sid, before, plan, schema):
    if plan['status'] == 'ambiguous' and schema in (None, OCCURRENCES_SCHEMA):
        choices = _occurrences(_events(db, sid, before, plan['batch'], plan['field']))
        literal = plan['schema'] == SCHEMA or plan.get('literal', False)
        plan.update(schema=OCCURRENCES_SCHEMA, occurrences=choices, literal=literal)
    return plan


def _occurrence_source(occurrences, selection):
    requested_kind, event_id = selection
    selected = next(((kind, row) for item in occurrences for kind, row in item.items()
                     if row['id'] == event_id and requested_kind in (None, kind)), None)
    if selected is None:
        raise ValueError(OCCURRENCE_CHANGED)
    return selected


def _events_for_occurrence(events, selected, before):
    kind, source = selected
    for index, item in enumerate(_occurrences(events)):
        if item.get(kind) == source:
            break
    else:
        raise ValueError(OCCURRENCE_CHANGED)
    lower = item['opened']['id'] if index else 0
    upper = item.get('closed', {}).get('id', before)
    scoped = []
    for label, row in events:
        event_id = row.get('confirmed_at', row['id'])
        if event_id > upper:
            break
        if label in _EVENT_LABELS:
            if row != item.get(label):
                continue
        elif label != 'default' and event_id < lower:
            continue
        scoped.append((label, row))
    return scoped


def _project_occurrence(db, sid, question, before, parent, previous, selected, *, historical, schema):
    kind, source = selected
    batch, field = previous['batch'], previous['field']
    scoped = _events_for_occurrence(_events(db, sid, before, batch, field), selected, before)
    plan = _project(db, sid, question, before, schema, batch, field, historical, events=scoped)
    literal = previous['schema'] == SCHEMA or previous.get('literal', False)
    plan.update(parent=parent, literal=literal, selection={'kind': kind, 'source': source})
    return plan


def _closing_record(db, sid, before, batch, field, closed):
    rows = db.execute('''SELECT id,content FROM messages WHERE session_id=? AND role='user'
                         AND id>? AND id<? AND length(content)<=500 AND instr(content,?)>0
                         ORDER BY id DESC''', (sid, closed, before, f'「{batch}」結案'))
    for mid, text in rows:
        match = _CLOSING_RECORD.fullmatch(text.strip())
        if (match and (match['batch'], match['field'], int(match['close'])) == (batch, field, closed)
                and (match['value'] is None or match['value'].strip())):
            return {'id': mid, 'text': text, 'value': match['value']}
    return None


def _paired_history(db, sid, question, before, batch, field, *, parent=None, selected=None):
    events = _events(db, sid, before, batch, field)
    default = next((row for kind, row in reversed(events) if kind == 'default'), None)
    choices = [{'closed': item['closed']} for item in _occurrences(events) if 'closed' in item]
    plan = {'schema': PAIRED_HISTORY_SCHEMA, 'request': question, 'batch': batch, 'field': field,
            'historical': True, 'default': default}
    if selected is not None:
        plan.update(parent=parent, selection={'kind': selected[0], 'source': selected[1]})
    elif len(choices) > 1:
        return {**plan, 'status': 'ambiguous', 'occurrences': choices}
    elif not choices:
        return {**plan, 'status': 'not_closed'}
    else:
        selected = 'closed', choices[0]['closed']
    scoped = _events_for_occurrence(events, selected, before)
    history = _project(db, sid, question, before, SCHEMA, batch, field, True, events=scoped)
    record = _closing_record(db, sid, before, batch, field, selected[1]['id'])
    return {**plan, 'status': 'ready', 'history': history, 'closing_record': record}


def _confirmation_basis(db, sid, question, before, parent, previous):
    if target := previous.get('selection'):
        selected = target['kind'], target['source']
        current = _project_occurrence(db, sid, question, before, parent, previous, selected,
                                      historical=False, schema=CONFIRMATION_SCHEMA)
    else:
        current = _project(db, sid, question, before, CONFIRMATION_SCHEMA, previous['batch'], previous['field'], False)
        current.update(parent=parent, literal=previous['schema'] == SCHEMA or previous.get('literal', False))
    expected = previous['sources'].get('decision')
    if previous['schema'] == CONFIRMATION_SCHEMA and expected:
        expected = {**expected, 'confirmed_at': parent}
    if (current['status'] != 'withdrawn' or current['sources'].get('decision') != expected
            or current['sources'].get('opened') != previous['sources'].get('opened')):
        raise ValueError(WITHDRAWAL_CHANGED)
    return current


def _confirm(db, sid, question, before, parent, previous, value):
    current = _confirmation_basis(db, sid, question, before, parent, previous)
    sources = current['sources']
    sources.pop('proposal', None)
    sources['prior_withdrawal'] = sources['decision']
    sources['decision'] = {'id': before, 'text': question, 'value': value}
    current.update(status='adopted', value=value)
    return current


def _next_field(plan):
    if plan['status'] == 'waiting' and not plan['historical']:
        return next((row for row in plan['rows'] if row['status'] == 'withdrawn'), None)


def _report_withdrawals(rows):
    return {row['field'] for row in rows if row['status'] == 'withdrawn'
            and _REPLY_WITHDRAWAL.fullmatch(row['sources']['decision']['text'])}


def _field_names(text):
    return re.findall(rf'「({_NAME})」', text)


def _multi_layout(matched, fields):
    if not matched['types'] and not matched['sum']:
        return None
    types = {}
    for field, kind in _TYPE_CLAUSE.findall(matched['types']):
        if field not in fields or (field in types and types[field] != kind):
            raise ValueError(f'「{field}」的型別指定與查閱欄位不符。')
        types[field] = kind
    layout = {'types': types}
    if matched['sum']:
        name, operands = _SUM_CLAUSE.fullmatch(matched['sum']).groups()
        operand_fields = _field_names(operands)
        if name in fields or len(operand_fields) != len(set(operand_fields)) or not set(operand_fields) <= set(fields):
            raise ValueError('合計名稱需獨立，且運算欄位須是不同的已指定查閱欄位。')
        layout['sum'] = {'name': name, 'fields': operand_fields}
    return layout


def _numeric_fields(layout):
    return {field for field, kind in layout['types'].items() if kind == '數字'} | set(layout.get('sum', {}).get('fields', ()))


def _check_numeric_value(layout, field, value):
    if layout and field in _numeric_fields(layout):
        try:
            json_statistics.number(value)
        except ValueError:
            raise ValueError(f'「{field}」需要有效的 JSON 數字原值。') from None


def _sum_result(spec, rows):
    by_field = {row['field']: row for row in rows}
    operands, numbers = [], []
    total = Fraction(0)
    for field in spec['fields']:
        row = by_field[field]
        source = row['sources']['decision' if row['status'] == 'adopted' else 'default']
        operands.append({'field': field, 'source': source})
        literal = row['value']
        numbers.append(Decimal(literal))
        total = exact_math.bounded(total + json_statistics.number(literal))
    # Align the original finite decimals, leaving room for carry, and compare against the exact rational sum.
    precision = max(value.adjusted() for value in numbers) - min(value.as_tuple().exponent for value in numbers) + 2
    with localcontext(Context(prec=precision)):
        result = sum(numbers)
    if Fraction(result) != total:
        raise ValueError('合計無法以原數值精確交付。')
    return {'value': format(result, 'f'), 'operands': operands}


def _multi_rows(db, sid, question, before, batch, fields, historical, *, parent=None, selected=None, confirmed=None):
    rows = []
    for field in fields:
        if confirmed and confirmed['field'] == field:
            rows.append(confirmed)
        elif selected:
            rows.append(_project_occurrence(db, sid, question, before, parent, {'batch':batch,'field':field,'schema':MULTI_SCHEMA},
                                             selected, historical=historical, schema=MULTI_SCHEMA))
        else:
            rows.append(_project(db, sid, question, before, MULTI_SCHEMA, batch, field, historical))
    return rows


def _multi_plan(db, sid, question, before, batch, fields, historical, *, parent=None, selected=None, confirmed=None, layout=None):
    rows = _multi_rows(db, sid, question, before, batch, fields, historical,
                      parent=parent, selected=selected, confirmed=confirmed)
    statuses = {row['status'] for row in rows}
    status = next((state for state in ('ambiguous','closed','not_closed') if state in statuses),
                  'ready' if statuses <= _READY_STATES else 'waiting')
    plan = {'schema': MULTI_CONFIRMATION_SCHEMA if confirmed else MULTI_SCHEMA, 'request':question,
            'batch':batch,'historical':historical,'rows':rows,'status':status}
    if layout is not None:
        plan['layout'] = layout
        numeric = _numeric_fields(layout)
        invalid = []
        for row in rows:
            if row['field'] in numeric and row['status'] in _READY_STATES:
                try:
                    json_statistics.number(row['value'])
                except ValueError:
                    invalid.append(row['field'])
        if invalid:
            plan['invalid_numbers'] = invalid
            if status == 'ready':
                plan['status'] = 'waiting'
        if (sum_spec := layout.get('sum')) and (plan['status'] == 'ready' or (
                plan['status'] == 'waiting' and _report_withdrawals(rows))):
            available = {row['field'] for row in rows if row['status'] in _READY_STATES and row['field'] not in invalid}
            if set(sum_spec['fields']) <= available:
                plan['sum'] = _sum_result(sum_spec, rows)
    if parent is not None:
        plan['parent'] = parent
    if selected:
        plan['selection'] = {'kind':selected[0],'source':selected[1]}
    if status == 'ambiguous':
        plan['occurrences'] = _occurrences(_events(db, sid, before, batch, fields[0]))
    return plan


def _continue_multi(db, sid, question, before, parent, previous, kind, value):
    fields = [row['field'] for row in previous['rows']]
    historical = previous['historical']
    target = previous.get('selection')
    selected = (target['kind'], target['source']) if target else None
    confirmed = None
    layout = previous.get('layout')
    if kind == 'occurrence':
        selected = _occurrence_source(previous['occurrences'], value)
    elif kind == 'value':
        missing = _next_field(previous)
        _check_numeric_value(layout, missing['field'], value)
        confirmed = _confirm(db, sid, question, before, parent, missing, value)
    else:
        historical = value[1] if kind == 'batch_scope' else value
        if historical and not selected:
            selected = ('closed', previous['rows'][0]['sources']['closed'])
    return _multi_plan(db, sid, question, before, previous['batch'], fields, historical,
                       parent=parent, selected=selected, confirmed=confirmed, layout=layout)


def _effective_basis(row, issued=None):
    status, sources = row['status'], row['sources']
    if status not in _READY_STATES:
        return None
    decision = sources['decision' if status == 'adopted' else 'default']
    if issued is not None and row['schema'] == CONFIRMATION_SCHEMA:
        decision = {**decision, 'confirmed_at': issued}
    return status, decision, sources.get('opened'), sources.get('closed')


def _revision_basis(db, sid, question, before, parent, previous):
    fields = [row['field'] for row in previous['rows']]
    target = previous.get('selection')
    selected = (target['kind'], target['source']) if target else None
    rows = _multi_rows(db, sid, question, before, previous['batch'], fields, False, parent=parent, selected=selected)
    if [_effective_basis(row) for row in rows] != [_effective_basis(row, parent) for row in previous['rows']]:
        raise ValueError(REVISION_CHANGED)
    return fields, rows, selected


def _revise_multi(db, sid, question, before, parent, previous, field, value):
    fields, rows, selected = _revision_basis(db, sid, question, before, parent, previous)
    if field not in fields:
        raise ValueError('只能更新原交付中具名的來源欄位。')
    layout = previous.get('layout')
    changed = next(row for row in rows if row['field'] == field)
    sources = changed['sources']
    prior = sources.pop('decision' if changed['status'] == 'adopted' else 'default')
    sources.pop('proposal', None)
    sources['prior_value'] = prior
    sources['decision'] = {'id': before, 'text': question}
    changed['schema'] = CONFIRMATION_SCHEMA
    if value is None:
        changed['status'] = 'withdrawn'
        changed.pop('value')
    else:
        _check_numeric_value(layout, field, value)
        sources['decision']['value'] = value
        changed.update(status='adopted', value=value)
    plan = _multi_plan(db, sid, question, before, previous['batch'], fields, False, parent=parent,
                       selected=selected, confirmed=changed, layout=layout)
    plan['schema'] = MULTI_WITHDRAWAL_SCHEMA if value is None else MULTI_REVISION_SCHEMA
    return plan


def capture(db, sid, question, before, *, expected_parent=None, schema=None):
    if expected_parent is None and (pair := _PAIRED_HISTORY.fullmatch(question)):
        return _paired_history(db, sid, question, before, pair['batch'], pair['field'])
    if expected_parent is None and (multi := _MULTI.fullmatch(question)):
        fields = _field_names(multi['fields'])
        if len(set(fields)) != len(fields):
            raise ValueError('查閱的欄位名稱有重複。')
        return _multi_plan(db, sid, question, before, multi['batch'], fields, multi['scope'] == '結案時',
                           layout=_multi_layout(multi, fields))
    matched = request(question)
    if matched and expected_parent is None:
        plan = _project(db, sid, question, before, SCHEMA if matched.re is _REQUEST else SPOKEN_SCHEMA,
                        _name(matched['batch']), _name(matched['field']), matched['scope'].startswith('結案'))
        return _offer_occurrences(db, sid, before, plan, schema)
    if expected_parent is None and (partial := clarification(question)):
        return {'schema': QUESTION_SCHEMA, 'request': question, 'sources': {}, **partial}
    parent = resolve(db, sid, question, before)
    if parent is None or (expected_parent is not None and parent[0] != expected_parent):
        raise ValueError(PARENT_CHANGED)
    mid, previous, needed = parent
    kind, value, _ = reply(question)
    if kind in ('revision', 'withdrawal'):
        return _revise_multi(db, sid, question, before, mid, previous, *value)
    if previous['schema'] in _MULTI_SCHEMAS:
        return _continue_multi(db, sid, question, before, mid, previous, kind, value)
    if needed == 'occurrence':
        selected = _occurrence_source(previous['occurrences'], value)
        if previous['schema'] == PAIRED_HISTORY_SCHEMA:
            return _paired_history(db, sid, question, before, previous['batch'], previous['field'],
                                   parent=mid, selected=selected)
        return _project_occurrence(db, sid, question, before, mid, previous, selected,
                                   historical=previous['historical'], schema=SELECTED_SCHEMA)
    if needed == 'value':
        return _confirm(db, sid, question, before, mid, previous, value)
    if kind == 'batch_scope':
        batch, historical = value
    else:
        batch = value if kind == 'batch' else previous['batch']
        historical = value if kind == 'scope' else previous['historical']
    literal = previous['schema'] == SCHEMA or previous.get('literal', False)
    if batch is None or historical is None:
        return {'schema': REPLY_SCHEMA, 'request': question, 'batch': batch, 'field': previous['field'],
                'historical': historical, 'sources': {}, 'status': 'need_batch' if batch is None else 'need_scope',
                'parent': mid, 'literal': literal}
    if previous['status'] == 'closed' and historical:
        target = previous.get('selection')
        selected = (target['kind'], target['source']) if target else ('closed', previous['sources']['closed'])
        return _project_occurrence(db, sid, question, before, mid, previous, selected,
                                   historical=True, schema=REPLY_SCHEMA)
    result = _project(db, sid, question, before, REPLY_SCHEMA, batch, previous['field'], historical)
    result.update(parent=mid, literal=literal)
    return _offer_occurrences(db, sid, before, result, schema)


def output(plan):
    batch = plan['batch']
    if 'occurrences' in plan:
        choices = []
        for item in plan['occurrences']:
            detail = [f'{label} #{item[key]["id"]}' for key, label in _EVENT_LABELS.items() if key in item]
            if 'closed' not in item:
                detail.append('尚未結案')
            choices.append('、'.join(detail))
        return '\n'.join([f'「{batch}」有多次開批或結案紀錄。請回覆這次要查的訊息編號。', *choices])
    if plan['schema'] == PAIRED_HISTORY_SCHEMA and plan['status'] == 'ready':
        record = plan['closing_record']
        closed_value = record['value'] if record is not None else plan['history'].get('value')
        default = plan['default']
        return json.dumps({'結案': closed_value, '長期': default['value'] if default else None},
                          ensure_ascii=False, separators=(',', ':'))
    if plan['schema'] in _MULTI_SCHEMAS:
        if plan['status'] in ('closed', 'not_closed'):
            row = plan['rows'][0]
            return output({**row, 'schema': REPLY_SCHEMA})
        invalid = plan.get('invalid_numbers', [])
        known = {row['field']: row['value'] for row in plan['rows']
                 if row['status'] in _READY_STATES and row['field'] not in invalid}
        if plan['status'] == 'ready':
            if layout := plan.get('layout'):
                values = [(field, value if layout['types'].get(field) == '數字' else json.dumps(value, ensure_ascii=False))
                          for field, value in known.items()]
                if 'sum' in plan:
                    values.append((layout['sum']['name'], plan['sum']['value']))
                body = ','.join(json.dumps(field, ensure_ascii=False) + ':' + value for field, value in values)
                return '{' + body + '}'
            return json.dumps(known, ensure_ascii=False, separators=(',', ':'))
        if 'sum' in plan:
            known[plan['layout']['sum']['name']] = plan['sum']['value']
        checked = '已核對 ' + '、'.join(f'「{field}」為「{value}」' for field, value in known.items()) + '。' if known else ''
        if missing := _next_field(plan):
            sum_spec = plan.get('layout', {}).get('sum')
            if sum_spec and _report_withdrawals(plan['rows']).intersection(sum_spec['fields']):
                checked += f'「{sum_spec["name"]}」暫停交付。'
            return checked + f'請先補上「{missing["field"]}」的正式核定值。可以回覆 `正式核定為「新值」。`'
        if invalid:
            return checked + f'請核對「{invalid[0]}」的核定原值，需為有效 JSON 數字。'
        fields = '、'.join(f'「{row["field"]}」' for row in plan['rows'] if row['status'] not in _READY_STATES)
        return checked + f'找不到{fields}的有效核定來源。'
    field = plan['field']
    mark = ''
    if selected := plan.get('selection'):
        mark = f'（{_EVENT_LABELS[selected["kind"]]} #{selected["source"]["id"]}）'
    if plan['status'] in _READY_STATES:
        value = plan['value']
        if plan['schema'] == SCHEMA or plan.get('literal'):
            return value
        when = '結案時' if plan['historical'] else '本批'
        chosen = '採用' if plan['status'] == 'adopted' else '沿用預設'
        return f'「{batch}」{when}{chosen}「{value}」{mark}。'
    if plan['status'] == 'need_batch':
        when = {True: '結案時', False: '目前', None: ''}[plan['historical']]
        return f'你要查哪一批{when}的「{field}」？請回覆完整批名。'
    return {
        'need_scope': f'你要查「{batch}」現在還是結案時的「{field}」？可以回覆「現在」或「結案時」。',
        'ambiguous': f'「{batch}」有結案後再次開批的紀錄，請先指明要查哪一次。',
        'not_closed': f'找不到「{batch}」{mark}的結案紀錄。請先確認是否已結案。',
        'closed': f'「{batch}」{mark}已結案。要查當時採用的值，請指定結案時。',
        'unknown_batch': f'找不到「{batch}」{mark}的開批或定案紀錄。請確認批次名稱。',
        'withdrawn': f'「{batch}」{mark}的「{field}」已撤回本批例外，請確認下一個有效值。',
        'missing_default': f'找不到「{field}」可用的預設，請提供定案值。',
    }[plan['status']]


def validate(receipt, answer, question):
    try:
        plan = receipt['plan']
        matched = request(question)
        if _PAIRED_HISTORY.fullmatch(question):
            schema = PAIRED_HISTORY_SCHEMA
        elif _MULTI.fullmatch(question):
            schema = MULTI_SCHEMA
        elif matched:
            schema = SCHEMA if matched.re is _REQUEST else SPOKEN_SCHEMA
        elif clarification(question):
            schema = QUESTION_SCHEMA
        else:
            selection = reply(question)
            reply_schemas = {'occurrence': SELECTED_SCHEMA, 'value': CONFIRMATION_SCHEMA}
            schema = reply_schemas.get(selection[0], REPLY_SCHEMA) if selection else None
            if selection and selection[0] == 'occurrence' and plan['schema'] == PAIRED_HISTORY_SCHEMA:
                schema = PAIRED_HISTORY_SCHEMA
            if selection and plan['schema'] in _MULTI_SCHEMAS:
                if selection[0] == 'value':
                    schema = MULTI_CONFIRMATION_SCHEMA
                elif selection[0] == 'revision':
                    schema = MULTI_REVISION_SCHEMA
                elif selection[0] == 'withdrawal':
                    schema = MULTI_WITHDRAWAL_SCHEMA
                elif selection[0] in ('occurrence','scope','batch_scope'):
                    schema = MULTI_SCHEMA
        if plan['schema'] == OCCURRENCES_SCHEMA and schema in (SCHEMA, SPOKEN_SCHEMA, REPLY_SCHEMA):
            schema = OCCURRENCES_SCHEMA
        if (set(receipt) == {'plan'} and schema and plan['schema'] == schema
                and plan['request'] == question and output(plan) == answer):
            return receipt
    except (TypeError, KeyError):
        pass
    raise ValueError(INVALID)


def validate_origin(db, sid, uid, plan, *, current=False):
    if capture(db, sid, plan['request'], uid, expected_parent=plan.get('parent'), schema=plan['schema']) != plan:
        raise ValueError(INVALID)
    if current and plan['schema'] == PAIRED_HISTORY_SCHEMA:
        selection = plan.get('selection')
        chosen = (selection['kind'], selection['source']) if selection else None
        if _paired_history(db, sid, plan['request'], MAX_ID, plan['batch'], plan['field'],
                           parent=plan.get('parent'), selected=chosen) != plan:
            raise ValueError(INVALID)
    if current and plan['schema'] == CONFIRMATION_SCHEMA:
        parent, previous, _ = pending(db, sid, uid, plan['parent'])
        _confirmation_basis(db, sid, plan['request'], MAX_ID, parent, previous)
    if current and plan['schema'] == MULTI_CONFIRMATION_SCHEMA:
        parent, previous, _ = pending(db, sid, uid, plan['parent'])
        _confirmation_basis(db, sid, plan['request'], MAX_ID, parent, _next_field(previous))
        confirmed = next(row for row in plan['rows'] if row['schema'] == CONFIRMATION_SCHEMA)
        target = plan.get('selection')
        selected = (target['kind'],target['source']) if target else None
        fresh = _multi_rows(db, sid, plan['request'], MAX_ID, plan['batch'], [row['field'] for row in plan['rows']],
                            False, parent=parent, selected=selected, confirmed=confirmed)
        if fresh != plan['rows']:
            raise ValueError(MULTI_CHANGED)
    if current and plan['schema'] in (MULTI_REVISION_SCHEMA, MULTI_WITHDRAWAL_SCHEMA):
        parent, previous, _ = pending(db, sid, uid, plan['parent'])
        _revision_basis(db, sid, plan['request'], MAX_ID, parent, previous)


def source_detail(plan, *, message_id=None):
    details = ['本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens']
    if parent := plan.get('parent'):
        details.append(f'接續批次查閱 #{parent}')
    if selected := plan.get('selection'):
        source = selected['source']
        details.append(f'選定的{_EVENT_LABELS[selected["kind"]]}紀錄 #{source["id"]}\n{source["text"]}')
    labels = {'opened': '開批', 'closed': '結案', 'reopened': '再次開批', 'decision': '批次決定',
              'proposal': '尚未採用的提案', 'default': '適用的預設', 'default_withdrawal': '已撤回的預設',
              'prior_withdrawal': '重核前的撤回紀錄', 'prior_value': '更正前的核定來源'}
    if plan['schema'] == PAIRED_HISTORY_SCHEMA:
        closing = plan.get('closing_record')
        for key, row in plan.get('history', {}).get('sources', {}).items():
            if closing is None or key in ('opened', 'closed'):
                details.append(f'結案時的{labels[key]} #{row["id"]}\n{row["text"]}')
        if closing is not None:
            label = '結案沒有採用值' if closing['value'] is None else '結案實際採用值'
            details.append(f'{label} #{closing["id"]}\n{closing["text"]}')
        if default := plan['default']:
            label = '現行長期預設' if default['value'] is not None else '現行長期預設已撤回'
            details.append(f'{label} #{default["id"]}\n{default["text"]}')
    for group in plan.get('rows', [plan]):
        for key, row in group.get('sources', {}).items():
            field = f'「{group["field"]}」' if 'rows' in plan else ''
            details.append(f'{field}{labels[key]} #{row["id"]}\n{row["text"]}')
    if total := plan.get('sum'):
        name = plan['layout']['sum']['name']
        operands = '、'.join(f'「{item["field"]}」 #{item["source"]["id"]}' for item in total['operands'])
        details.append(f'「{name}」的加總來源 {operands}')
    if message_id is not None and (missing := _missing(plan)) == 'revision':
        details.append(f'可指定 `更正批次 JSON #{message_id} 的「欄位」為「新值」，沿用原規格重算。`')
        details.append(f'可指定 `撤回批次 JSON #{message_id} 的「欄位」。`')
    elif message_id is not None and missing:
        sample = {'scope': '結案時', 'batch': '批名是「完整批名」', 'batch_scope': '批名是「完整批名」，結案時。',
                  'occurrence': '結案 #紀錄編號', 'value': '正式核定為「新值」。'}[missing]
        details.append(f'換話題後可接續這則追問 · 接續批次查閱 #{message_id}，{sample}')
    return '\n'.join(details)
