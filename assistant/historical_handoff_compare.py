"""Compare named historical handoffs, optionally alongside the current decision."""
import json
import re
from . import current_chat_field, historical_handoff_read as history


SCHEMA = 'historical_handoff_comparison_v1'
CURRENT_SCHEMA = 'historical_handoff_current_comparison_v1'
SCHEMAS = (SCHEMA, CURRENT_SCHEMA)
SOURCE_ERROR = '舊交付比較與當時保存的來源不符。'
_NAME = r'[^「」\r\n。！？；;\x00-\x1f\u2028\u2029]{1,40}'
_ID = r'[1-9１-９][0-9０-９]{0,18}'
_ENDING = r'(?:[，,][ \t]*(?P<current>也列出目前定案|並列出目前定案))?[。.]?'
_DIRECT = re.compile(rf'(?:請)?比較「(?P<work>{_NAME})」的舊交付訊息[ \t]*[#＃](?P<left>{_ID})[ \t]*'
                     rf'[和與及、][ \t]*(?:訊息[ \t]*)?[#＃](?P<right>{_ID})[，,][ \t]*欄位「(?P<field>{_NAME})」{_ENDING}')
_REPLACE = re.compile(rf'(?:請)?接續舊交付比較[ \t]*[#＃](?P<parent>{_ID})[，,][ \t]*將第(?P<slot>[一二])個版本'
                      rf'改為訊息[ \t]*[#＃](?P<new>{_ID}){_ENDING}')
_REFRESH = re.compile(rf'(?:請)?接續舊交付比較[ \t]*[#＃](?P<parent>{_ID})[，,][ \t]*只重查目前定案[。.]?')
_FIELDS = {'schema', 'request', 'work', 'field', 'ids', 'sources', 'parent'}
_CURRENT_STATUS = {'found': '生效', 'withdrawn': '已撤回', 'conflict': '有衝突',
                   'undecided': '尚未定案', 'missing': '待確認', 'blocked': '待確認'}


def request(question):
    if not isinstance(question, str) or len(question) > 256:
        return None
    text = question.strip()
    match = _DIRECT.fullmatch(text) or _REPLACE.fullmatch(text) or _REFRESH.fullmatch(text)
    if match is None or any(int(value) >= 2**63 for key, value in match.groupdict().items()
                            if key in ('left', 'right', 'parent', 'new')):
        return None
    return match


def _sources(db, sid, before, work, field, ids, max_bytes):
    return [history.capture_named_reply(db, sid, before, mid, work, field, max_bytes=max_bytes) for mid in ids]


def _current_request(work, field):
    return f'依我在這段對話的原話，「{work}」目前生效的「{field}」是什麼？'


def _include_current(db, sid, before, plan):
    query = _current_request(plan['work'], plan['field'])
    current = (current_chat_field.capture(db, sid, query, before, policy=current_chat_field.POLICY)
               if current_chat_field.parse(query) else None)
    plan.update(schema=CURRENT_SCHEMA, current=current)


def capture(db, sid, before, question, read_previous, max_bytes):
    match = request(question)
    plan = {'schema': SCHEMA, 'request': question, 'work': None, 'field': None, 'ids': [], 'sources': [], 'parent': None}
    if match.re is _DIRECT:
        work, field = match['work'], match['field']
        ids = [int(match['left']), int(match['right'])]
        plan.update(work=work, field=field, ids=ids, sources=_sources(db, sid, before, work, field, ids, max_bytes))
        if match['current']:
            _include_current(db, sid, before, plan)
        return plan
    parent = int(match['parent'])
    previous = read_previous(db, sid, before, parent)
    if previous is None:
        return plan
    _, prior = previous
    if prior['schema'] not in SCHEMAS or not prior['ids']:
        return plan
    work, field = prior['work'], prior['field']
    ids, sources = prior['ids'][:], prior['sources'][:]
    include_current = (match.re is _REFRESH or prior['schema'] == CURRENT_SCHEMA or bool(match['current']))
    if match.re is _REPLACE:
        slot = 0 if match['slot'] == '一' else 1
        if not include_current and (len(set(ids)) != 2 or not all(sources)):
            return plan
        ids[slot] = int(match['new'])
        sources[slot], = _sources(db, sid, before, work, field, [ids[slot]], max_bytes)
    plan.update(work=work, field=field, ids=ids, sources=sources, parent=parent)
    if include_current:
        _include_current(db, sid, before, plan)
    return plan


def output(plan):
    ids, sources = plan['ids'], plan['sources']
    if not ids:
        return '請指定目前對話中已核對兩個版本的舊交付比較回答。'
    if plan['schema'] == CURRENT_SCHEMA:
        return _with_current_output(plan)
    if ids[0] == ids[1]:
        return '請指定兩個不同的舊回覆編號。'
    for mid, source in zip(ids, sources, strict=True):
        if source is None:
            return f'請確認訊息 #{mid} 是同一工作的舊交付，並包含指定欄位。'
    literals = [history.value_literal(row['content'], plan['field']) for row in sources]
    head = json.dumps({'工作':plan['work'], '欄位':plan['field']}, ensure_ascii=False, separators=(',', ':'))[:-1]
    versions = ','.join(f'{{"來源訊息":{mid},"值":{literal}}}' for mid, literal in zip(ids, literals, strict=True))
    return head + f',"版本":[{versions}],"值字面相同":' + json.dumps(literals[0] == literals[1]) + '}'


def _with_current_output(plan):
    literals, versions, pending = [], [], []
    for slot, (mid, source) in enumerate(zip(plan['ids'], plan['sources'], strict=True)):
        if slot == 1 and mid == plan['ids'][0]:
            source = None
            pending.append('請指定兩個不同的舊回覆編號。')
        elif source is None:
            pending.append(f'請確認訊息 #{mid} 是同一工作的舊交付，並包含指定欄位。')
        if source is None:
            versions.append(f'{{"來源訊息":null,"值":null,"指定訊息":{mid}}}')
        else:
            literal = history.value_literal(source['content'], plan['field'])
            literals.append(literal)
            versions.append(f'{{"來源訊息":{mid},"值":{literal}}}')
    current = plan['current']
    state = current['state'] if current is not None else 'missing'
    live = {'狀態': _CURRENT_STATUS[state], '值': current['answer'] if state == 'found' else None,
            '來源訊息': current['source'] if current is not None else None}
    if state != 'found':
        pending.append(current_chat_field.output(current) if current is not None
                       else f'請確認「{plan["work"]}」目前生效的「{plan["field"]}」。')
    same = literals[0] == literals[1] if len(literals) == 2 else None
    head = json.dumps({'工作': plan['work'], '欄位': plan['field']}, ensure_ascii=False, separators=(',', ':'))[:-1]
    tail = json.dumps({'值字面相同': same, '目前': live, '待確認': pending}, ensure_ascii=False, separators=(',', ':'))
    return head + ',"版本":[' + ','.join(versions) + '],' + tail[1:]


def _validate_current(plan):
    query = _current_request(plan['work'], plan['field'])
    current = plan['current']
    if current_chat_field.parse(query):
        if not isinstance(current, dict) or current.get('policy') != current_chat_field.POLICY:
            raise ValueError(SOURCE_ERROR)
        try:
            current_chat_field.validate(current, current_chat_field.output(current), query)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(SOURCE_ERROR) from error
    elif current is not None:
        raise ValueError(SOURCE_ERROR)


def validate(plan, delivered, question):
    match = request(question)
    with_current = plan.get('schema') == CURRENT_SCHEMA
    fields = _FIELDS | {'current'} if with_current else _FIELDS
    if (match is None or plan.keys() != fields or plan['request'] != question
            or not isinstance(ids := plan['ids'], list) or not isinstance(sources := plan['sources'], list)):
        raise ValueError(SOURCE_ERROR)
    if not ids:
        if (with_current or match.re is _DIRECT or plan['parent'] is not None
                or plan['work'] is not None or plan['field'] is not None or sources):
            raise ValueError(SOURCE_ERROR)
    else:
        if (len(ids) != 2 or len(sources) != 2 or any(type(mid) is not int or not 0 < mid < 2**63 for mid in ids)
                or any(not isinstance(plan[key], str) or not re.fullmatch(_NAME, plan[key]) for key in ('work', 'field'))):
            raise ValueError(SOURCE_ERROR)
        if match.re is _DIRECT:
            if (ids != [int(match['left']), int(match['right'])] or plan['parent'] is not None
                    or (plan['work'], plan['field']) != (match['work'], match['field'])
                    or with_current != bool(match['current'])):
                raise ValueError(SOURCE_ERROR)
        else:
            if type(plan['parent']) is not int or plan['parent'] != int(match['parent']):
                raise ValueError(SOURCE_ERROR)
            if match.re is _REFRESH:
                if not with_current:
                    raise ValueError(SOURCE_ERROR)
            elif (ids[0 if match['slot'] == '一' else 1] != int(match['new'])
                  or (match['current'] and not with_current)):
                raise ValueError(SOURCE_ERROR)
        for mid, source in zip(ids, sources, strict=True):
            if (not history.valid_source(source, plan)
                    or (source is not None and source['message_id'] != mid)):
                raise ValueError(SOURCE_ERROR)
        if with_current:
            _validate_current(plan)
    if output(plan) != delivered:
        raise ValueError(SOURCE_ERROR)


def validate_sources(db, sid, before, plan, max_bytes):
    pairs = list(zip(plan['ids'], plan['sources'], strict=True))
    if plan['schema'] == CURRENT_SCHEMA:
        # A current-only refresh preserves an unresolved historical slot as it was.
        # Replaying the individual receipt checks its original request and cutoff.
        pairs = [(mid, source) for mid, source in pairs if source is not None]
    ids = [mid for mid, _ in pairs]
    if _sources(db, sid, before, plan['work'], plan['field'], ids, max_bytes) != [source for _, source in pairs]:
        raise ValueError(SOURCE_ERROR)
