"""Check options against known resources and bind immediate or cited follow-ups."""
import re
from functools import cache, lru_cache, reduce
from itertools import product
from operator import or_
from uuid import uuid4

from . import local_answer_receipts
from .goal_guidance_sources import standalone_clauses


MODE = 'local_resource_plan'
FIELD = 'resource_plan'
SCHEMA = 'resource_plan_v2'
LEGACY_SCHEMA = 'resource_plan_v1'
CHOICE_SCHEMA = 'resource_plan_choice_v1'
LIMIT = 16
CHOICE_LIMIT = 8
DECISION_STATES = 4096
ERROR = '無法核對這個方案的原始條件與補答。'
STALE = '待確認的資源已變更，請重新載入對話。'
_NAME = r'[^「」『』。；，、！？?\x00-\x1f]{1,40}'
_BARE = re.compile(r'[A-Za-z0-9０-９\u3400-\u9fff][A-Za-z0-9０-９\u3400-\u9fff _-]{0,29}')
_SEPARATOR = re.compile(r'「[^」]*」|以及|[、和與及或,，]')
_QUESTION = re.compile(r'(?:請(?:判斷|核對)\s*)?(?:(?:我)?(?:現在|目前)能(?:先)?做哪(?:個|一個)(?:方案)?|'
                       r'(?:現在|目前)?哪(?:個|一個)方案(?:目前|現在)?可行|'
                       r'(?:現在|目前)?哪(?:個|一個)方案(?:現在|目前)?能(?:先)?做)')
_FACT = re.compile(r'(?:(?P<closed>手邊只有|手上只有|我只有|目前只有)|'
                   r'(?P<yes>已確認有|目前有|手邊有|手上有|我有)|'
                   r'(?P<no>已確認沒有|目前沒有|手邊沒有|沒有|不能使用)|'
                   r'(?P<maybe>尚未確認(?:能不能用|能否使用|是否有)|還不知道(?:有沒有|能不能用)))\s*(?P<items>.+)')
_OPTION = re.compile(rf'方案[ \t]*「(?P<name>{_NAME})」[ \t]*(?:需要|必須使用|可以用|可用|只需)[ \t]*(?P<items>.+)')
_PREP = re.compile(rf'可先做[ \t]*「(?P<step>{_NAME})」')
_COMMA = re.compile(r'\s*(?:已確認(?:沒有|有)|沒有|尚未確認|不能使用)')
_REPLY = re.compile(r'^(?:我)?(?P<state>沒有|找不到|不能使用|不能用|有|找到(?:了)?|可以使用|可以用|能用)'
                    r'[ \t]*(?P<target>[^。.!！?？\r\n]*)[。.!！]?$')
_DENIAL = {'沒有', '找不到', '不能使用', '不能用'}
_UPDATE_PREFIX = re.compile(r'更新方案資源[ \t]*[：:][ \t]*')
_NAMED_REPLY = re.compile(r'(?:請[ \t]*)?接續方案[ \t]*#([1-9][0-9]{0,18})[ \t]*[，,:：][ \t]*([^\r\n]{1,600})')
_UPDATE_CLAUSE = re.compile(rf'(?:並[ \t]*)?(?:撤回「(?P<withdrawn>{_NAME})」的確認|'
                            rf'確認「(?P<resource>{_NAME})」(?P<status>可用|不可用))')
_UPDATE_SEPARATOR = re.compile(r'\s*')
_UPDATE_STATES = {'可用': 'present', '不可用': 'missing'}


def _name(text):
    text = text.strip()
    if text.startswith('「') and text.endswith('」') and re.fullmatch(_NAME, text[1:-1]):
        return text[1:-1].strip() or None
    return text if _BARE.fullmatch(text) and not re.search(r'可能|不確定|還沒|沒有|如果|能不能|不是', text) else None


def _items(text):
    values, operators, start = [], set(), 0
    for match in _SEPARATOR.finditer(text):
        if match[0].startswith('「'):
            continue
        values.append(_name(text[start:match.start()]))
        operators.add('or' if match[0] == '或' else 'and')
        start = match.end()
    values.append(_name(text[start:]))
    if None in values or len(values) != len(set(values)) or len(operators) > 1:
        return None
    return values, 'or' in operators


def opening(question):
    if not isinstance(question, str) or len(question) > 1400 or '方案' not in question:
        return None
    clauses = standalone_clauses(question, comma_before=_COMMA)
    if not clauses or not _QUESTION.fullmatch(clauses[-1][1]):
        return None
    facts, options, prep, closed = {}, [], [], None
    for _, text, query in clauses[:-1]:
        if query:
            return None
        if fact := _FACT.fullmatch(text):
            if (parsed := _items(fact['items'])) is None or parsed[1]:
                return None
            items, _ = parsed
            if fact['closed']:
                if closed is not None:
                    return None
                closed = items
            state = 'missing' if fact['no'] else 'unknown' if fact['maybe'] else 'present'
            for value in items:
                if state not in facts.setdefault(value, []):
                    facts[value].append(state)
        elif option := _OPTION.fullmatch(text):
            name = option['name'].strip()
            if not name or any(name == old['name'] for old in options) or (parsed := _items(option['items'])) is None:
                return None
            items, alternatives = parsed
            options.append({'name': name, 'requirements': [items] if alternatives else [[item] for item in items]})
        elif step := _PREP.fullmatch(text):
            if not step['step'].strip() or step['step'] in prep:
                return None
            prep.append(step['step'])
        else:
            return None
    resources = {item for option in options for group in option['requirements'] for item in group}
    if not facts or not 2 <= len(options) <= 6 or len(resources | facts.keys()) > LIMIT or len(prep) > 3:
        return None
    return {'facts': facts, 'closed': closed, 'options': options, 'prep': prep}


def reply(question):
    if isinstance(question, str) and len(question) <= 50 and (match := _REPLY.fullmatch(question)):
        text = match['target'].strip()
        if (target := _name(text)) is not None or not text:
            return target, 'missing' if match['state'] in _DENIAL else 'present'
    return None


def is_revision(question):
    return _UPDATE_PREFIX.match(question) is not None


def named_reply(question):
    if isinstance(question, str) and len(question) <= 640 and (match := _NAMED_REPLY.fullmatch(question)):
        return int(match[1]), match[2]
    return None


def _revision_changes(question):
    if len(question) > 600:
        return None
    clauses = standalone_clauses(question[_UPDATE_PREFIX.match(question).end():], comma_before=_UPDATE_SEPARATOR)
    changes = []
    names = set()
    for _, source, query in clauses:
        if query or (match := _UPDATE_CLAUSE.fullmatch(source)) is None:
            return None
        name = (match['withdrawn'] or match['resource']).strip()
        if not name or name in names:
            return None
        names.add(name)
        changes.append({'resource': name, 'state': _UPDATE_STATES.get(match['status'], 'unknown'), 'source': source})
    return changes or None


def _resource_state(opened, updates):
    explicit = {item: set(states) for item, states in opened['facts'].items()}
    closed = opened['closed']
    resources = dict.fromkeys(item for option in opened['options'] for group in option['requirements'] for item in group)
    states = {}
    for item in resources:
        values = explicit.get(item, set()) - {'unknown'}
        if closed is not None and item not in closed and 'unknown' not in explicit.get(item, ()):
            values.add('missing')
        if len(values) == 1:
            states[item], = values
        else:
            states[item] = 'conflict' if values else 'unknown'
    for update in updates:
        states.update((change['resource'], change['state']) for change in update.get('changes', [update]))
    return states


def _nearest_question(unresolved, states):
    size = min(len(row['groups']) for row in unresolved)
    nearest = [row for row in unresolved if len(row['groups']) == size]
    candidates = dict.fromkeys(item for row in nearest for group in row['groups'] for item in group
                               if states[item] in ('unknown', 'conflict'))
    ranking = {item: sum(any(item in group for group in row['groups']) for row in nearest) for item in candidates}
    return max(ranking, key=ranking.get)


def _minimal_terms(terms):
    """Each integer is a set of resources sufficient for one of the choices."""
    minimal = []
    for term in sorted(set(terms)):
        if not any(earlier & term == earlier for earlier in minimal):
            minimal.append(term)
    return tuple(minimal)


class _DecisionBudgetExceeded(Exception):
    pass


@lru_cache(maxsize=256)
def _question_scores(terms):
    examined = 0

    def scores(remaining, cost):
        choices = reduce(or_, remaining, 0)
        result = {}
        while choices:
            item = choices & -choices
            choices ^= item
            yes = cost(_minimal_terms(term & ~item for term in remaining))
            no = cost(tuple(term for term in remaining if not term & item))
            # Compare worst-case depth first, then the mean over a balanced test of both outcomes.
            result[item] = (1 + max(yes[0], no[0]), 1 + (yes[1] + no[1]) / 2)
        return result

    @cache
    def exact(remaining):
        nonlocal examined
        if not remaining or remaining == (0,):
            return 0, 0
        if len(remaining) == 1:
            count = remaining[0].bit_count()
            return count, 2 - 2 ** (1 - count)
        examined += 1
        if examined > DECISION_STATES:
            raise _DecisionBudgetExceeded
        return min(scores(remaining, exact).values())

    def upper_bound(remaining):
        size = reduce(or_, remaining, 0).bit_count()
        return size, size

    try:
        return scores(terms, exact)
    except _DecisionBudgetExceeded:
        # Checking every relevant resource is sufficient in each simplified branch.
        return scores(terms, upper_bound)


def _decision_question(unresolved, states):
    pending = [[tuple(item for item in group if states[item] != 'missing') for group in row['groups']]
               for row in unresolved]
    names = dict.fromkeys(item for groups in pending for group in groups for item in group)
    masks = {item: 1 << index for index, item in enumerate(names)}
    terms = _minimal_terms(reduce(or_, (masks[item] for item in option), 0)
                           for groups in pending for option in product(*groups))
    scores = _question_scores(terms)
    relevant = (item for item, mask in masks.items() if mask in scores)
    return min(relevant, key=lambda item: scores[masks[item]])


def solve(opened, updates, *, schema=SCHEMA):
    states = _resource_state(opened, updates)
    ready, blocked, unresolved = [], [], []
    for option in opened['options']:
        groups = [group for group in option['requirements'] if all(states[item] != 'present' for item in group)]
        unavailable = [group for group in groups if all(states[item] == 'missing' for item in group)]
        row = {'name': option['name'], 'groups': unavailable or groups}
        (blocked if unavailable else unresolved if groups else ready).append(row)
    question = None
    if not ready and unresolved:
        choose = _nearest_question if schema == LEGACY_SCHEMA else _decision_question
        question = choose(unresolved, states)
    return {'ready': ready, 'blocked': blocked, 'unresolved': unresolved, 'question': question,
            'question_conflict': question is not None and states[question] == 'conflict'}


def _quoted(names):
    return '、'.join(f'「{name}」' for name in names)


def render(opened, solved):
    lines = []
    if solved['ready']:
        names = [row['name'] for row in solved['ready']]
        lines.append('現在可以先做' + _quoted(names) + '。')
    elif opened['prep']:
        lines.append('現在可以先做' + _quoted(opened['prep']) + '。')
    if not solved['ready'] and not solved['unresolved']:
        lines.append('目前列出的方案都還不能做。')
    for item in solved['blocked']:
        goods = '、'.join('或'.join(f'「{name}」' for name in group) for group in item['groups'])
        lines.append(f'「{item["name"]}」目前缺少{goods}。')
    if name := solved['question']:
        if solved['question_conflict']:
            lines.append(f'「{name}」的有無記載互相衝突。')
        lines.append(f'你現在可以用「{name}」嗎？')
    return '\n'.join(lines)


def _plan(question, original, *, root, schema, parent=None, updates=()):
    return {'schema': schema, 'request': question, 'original': original, 'root': root,
            'parent': parent, 'updates': list(updates)}


def _update(opened, updates, question, *, schema):
    reference = named_reply(question)
    detail = reference[1] if reference else question
    if is_revision(detail):
        if (changes := _revision_changes(detail)) is None:
            return None
        states = _resource_state(opened, updates)
        if any(change['resource'] not in states or (
            change['state'] == 'unknown' and states[change['resource']] not in ('present', 'missing')
        ) for change in changes):
            return None
        return {'request': question, 'changes': changes}
    asked = solve(opened, updates, schema=schema)['question']
    supplied = reply(detail)
    if asked and supplied is not None and supplied[0] in (None, asked):
        return {'request': question, 'resource': asked, 'state': supplied[1]}
    return None


def evaluate(plan):
    if isinstance(plan, dict) and plan.get('schema') == CHOICE_SCHEMA:
        return _evaluate_choice(plan)
    if (not isinstance(plan, dict) or (schema := plan.get('schema')) not in (LEGACY_SCHEMA, SCHEMA)
            or (opened := opening(plan.get('original'))) is None
            or not isinstance(plan.get('updates'), list) or len(plan['updates']) > LIMIT):
        raise ValueError(ERROR)
    original, updates = plan['original'], []
    for update in plan['updates']:
        if not isinstance(update, dict) or not isinstance(update.get('request'), str):
            raise ValueError(ERROR)
        if update != _update(opened, updates, update['request'], schema=schema):
            raise ValueError(ERROR)
        updates.append(update)
    request = updates[-1]['request'] if updates else original
    root, parent = plan.get('root'), plan.get('parent')
    reference = named_reply(request)
    if (type(root) is not int or root < 1
            or (updates and (type(parent) is not int or parent <= root))
            or (not updates and parent is not None)
            or (reference and parent != reference[0])
            or plan != _plan(request, original, root=root, schema=schema, parent=parent, updates=updates)):
        raise ValueError(ERROR)
    result = solve(opened, updates, schema=schema)
    answer = render(opened, result)
    if updates and (changes := updates[-1].get('changes')):
        notices = {'present': '已確認「{resource}」可用。', 'missing': '已確認「{resource}」不可用。',
                   'unknown': '已撤回「{resource}」的確認。'}
        answer = '\n'.join([*(notices[change['state']].format(**change) for change in changes), answer])
    if reference:
        answer = f'已接續方案答覆 #{reference[0]}。\n{answer}'
    return answer, {'plan': plan, 'plan_result': result}


def _evaluate_choice(plan):
    if set(plan) != {'schema', 'request', 'parent', 'choices', 'more'} or type(plan['more']) is not bool:
        raise ValueError(ERROR)
    supplied = reply(plan['request'])
    choices = plan['choices']
    if (supplied is None or not isinstance(choices, list) or not 2 <= len(choices) <= CHOICE_LIMIT
            or type(plan['parent']) is not int or plan['parent'] <= 0):
        raise ValueError(ERROR)
    lines = ['這則補答要用於哪一份方案？']
    previous = plan['parent'] + 1
    for choice in choices:
        if (not isinstance(choice, dict) or set(choice) != {'id', 'resource', 'label'}
                or type(choice['id']) is not int or not 0 < choice['id'] < previous
                or not isinstance(choice['resource'], str) or not choice['resource']
                or supplied[0] not in (None, choice['resource'])
                or not isinstance(choice['label'], str) or not choice['label']):
            raise ValueError(ERROR)
        previous = choice['id']
        lines.append(f'答覆 #{previous} · {choice["label"]} · 待確認「{choice["resource"]}」')
    if choices[0]['id'] != plan['parent']:
        raise ValueError(ERROR)
    if plan['more']:
        lines.append('還有其他待答方案，可用原答覆編號指明要接續的一份。')
    return '\n'.join(lines), {'plan': plan, 'plan_result': None}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(ERROR)
    answer, expected = evaluate(receipt.get('plan'))
    if receipt != expected or answer != delivered or expected['plan']['request'] != question:
        raise ValueError(ERROR)
    return receipt


def capture(db, sid, question, before, *, depth=0, expected_parent=None, schema=None):
    if depth > LIMIT or schema not in (None, LEGACY_SCHEMA, SCHEMA, CHOICE_SCHEMA):
        raise ValueError(ERROR)
    if opening(question) is not None:
        if expected_parent is not None:
            raise ValueError(STALE)
        return _plan(question, question, root=before, schema=schema or SCHEMA)
    reference = named_reply(question)
    revision = is_revision(reference[1] if reference else question)
    if reference:
        anchor, _ = reference
        if anchor >= before or (expected_parent is not None and expected_parent != anchor):
            raise ValueError(STALE)
        low, high = anchor, anchor
    else:
        if not revision and reply(question) is None:
            return None
        low, high = 1, before - 1
    row = db.execute('''SELECT m.id,m.role,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id BETWEEN ? AND ? ORDER BY m.id DESC LIMIT 1''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, low, high)).fetchone()
    context = local_answer_receipts.load_context(row[2]) if row and row[1] == 'assistant' and row[2] else None
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        if reference:
            raise ValueError('在同一對話找不到指定的方案答覆。請核對方案答覆編號。')
        if revision:
            raise ValueError('請先核對要更新的方案，再更新該方案的資源。')
        return None

    stored = _checked_plan(db, row[0], context, depth)
    if expected_parent is not None and row[0] != expected_parent:
        raise ValueError(STALE)
    old = stored['plan']
    if old['schema'] == CHOICE_SCHEMA:
        if reference or revision:
            raise ValueError('請指定要接續的原方案答覆編號。')
        return None
    if schema not in (None, CHOICE_SCHEMA, old['schema']):
        raise ValueError(STALE)
    if reference and (latest := _newer_plan_answer(db, sid, old['root'], row[0], before)) is not None:
        raise ValueError(f'這份方案已有更新。請改用最新方案答覆 #{latest}。')
    step = _update(opening(old['original']), old['updates'], question, schema=old['schema'])
    if step is None:
        if revision:
            raise ValueError('請使用原方案的完整資源名稱，每項只更新一次。撤回須指向一項已確認的資源。')
        if reference:
            raise ValueError('請回答這份方案仍待確認的資源，或明確更新該方案的資源。')
        return None
    if len(old['updates']) >= LIMIT:
        raise ValueError('這份方案已達更新上限，請核對目前條件後另開一份方案。')
    if not reference and not revision and schema in (None, CHOICE_SCHEMA):
        if ambiguity := _choice_for_reply(db, sid, before, question, row[0], depth):
            return ambiguity
    if schema == CHOICE_SCHEMA:
        raise ValueError(STALE)
    return _plan(question, old['original'], root=old['root'], schema=old['schema'],
                 parent=row[0], updates=[*old['updates'], step])


def _checked_plan(db, mid, context, depth):
    def source(db, sid, uid, plan):
        if uid >= mid or capture(db, sid, plan['request'], uid, depth=depth + 1, schema=plan['schema']) != plan:
            raise ValueError(ERROR)

    return local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate, validate_origin=source)


def _choice_for_reply(db, sid, before, question, parent, depth):
    target, _ = reply(question)
    rows = db.execute('''WITH snapshots AS (
        SELECT m.id,CASE WHEN json_valid(c.payload) AND length(CAST(c.payload AS BLOB))<=? THEN c.payload END AS payload
        FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.role='assistant' AND m.id<?
    ), plans AS (
        SELECT id,payload,ROW_NUMBER() OVER (PARTITION BY json_extract(payload,'$.resource_plan.plan.root')
            ORDER BY id DESC) AS rank
        FROM snapshots WHERE json_extract(payload,'$.response_mode')=?
        AND json_type(payload,'$.resource_plan.plan.root')='integer'
    ) SELECT id,payload FROM plans WHERE rank=1
        AND json_type(payload,'$.resource_plan.plan_result.question')='text'
        AND json_array_length(payload,'$.resource_plan.plan.updates')<?
        AND (? IS NULL OR json_extract(payload,'$.resource_plan.plan_result.question')=?)
        ORDER BY id DESC LIMIT ?''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, before, MODE, LIMIT, target, target, CHOICE_LIMIT + 1)).fetchall()
    if len(rows) < 2 or rows[0][0] != parent:
        return None
    choices = []
    for mid, raw in rows[:CHOICE_LIMIT]:
        checked = _checked_plan(db, mid, local_answer_receipts.load_context(raw), depth)
        options = opening(checked['plan']['original'])['options']
        choices.append({'id': mid, 'resource': checked['plan_result']['question'],
                        'label': _quoted([option['name'] for option in options])})
    return {'schema': CHOICE_SCHEMA, 'request': question, 'parent': parent, 'choices': choices,
            'more': len(rows) > CHOICE_LIMIT}


def _newer_plan_answer(db, sid, root, parent, before):
    row = db.execute('''SELECT m.id FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.role='assistant' AND m.id>? AND m.id<?
        AND json_extract(CASE WHEN json_valid(c.payload) THEN c.payload END, '$.response_mode')=?
        AND json_extract(CASE WHEN json_valid(c.payload) THEN c.payload END, '$.resource_plan.plan.root')=?
        ORDER BY m.id DESC LIMIT 1''', (sid, parent, before, MODE, root)).fetchone()
    return row[0] if row else None


def pending(message_id, context):
    if context.get('response_mode') == MODE and isinstance(receipt := context.get(FIELD), dict):
        result = receipt.get('plan_result')
        if isinstance(result, dict) and isinstance(name := result.get('question'), str) and name:
            return {'id': str(message_id), 'resource': name}


def choice_buttons(db, mid, context):
    receipt = context.get(FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if not isinstance(plan, dict) or plan.get('schema') != CHOICE_SCHEMA:
        return []
    checked = _checked_plan(db, mid, context, 0)['plan']
    return [{'id': str(choice['id']), 'label': choice['label'],
             'request': f'接續方案 #{choice["id"]}，{checked["request"]}'} for choice in checked['choices']]


def validate_origin(db, sid, uid, plan):
    user = db.execute("SELECT content FROM messages WHERE id=? AND session_id=? AND role='user'", (uid, sid)).fetchone()
    if (user is None or user[0] != plan['request']
            or capture(db, sid, user[0], uid, expected_parent=plan['parent'], schema=plan['schema']) != plan):
        raise ValueError(ERROR)


def deliver(store, sid, question, context, cancel, draft, retry=None):
    from . import answer_runs
    from .engine import EngineError
    from scripts.learning.runtime import chat_timing, report_chat_stage

    run = uuid4().hex
    with answer_runs.lease(store, run):
        if cancel.is_set():
            raise EngineError('已停止本機方案核對。', 'cancelled')
        uid = answer_runs.begin(store, sid, run, question, context, retry, draft=draft)
        try:
            text, receipt = evaluate(context[FIELD])
            context[FIELD] = receipt
            if cancel.is_set():
                raise EngineError('已停止本機方案核對。', 'cancelled')
            report_chat_stage('chat_finalizing')
            mid = answer_runs.finish(store, run, text, context, [], origin='local_tool', timing=chat_timing())
        except Exception as exc:
            answer_runs.fail(store, run, getattr(exc, 'code', 'unexpected_error'), timing=chat_timing())
            raise
    return {'id': mid, 'content': text, 'run_id': run, 'user_message_id': uid}
