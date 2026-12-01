"""Revise one permission in a completed, originally source-checked chat plan."""
import json
import re
from uuid import uuid4

from . import local_answer_receipts, web_permission_plan
from .goal_guidance_sources import standalone_clauses


MODE = 'local_permission_revision'
FIELD = 'permission_revision'
SCHEMA = 'permission_revision_v1'
ERROR = '許可變更與上一則保存的規劃和使用者原話不符。'
STALE = '找不到本對話最新的許可規劃，請核對後再送出。'
LIMIT = 12
_END = re.compile(r'。\s*請(?:按|照|沿用)(?:原本|原來|原)交件條件(?:接續|繼續)[。.!！]?$')
_SELECT = re.compile(r'改用\s*「([^「」。\r\n]{2,44})」')
_NAMED = re.compile(r'更正[：:]\s*(?P<person>[\u3400-\u9fff]{2,4}?)(?P<scope>(?:操作|使用|匯出|借用|拍照|用|進入|複製)[^，,。]{2,43}?)的(?P<decision>(?:許可|授權).+)')
_DEVICE = re.compile(r'(?P<device>[^，,。]{2,42}?)(?:操作|使用)')


def request(question):
    if not isinstance(question, str) or len(question) > 150 or not (end := _END.search(question)):
        return None
    body = question[:end.start()]
    if chosen := _SELECT.fullmatch(body):
        return {'device': chosen[1]}
    if personal := web_permission_plan._SELF.fullmatch(body):
        return {'holder': 'self', 'scope': personal['scope'].strip(), 'status': web_permission_plan._STATES[personal.lastgroup],
                'statement': '你的' + body[personal.end('owner'):]}
    if named := _NAMED.fullmatch(body):
        scope = named['scope']
        equivalent = web_permission_plan._SELF.fullmatch('我的' + scope + named['decision'])
        if equivalent:
            return {'holder': named['person'], 'scope': scope, 'status': web_permission_plan._STATES[equivalent.lastgroup],
                    'statement': body[named.start('person'):]}
    return None


def _earlier_permissions(opening):
    groups = []
    for row in opening['permissions']:
        original = [text for _, text, _ in standalone_clauses(row['source'], comma_before=web_permission_plan._SEPARATOR)]
        rendered = row['statement'].split('，')
        if len(original) != len(rendered):
            raise ValueError(ERROR)
        group = []
        for raw, text in zip(original, rendered):
            records = [record for record in row['records'] if record['source'] == raw]
            if len(records) > 1:
                raise ValueError(ERROR)
            group.append({'text': text, 'record': dict(records[0]) if records else None})
        groups.append(group)
    return groups


def _apply_update(update, groups, opening, selected):
    records = [entry for group in groups for entry in group if entry['record'] and entry['record']['status'] != '限查看']
    if 'device' not in update:
        matches = [entry for entry in records if entry['record']['holder'] == update['holder']
                   and entry['record']['scope'] == update['scope']]
        if len(matches) != 1:
            raise ValueError('這項許可沒有唯一的原話可核對，請填寫完整操作人與設備範圍。')
        entry = matches[0]
        entry['text'] = update['statement']
        entry['record']['status'] = update['status']
        return selected, []
    labels = [match['device'] for entry in records if entry['record']['holder'] == 'self'
              and (match := _DEVICE.fullmatch(entry['record']['scope']))]
    wanted = update['device']
    if labels.count(wanted) != 1:
        choices = list(dict.fromkeys(label for label in labels if label.endswith(wanted)))
        if len(choices) > 1:
            return selected, choices
        raise ValueError('請填寫原規劃裡完整的設備名稱，以便核對同一人的許可。')
    requirements = [*opening['delivery'], *(item['source'] for item in opening['preparation'])]
    if any(label != wanted and any(label in condition for condition in requirements) for label in labels):
        raise ValueError('原準備或交件條件指定了另一台設備。請先確認哪些步驟應隨設備改用。')
    return wanted, []


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) != {'schema', 'request', 'root', 'parent', 'opening', 'updates'}
            or plan['schema'] != SCHEMA or type(plan['root']) is not int or type(plan['parent']) is not int
            or not 0 < plan['root'] <= plan['parent'] or not isinstance(plan['updates'], list)
            or not 1 <= len(plan['updates']) <= LIMIT or plan['request'] != plan['updates'][-1]):
        raise ValueError(ERROR)
    source = plan['opening']
    if (not isinstance(source, dict) or set(source) != {'request', 'selection'}
            or (opening := web_permission_plan.proposal_plan(source['request'])) is None
            or (source['selection'] is not None and (type(source['selection']) is not int
                or not 1 <= source['selection'] <= len(opening['preparation'])))):
        raise ValueError(ERROR)
    raw = json.dumps({'先做': source['selection']}, ensure_ascii=False)
    previous = web_permission_plan.render_model_answer(opening, raw).split('\n')
    groups = _earlier_permissions(opening)
    selected = None
    for text in plan['updates']:
        parsed = request(text)
        if parsed is None:
            raise ValueError(ERROR)
        selected, clarification = _apply_update(parsed, groups, opening, selected)
    lines = ['許可：' + '。'.join('，'.join(entry['text'] for entry in group) for group in groups) + '。']
    if clarification:
        lines.insert(0, '請確認要改用哪一台。' + '或'.join(f'「{name}」' for name in clarification) + '。')
    elif selected:
        lines.insert(0, f'選用「{selected}」的規劃已更新。')
    return '\n'.join([*lines, *previous[1:]]), {'plan': plan}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(ERROR)
    answer, expected = evaluate(receipt.get('plan'))
    if expected != receipt or answer != delivered or expected['plan']['request'] != question:
        raise ValueError(ERROR)
    return receipt


def available(context):
    return context.get('context_scope') == web_permission_plan.SCOPE or context.get('response_mode') == MODE


def capture(db, sid, question, before, *, depth=0, expected_parent=None):
    from . import response_delivery

    if request(question) is None:
        return None
    if depth >= LIMIT:
        raise ValueError(ERROR)
    row = db.execute('''SELECT m.id,m.role,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 1''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, before)).fetchone()
    if row is None or row[1] != 'assistant' or not row[2] or (expected_parent is not None and expected_parent != row[0]):
        raise ValueError(STALE)
    context = local_answer_receipts.load_context(row[2])
    if not isinstance(context, dict) or not available(context):
        raise ValueError(STALE)
    if context.get('response_mode') == MODE:
        def replay_prior(db, sid, uid, plan):
            if uid >= row[0] or capture(db, sid, plan['request'], uid, depth=depth+1, expected_parent=plan['parent']) != plan:
                raise ValueError(ERROR)

        stored = local_answer_receipts.checked_row(db, row[0], context, MODE, FIELD, validate, validate_origin=replay_prior)
        previous = stored['plan']
        plan = {**previous, 'request': question, 'parent': row[0], 'updates': [*previous['updates'], question]}
    else:
        receipt = response_delivery.read_db(db, row[0])
        if not receipt or receipt['method'] != web_permission_plan.METHOD:
            raise ValueError(ERROR)
        opening = context[web_permission_plan.FIELD]
        plan = {'schema': SCHEMA, 'request': question, 'root': row[0], 'parent': row[0], 'updates': [question],
                'opening': {'request': opening['request'], 'selection': web_permission_plan.selected_preparation(opening, receipt['raw_answer'])}}
    evaluate(plan)
    return plan


def validate_origin(db, sid, uid, plan):
    user = db.execute("SELECT content FROM messages WHERE id=? AND session_id=? AND role='user'", (uid, sid)).fetchone()
    if (user is None or user[0] != plan['request']
            or capture(db, sid, user[0], uid, expected_parent=plan['parent']) != plan):
        raise ValueError(ERROR)


def deliver(store, sid, question, context, cancel, draft, retry=None):
    from . import answer_runs
    from .engine import EngineError
    from scripts.learning.runtime import chat_timing, report_chat_stage

    run = uuid4().hex
    with answer_runs.lease(store, run):
        if cancel.is_set():
            raise EngineError('已停止本機許可核對。', 'cancelled')
        uid = answer_runs.begin(store, sid, run, question, context, retry, draft=draft)
        try:
            text, receipt = evaluate(context[FIELD])
            context[FIELD] = receipt
            if cancel.is_set():
                raise EngineError('已停止本機許可核對。', 'cancelled')
            report_chat_stage('chat_finalizing')
            mid = answer_runs.finish(store, run, text, context, [], origin='local_tool', timing=chat_timing())
        except Exception as exc:
            answer_runs.fail(store, run, getattr(exc, 'code', 'unexpected_error'), timing=chat_timing())
            raise
    return {'id': mid, 'content': text, 'run_id': run, 'user_message_id': uid}
