"""Finish a one-line handoff from a confirmed pair of numbered originals."""
import re
from uuid import uuid4

from . import local_answer_receipts


MODE = 'local_numbered_handoff'
FIELD = 'numbered_handoff'
ERROR = '交接的待選單號或原單已變更，請重新核對。'
STALE = ERROR
_NUMBER = r'[A-Za-z]{1,8}-[0-9]{1,12}'
_NUMBERS = re.compile(rf'(?<![\w-]){_NUMBER}(?![A-Za-z0-9_-])', re.ASCII)
_SUFFIX = (r'[。.]\s*(?:如果|若)(?:還|仍)?有兩份(?:適用|可用)[，,]\s*'
           r'只問(?:我)?(?:要)?選哪(?:個|一個)單號[。.]?')
_OPEN = re.compile(
    r'(?:回到|接續)(?:剛才|剛剛)「(?P<label>[\u3400-\u9fff]{1,32})」(?:那份|的交接)[，,]\s*'
    r'(?:給我|回(?:我)?|輸出)(?:一行|單行)「(?:完整)?工作名稱｜地點｜時段｜原始單號」' + _SUFFIX
)
_CHOICE = re.compile(rf'(?:(?:請用|我選|選|就用)\s*(?:單號\s*)?)?(?P<code>{_NUMBER}|「{_NUMBER}」)[。.]?')
_ORIGINAL = re.compile(
    r'「(?P<name>[\u3400-\u9fff]{2,32})」(?:的)?兩份(?:原單|交接單)(?:均|都)?已(?:核對|確認)'
    r'[，,：:]\s*(?P<rows>[^。\r\n]{1,240})[。.]?'
)
_ROW = re.compile(
    rf'(?P<batch>[\u3400-\u9fff]{{1,15}}批)(?:的)?(?:原始)?單號\s*(?P<code>{_NUMBER})[，,]\s*'
    r'地點\s*[：:]?\s*(?P<place>[^，,；;。｜|:\r\n\x00-\x1f]{1,32})[，,]\s*'
    r'時段\s*[：:]?\s*(?P<time>[^，,；;。｜|\r\n\x00-\x1f]{1,32})'
)
_OPEN_DECISION = re.compile(
    r'兩份(?:都能用|都可以用|(?:都|皆|均)(?:可用|適用))[，,]\s*(?:我)?(?:現在|目前)?(?:還沒|尚未|未)'
    r'(?:選(?:定|擇)?|決定)(?:要)?(?:交接|採用|用)?哪(?:一)?份[。.]?'
)
_UNCERTAIN = re.compile(r'假設|假如|若|如果|引用|引文|範例|暫議|提案|有人|據說|可能')
_UNAVAILABLE = re.compile(r'撤回|作廢|取消|尚未|待確認|待定|待補|未確認|未定|不詳|未知|改用|改選|只用|排除|不適用|[?？]')


def matches(request):
    return isinstance(request, str) and len(request) <= 200 and (
        _OPEN.fullmatch(request) is not None or _CHOICE.fullmatch(request) is not None)


def pair_source(label, users):
    if len(users) < 2:
        return None
    (source_id, original), (decision_id, decision) = users[-2:]
    if original is None or decision is None:
        return None
    pair = _ORIGINAL.fullmatch(original.strip())
    if (pair is None or not pair['name'].startswith(label) or not _OPEN_DECISION.fullmatch(decision.strip())
            or _UNCERTAIN.search(original) or _UNAVAILABLE.search(pair['rows'])
            or any(text is None or (label in text and _NUMBERS.search(text)) for _, text in users[:-2])):
        return None
    rows = [_ROW.fullmatch(part.strip()) for part in re.split(r'[；;]', pair['rows'])]
    if len(rows) != 2 or any(row is None for row in rows):
        return None
    first, second = rows
    if (first['batch'] == second['batch'] or first['code'].casefold() == second['code'].casefold()
            or _NUMBERS.findall(pair['rows']) != [first['code'], second['code']]
            or any(not any(char.isalnum() for char in row[key]) for row in rows for key in ('place', 'time'))):
        return None
    return {'name': pair['name'], 'original': source_id, 'decision': decision_id,
            'rows': [{key: row[key].strip() for key in ('code', 'place', 'time')} for row in rows]}


def question(source):
    first, second = source['rows']
    return f'請問這次要用單號「{first["code"]}」還是「{second["code"]}」？'


def prompt_choice(request, template_end, label, fields, history):
    if (fields[0] not in ('工作名稱', '完整工作名稱') or fields[1:] != ['地點', '時段', '原始單號']
            or not re.fullmatch(_SUFFIX, request[template_end:])):
        return None
    users = [(mid, text) for mid, (role, text) in sorted(history.items()) if role == '使用者']
    if source := pair_source(label, users):
        return question(source), source['decision']
    return None


def pending(context):
    receipt = context.get(FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    return context.get('response_mode') == MODE and isinstance(plan, dict) and plan.get('parent') is None


def capture(db, sid, request, before, *, expected_parent=None):
    if not matches(request):
        return None
    if opening := _OPEN.fullmatch(request):
        if expected_parent is not None:
            return None
        # Keep the latest two user messages and any older same-name source.
        rows = db.execute('''WITH tail AS (
            SELECT id FROM messages WHERE session_id=? AND role='user' AND id<? ORDER BY id DESC LIMIT 2
        ) SELECT id, CASE WHEN length(CAST(content AS BLOB))<=4000 THEN content END FROM messages
          WHERE session_id=? AND role='user' AND id<? AND (id IN (SELECT id FROM tail) OR instr(content,?)>0)
          ORDER BY id LIMIT 129''', (sid, before, sid, before, opening['label'])).fetchall()
        if len(rows) <= 128 and (source := pair_source(opening['label'], rows)):
            return {'request': request, 'root': None if before == 2**63 - 1 else before,
                    'parent': None, 'source': source, 'code': None}
        return None
    choice = _CHOICE.fullmatch(request)['code'].strip('「」')
    row = db.execute('''SELECT m.id,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                       FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id AND m.role='assistant'
                       WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 1''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, before)).fetchone()
    if row is None or row[1] is None or expected_parent not in (None, row[0]):
        return None
    context = local_answer_receipts.load_context(row[1])
    if not isinstance(context, dict) or not pending(context):
        return None
    original = local_answer_receipts.checked_row(
        db, row[0], context, MODE, FIELD, validate, validate_origin=validate_origin)['plan']
    selected = next((item for item in original['source']['rows'] if item['code'].casefold() == choice.casefold()), None)
    if selected is None:
        raise ValueError('請回覆上一則列出的其中一個單號。')
    return {**original, 'request': request, 'parent': row[0], 'code': selected['code']}


def render(plan):
    source = plan['source']
    if plan['parent'] is None:
        return question(source)
    row = next(item for item in source['rows'] if item['code'] == plan['code'])
    return '｜'.join((source['name'], row['place'], row['time'], row['code']))


def validate(receipt, delivered, request):
    try:
        plan = receipt['plan']
        valid = (set(receipt) == {'plan'} and set(plan) == {'request', 'root', 'parent', 'source', 'code'}
                 and plan['request'] == request and type(plan['root']) is int and 0 < plan['root'] < 2**63
                 and (plan['parent'] is None and plan['code'] is None and _OPEN.fullmatch(request) or
                      type(plan['parent']) is int and plan['root'] < plan['parent'] < 2**63
                      and _CHOICE.fullmatch(request))
                 and delivered == render(plan))
    except (KeyError, TypeError, StopIteration, ValueError) as exc:
        raise ValueError(ERROR) from exc
    if not valid:
        raise ValueError(ERROR)
    return receipt


def validate_origin(db, sid, uid, plan):
    user = db.execute("SELECT content FROM messages WHERE id=? AND session_id=? AND role='user'", (uid, sid)).fetchone()
    if user is None or capture(db, sid, user[0], uid, expected_parent=plan['parent']) != plan:
        raise ValueError(ERROR)


def deliver(store, sid, plan, cancel, draft, retry=None):
    from . import answer_runs
    from .context import make_context
    from .engine import EngineError
    from scripts.learning.runtime import chat_timing, report_chat_stage

    run = uuid4().hex
    request = plan['request']
    context = make_context(request, [], [])
    context.update(response_mode=MODE, documents={'catalog': [], 'excerpts': []}, **{FIELD: plan})
    with answer_runs.lease(store, run):
        if cancel.is_set():
            raise EngineError('已停止這次交接。', 'cancelled')
        uid = answer_runs.begin(store, sid, run, request, context, retry, draft=draft)
        try:
            plan = context[FIELD]
            text = render(plan)
            context[FIELD] = {'plan': plan}
            if cancel.is_set():
                raise EngineError('已停止這次交接。', 'cancelled')
            report_chat_stage('chat_finalizing')
            mid = answer_runs.finish(store, run, text, context, [], origin='local_tool', timing=chat_timing())
        except Exception as exc:
            answer_runs.fail(store, run, getattr(exc, 'code', 'unexpected_error'), timing=chat_timing())
            raise
    return {'id': mid, 'content': text, 'run_id': run, 'user_message_id': uid}
