"""Complete an explicitly displayed old-value choice for a single form field."""
import json
import re

from . import answer_feedback, chat_calculation, form_references, topic_window
from .local_answer_receipts import load_context

FIELD = 'form_choice'
SCOPE = 'form_choice_v1'
CONTINUATION_SCOPE = 'form_choice_v2'
RESUME_SCOPE = 'form_choice_v3'
NAMED_CHOICE_SCOPE = 'form_choice_v4'
_MAX_LINKS = 32
_NUMBERS = '一二三四五六七八九'
_ORDINAL = re.compile(r'(?:我選|就用?|請用|選|填)?第([一二三四五六七八九1-9])(?:筆|個|項|份)?[。.]?')
_JSON_SUFFIX = re.compile(r'[，,][ \t]*(?:另外)?(?:請)?(?:只)?用[ \t]*JSON(?:[ \t]*格式)?[。.]?$', re.I)
_NAMED_SELECTION = re.compile(
    r'(?:請(?:把|將)?)?「([^「」\r\n\x00]{1,60})」的「([^「」\r\n\x00]{1,60})」'
    r'[，,]?[ \t]*(.+)')
_DISPLAYED = re.compile(r'^[ \t]*([0-9]+)[.、)][ \t]*(.+?)[ \t]*$', re.M)
_ASKS = re.compile(r'請(?:你|再)?(?:確認|選擇|選)|哪(?:一)?(?:筆|個|項)')
_ERROR = '舊值選擇與實際顯示的候選或原始登記不符。'


def _displayed_options(text, originals):
    if not _ASKS.search(text):
        return None
    options = []
    values = {row['value'] for row in originals}
    for number, display in _DISPLAYED.findall(text):
        if number != str(len(options) + 1):
            return None
        if display not in values:
            for left, right in (('「', '」'), ('`', '`'), ('**', '**')):
                if display.startswith(left) and display.endswith(right):
                    display = display[len(left):-len(right)]
                    break
        if display not in values or display in options:
            return None
        options.append(display)
    return options if len(options) == len(values) else None


def scope_for(plan):
    if plan.get('operation') == 'named':
        return NAMED_CHOICE_SCOPE
    if plan.get('operation') == 'resume':
        return RESUME_SCOPE
    return CONTINUATION_SCOPE if 'operation' in plan else SCOPE


def _pick(base, question):
    text = question.strip()
    if not 1 <= len(text) <= 160 or '\n' in text or '\r' in text:
        return None
    suffix = _JSON_SUFFIX.search(text)
    requested = text[:suffix.start()].strip() if suffix else text
    ordinal = _ORDINAL.fullmatch(requested)
    options = base['shown']
    if ordinal:
        char = ordinal[1]
        index = int(char) - 1 if char.isascii() else _NUMBERS.index(char)
        selected = options[index] if index < len(options) else None
    else:
        selected = next((value for value in options if requested in (value, f'「{value}」', f'{value}。')), None)
        if selected is None:
            return None
    return {**base, 'selected': selected, 'format': 'json' if suffix else 'text'}


def _answer_before(db, sid, before):
    return db.execute('''SELECT m.id,m.content,u.id,u.content,r.context_json,c.payload
        FROM messages m JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id
        JOIN messages u ON u.id=r.user_message_id AND u.session_id=m.session_id AND u.role='user'
        JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.role='assistant' AND r.status='succeeded'
          AND m.id=(SELECT MAX(id) FROM messages WHERE session_id=? AND id<?)''',
        (sid, sid, before)).fetchone()


def _options(parent):
    parent_id, displayed, _, original_question, initial, saved = parent
    context = load_context(initial)
    feedback = context.get('answer_feedback', {})
    if (context.get('current_request') != original_question or
            load_context(saved).get('answer_feedback') != feedback):
        return None
    reference = feedback.get('form_reference', {})
    if reference.get('state') != 'ambiguous' or len(reference.get('originals', ())) < 2:
        return None
    scope = answer_feedback.form_lookup_scope(original_question)
    if scope is None or (options := _displayed_options(displayed, reference['originals'])) is None:
        return None
    base = {'parent': parent_id, 'subject': scope[0], 'field': scope[1], 'shown': options}
    return base, parent


def _receipt(row):
    initial, saved = load_context(row[4]), load_context(row[5])
    plan = initial.get(FIELD)
    if (isinstance(plan, dict) and initial.get('context_scope') == scope_for(plan)
            and saved.get('context_scope') == scope_for(plan) and saved.get('answer_origin') == 'local_tool'
            and initial.get('current_request') == saved.get('current_request') == row[3]
            and saved.get(FIELD) == plan):
        return plan


def _picked(base, question, previous):
    plan = _pick(base, question)
    if plan is not None and previous != base['parent']:
        plan.update(operation='retry', previous=previous)
    return plan


def _named_selection(question):
    match = _NAMED_SELECTION.fullmatch(question.strip())
    if match:
        return (match[1], match[2]), match[3]


def _choice_scope(previous, question):
    if named := _named_selection(question):
        return named[0]
    last = _receipt(previous)
    if last is not None and last.get('selected') is None:
        return last['subject'], last['field']


def _selection(base, question, previous, between):
    if named := _named_selection(question):
        scope, requested = named
        if scope != (base['subject'], base['field']):
            return None
        if plan := _pick(base, requested):
            plan.update(operation='named', previous=previous, between=list(between))
            return plan
        return None
    if not between:
        return _picked(base, question, previous)


def _pending(db, sid, previous, scope=None):
    """Find the displayed list and replay invalid choices and allowed interruptions."""
    trail = []
    row = previous
    while row is not None:
        plan = _receipt(row)
        if plan is not None and (scope is None or (plan['subject'], plan['field']) == scope):
            if plan.get('selected') is not None:
                return None
        elif scope is not None and _independent(row, scope, plan):
            plan = None
        else:
            break
        if len(trail) >= _MAX_LINKS:
            return None
        trail.append((row, plan))
        row = _answer_before(db, sid, row[2])
    if row is None or (source := _options(row)) is None:
        return None
    base, _ = source
    if scope is not None and (base['subject'], base['field']) != scope:
        return None
    prior_id = base['parent']
    between = []
    for attempt, saved in reversed(trail):
        if saved is None:
            between.append(attempt[0])
            continue
        plan = _selection(base, attempt[3], prior_id, between)
        if plan is None or plan['selected'] is not None or plan != saved or output(plan) != attempt[1]:
            return None
        prior_id = attempt[0]
        between.clear()
    return source, prior_id, between


def _read_plan(selection, previous, between):
    plan = {**selection, 'operation': 'read', 'previous': previous, 'format': 'text'}
    if between:
        plan.update(operation='resume', between=list(between))
    else:
        plan.pop('between', None)
    return plan


def _independent(row, scope, receipt):
    """Only cross completed inline arithmetic or another explicitly named field read."""
    initial, saved = load_context(row[4]), load_context(row[5])
    question = row[3]
    if (initial.get('current_request') != question or saved.get('current_request') != question
            or initial.get('image_inputs') or saved.get('image_inputs')):
        return False
    if initial.get('response_mode') == saved.get('response_mode') == 'local_calculation':
        plan = chat_calculation.parse_request(question)
        if plan is None or initial.get('calculation') != plan:
            return False
        try:
            answer, calculation = chat_calculation.evaluate(plan)
        except ValueError:
            return False
        return row[1] == answer and saved.get('calculation') == calculation
    other = answer_feedback.current_form_scope(question)
    if other is None or other == scope:
        return False
    if receipt is not None:
        return (receipt.get('operation') in ('read', 'resume') and receipt.get('selected') is not None
                and (receipt['subject'], receipt['field']) == other and output(receipt) == row[1])
    return (not any(ctx.get(key) for ctx in (initial, saved) for key in ('context_scope', 'response_mode'))
            and saved.get('answer_origin') == 'model'
            and initial.get('engine_selection', {}).get('interface') == 'local_iis_chat')


def _read_again(db, sid, previous, scope):
    """Replay the selection through intervening validated reads and independent tasks."""
    trail = []
    row = previous
    while row is not None:
        saved = _receipt(row)
        if saved is not None and (saved['subject'], saved['field']) == scope:
            if saved.get('selected') is None:
                return None
            if saved.get('operation') not in ('read', 'resume'):
                break
        elif _independent(row, scope, saved):
            saved = None
        else:
            return None
        if len(trail) >= _MAX_LINKS:
            return None
        trail.append((row, saved))
        row = _answer_before(db, sid, row[2])
    if row is None or (parent := _answer_before(db, sid, row[2])) is None:
        return None
    pending = _pending(db, sid, parent, _choice_scope(parent, row[3]))
    if pending is None:
        return None
    source, choice_parent, choice_gaps = pending
    base, _ = source
    if (base['subject'], base['field']) != scope:
        return None
    selected = _selection(base, row[3], choice_parent, choice_gaps)
    if selected != saved or output(selected) != row[1]:
        return None
    prior_id = row[0]
    between = []
    for attempt, recorded in reversed(trail):
        if recorded is None:
            between.append(attempt[0])
            continue
        plan = _read_plan(selected, prior_id, between)
        if (answer_feedback.current_form_scope(attempt[3]) != scope
                or plan != recorded or output(plan) != attempt[1]):
            return None
        prior_id = attempt[0]
        between.clear()
    return source, _read_plan(selected, prior_id, between)


def capture(store, db, sid, question, before, *, current=True):
    if not 1 <= len(question) <= 160 or (previous := _answer_before(db, sid, before)) is None:
        return None
    if scope := answer_feedback.current_form_scope(question):
        reread = _read_again(db, sid, previous, scope)
        if reread is None:
            return None
        source, plan = reread
    else:
        pending = _pending(db, sid, previous, _choice_scope(previous, question))
        if pending is None:
            return None
        source, choice_parent, choice_gaps = pending
        if (plan := _selection(source[0], question, choice_parent, choice_gaps)) is None:
            return None
    base, parent = source
    initial = load_context(parent[4])
    feedback = initial['answer_feedback']
    since = initial.get(topic_window.FIELD, 0)
    if current:
        if not answer_feedback.scoped_feedback_current(
                store, db, sid, feedback, parent[3], since=since, before=parent[2]):
            if plan.get('operation') in ('read', 'resume'):
                return None
            raise ValueError('舊值候選的登記已變更，請重新查詢原欄位。')
    elif feedback['form_reference'] != form_references.capture(
            db, sid, (base['subject'], base['field']), feedback['form_action']['through_message_id'],
            parent[2], since=since):
        return None
    return plan


def output(plan):
    selected = plan['selected']
    if selected is None:
        return f"這次只有 {len(plan['shown'])} 筆候選，這個筆次不存在。"
    if plan['format'] == 'json':
        return json.dumps({plan['field']: selected}, ensure_ascii=False, separators=(',', ':'))
    if plan.get('operation') in ('read', 'resume'):
        return f"「{plan['subject']}」的「{plan['field']}」是「{selected}」。"
    return f"「{plan['subject']}」的「{plan['field']}」採用「{selected}」。"


def validate_saved(db, mid, context):
    row = db.execute('''SELECT m.session_id,m.content,u.id,u.content,r.context_json
        FROM messages m JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id
        JOIN messages u ON u.id=r.user_message_id AND u.session_id=m.session_id AND u.role='user'
        WHERE m.id=? AND m.role='assistant' AND r.status='succeeded' ''', (mid,)).fetchone()
    if row is None:
        raise ValueError(_ERROR)
    sid, answer, user_id, question, initial = row
    plan = context.get(FIELD)
    if (not isinstance(plan, dict) or not 0 < user_id < mid or context.get('current_request') != question
            or context.get('context_scope') != scope_for(plan)
            or context.get('answer_origin') != 'local_tool' or load_context(initial).get(FIELD) != plan
            or capture(None, db, sid, question, user_id, current=False) != plan or output(plan) != answer):
        raise ValueError(_ERROR)
