"""Fill a verified tool setting from the next message in its conversation."""
import re
import unicodedata

from . import github_change, local_answer_receipts, web_game_draft, web_tool_task
from scripts.daily_counts import COUNT, number


MODE = 'public_github_tool_continuation'
FIELD = 'github_tool_continuation'
GAME_MODE = 'local_game_tool_continuation'
GAME_FIELD = 'game_tool_continuation'
FIELDS = {MODE: FIELD, GAME_MODE: GAME_FIELD}
_PREFIX = r'(?:補上[：:]? *)?'
_PATH = re.compile(rf'{_PREFIX}(?:檔名|路徑)(?:是|為)? *「([^「」\r\n]{{1,200}})」[。.!?？]?')
_RANGE = re.compile(rf'{_PREFIX}第 *([1-9][0-9]{{0,5}})(?: *[-–到至] *([1-9][0-9]{{0,5}}))? *行[。.!?]?')
_FIRST = re.compile(rf'{_PREFIX}前 *([1-9][0-9]{{0,5}}) *行[。.!?]?')
_GAME_VALUE = re.compile(rf'{_PREFIX}(?:(?P<label>時限|秒數|格數|關卡數|關數)(?:是|為)? *)?'
                         rf'(?P<value>{COUNT}) *(?P<unit>秒|格|關)[。.!?]?')
_GAME_KEYS = {unit: key for key, unit in web_game_draft.UNITS.items()}
_GAME_LABELS = {'時限': '秒', '秒數': '秒', '格數': '格', '關卡數': '關', '關數': '關'}
_INVALID = '工具補答與保存的欄位或來源不符。'


def parse(question):
    if not isinstance(question, str) or len(question) > 240:
        return None
    question = question.strip()
    if match := _PATH.fullmatch(question):
        return 'path', match[1]
    text = unicodedata.normalize('NFKC', question)
    if match := _RANGE.fullmatch(text):
        return 'lines', [int(match[1]), int(match[2] or match[1])]
    if match := _FIRST.fullmatch(text):
        return 'lines', [1, int(match[1])]
    if match := _GAME_VALUE.fullmatch(text):
        if match['label'] is None or _GAME_LABELS[match['label']] == match['unit']:
            return _GAME_KEYS[match['unit']], number(match['value'])
    return None


def mode(draft):
    return GAME_MODE if isinstance(draft, dict) and 'game' in draft else MODE


def _merge(previous, field, value):
    game = previous['game'] if mode(previous) == GAME_MODE else None
    settings = game if game is not None else previous
    if field not in settings:
        return None
    if settings[field] is not None:
        raise ValueError('這個欄位已經有值。請只補這次缺少的欄位。')
    if game is not None:
        if not web_game_draft.valid_value(field, value):
            low, high = web_game_draft.LIMITS[field]
            raise ValueError(f'{web_game_draft.LABELS[field]}須為 {low} 至 {high} {web_game_draft.UNITS[field]}。')
        draft = {'game': {**game, field: value},
                 'options': {key: values for key, values in previous['options'].items() if key != field}}
        web_game_draft.render(draft)
    else:
        draft = {**previous, field: value}
        web_tool_task.github_query(draft)
    return draft


def resolve(db, sid, question, *, before=None, allow_previous=True):
    supplied = parse(question)
    if supplied is None:
        return None
    row = db.execute('''SELECT m.id,m.role,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND (? IS NULL OR m.id<?) ORDER BY m.id DESC LIMIT 1''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, before, before)).fetchone()
    if row is None or row[1] != 'assistant' or row[2] is None:
        return None
    context = local_answer_receipts.load_context(row[2])
    if not isinstance(context, dict):
        return None
    previous_mode = context.get('response_mode')
    if allow_previous and isinstance(previous_mode, str) and previous_mode in FIELDS:
        source_field = FIELDS[previous_mode]
        stored = context.get(source_field)
        if not isinstance(stored, dict) or not isinstance(stored.get('metadata'), dict) or not stored['metadata'].get('tool_pending'):
            return None
        receipt = local_answer_receipts.checked_row(db, row[0], context, previous_mode, source_field,
                                                   validator(previous_mode),
                                                   validate_origin=_validate_first_origin)
        previous = receipt['plan']['draft']
    else:
        previous = web_tool_task.saved_draft(db, row[0], context)
    if previous is None or (draft := _merge(previous, *supplied)) is None:
        return None
    return row[0], draft


def capture(question, origin, cancel):
    answer_id, draft = origin
    canonical = web_tool_task.github_query(draft) if mode(draft) == MODE else None
    evidence = github_change.capture(canonical, cancel) if canonical is not None else None
    return {'request': question, 'answer_id': answer_id, 'draft': draft, 'evidence': evidence}


def evaluate(plan):
    supplied = (parse(plan['request']) if isinstance(plan, dict)
                and set(plan) == {'request', 'answer_id', 'draft', 'evidence'} else None)
    if supplied is None or type(plan['answer_id']) is not int or not 1 <= plan['answer_id'] < 2**63:
        raise ValueError(_INVALID)
    draft = plan['draft']
    evidence = plan['evidence']
    field, value = supplied
    if mode(draft) == GAME_MODE:
        output, metadata = web_game_draft.render(draft)
        if evidence is not None or draft['game'].get(field) != value:
            raise ValueError(_INVALID)
        return output, {'plan': plan, 'output': output, 'metadata': metadata}
    canonical = web_tool_task.github_query(draft)
    if draft.get(field) != value:
        raise ValueError(_INVALID)
    if canonical is None:
        if evidence is not None:
            raise ValueError(_INVALID)
        output, pending = web_tool_task.github_question(draft)
        metadata = {'tool_pending': pending}
    else:
        if not isinstance(evidence, dict) or evidence.get('request') != canonical:
            raise ValueError(_INVALID)
        output, _ = github_change.evaluate(evidence)
        metadata = web_tool_task.github_metadata(evidence)
    return output, {'plan': plan, 'output': output, 'metadata': metadata}


def validate(receipt, delivered, question):
    return _validate(receipt, delivered, question, MODE)


def validate_game(receipt, delivered, question):
    return _validate(receipt, delivered, question, GAME_MODE)


def _validate(receipt, delivered, question, expected_mode):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if (output != delivered or receipt != expected or expected['plan']['request'] != question
            or mode(expected['plan']['draft']) != expected_mode):
        raise ValueError(_INVALID)
    return receipt


def _check_origin(db, sid, user_message_id, plan, *, allow_previous):
    source = resolve(db, sid, plan['request'], before=user_message_id, allow_previous=allow_previous)
    if source != (plan['answer_id'], plan['draft']):
        raise ValueError(_INVALID)


def _validate_first_origin(db, sid, user_message_id, plan):
    _check_origin(db, sid, user_message_id, plan, allow_previous=False)


def validate_origin(db, sid, user_message_id, plan):
    _check_origin(db, sid, user_message_id, plan, allow_previous=True)


def saved_result(db, mid, context):
    selected = context['response_mode']
    return local_answer_receipts.checked_row(db, mid, context, selected, FIELDS[selected], validator(selected),
                                             validate_origin=validate_origin)


def validator(selected_mode):
    return validate_game if selected_mode == GAME_MODE else validate
