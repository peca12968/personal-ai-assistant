"""Persist the unsent 27B learning form in the local database."""
from .acceptance import strict_json
from .chat_drafts import DraftConflict
from .learning_batches import identifier
from .learning_queue import MAX_ITEMS, encoded


MAX_PAYLOAD = 128 * 1024
MAX_REVISION = 2**53 - 1
HISTORY_ROLES = ('user', 'assistant')


def _choices(selection, limit):
    if not isinstance(selection, list) or len(selection) > limit:
        raise ValueError('微調草稿的更正選取格式不符。')
    seen = set()
    for row in selection:
        if (not isinstance(row, dict) or set(row) != {'id', 'revision'}
                or type(row['revision']) is not int or not 1 <= row['revision'] <= MAX_REVISION):
            raise ValueError('微調草稿的更正版本不符。')
        item_id = identifier(row['id'])
        if item_id in seen:
            raise ValueError('微調草稿包含重複的更正。')
        seen.add(item_id)


def validate_case(case):
    if not isinstance(case, dict) or not {'prompt', 'answer'} <= case.keys() <= {
        'prompt', 'answer', 'history', 'alternate_answer', 'recall'
    }:
        raise ValueError('微調題目需包含問題與答案，可選填前文與一種替代答案。')
    if 'recall' in case and case['recall'] is not True:
        raise ValueError('無提示回想欄位只能勾選或省略。')
    values = [case['prompt'], case['answer']]
    if 'alternate_answer' in case:
        values.append(case['alternate_answer'])
    if 'history' in case:
        history = case['history']
        if isinstance(history, list) and len(history) != 2:
            raise ValueError('兩輪驗收前文需依序保存兩輪。')
        for turn in history_turns(case):
            if not isinstance(turn, dict) or set(turn) != set(HISTORY_ROLES):
                raise ValueError('驗收前文每輪需包含使用者和助理欄位。')
            values.extend(turn.values())
    for text in values:
        if (not isinstance(text, str) or len(text) > 2000 or '\0' in text
                or any(0xd800 <= ord(character) <= 0xdfff for character in text)):
            raise ValueError('微調題目、答案、替代答案及各則前文皆需為有效文字，最多 2000 字。')


def history_turns(case):
    if 'history' not in case:
        return ()
    history = case['history']
    return history if isinstance(history, list) else (history,)


def history_messages(case):
    return tuple((role, turn[role]) for turn in history_turns(case) for role in HISTORY_ROLES if turn[role].strip())


def validate(draft):
    required = {'selection', 'holdout', 'second_holdout', 'retention', 'baseline'}
    if not isinstance(draft, dict) or not required <= draft.keys() <= required | {'continue_from'}:
        raise ValueError('微調草稿欄位不符。')
    _choices(draft['selection'], MAX_ITEMS)
    retention = draft['retention']
    if not isinstance(retention, list) or len(retention) != 2:
        raise ValueError('微調草稿需保存兩個自訂對照欄位。')
    for case in [draft['holdout'], draft['second_holdout'], *retention]:
        validate_case(case)
    baseline = draft['baseline']
    if 'continue_from' in draft:
        identifier(draft['continue_from'])
        if baseline is not None:
            raise ValueError('接續微調草稿需由原適配器重新作答，不能同時沿用底座驗收。')
    if baseline is not None:
        required = {'id', 'selection', 'retention'}
        if (not isinstance(baseline, dict) or set(baseline) not in (required, required | {'kind'})
                or not isinstance(baseline['retention'], list) or len(baseline['retention']) > 2):
            raise ValueError('微調草稿的底座參考格式不符。')
        if 'kind' in baseline and (baseline['kind'] != 'fixed_controls' or baseline['retention'] or baseline['selection']):
            raise ValueError('微調草稿的固定底座對照參考不符。')
        identifier(baseline['id'])
        _choices(baseline['selection'], 8)
        for case in baseline['retention']:
            validate_case(case)


def _decode(revision, payload):
    if type(revision) is not int or not 1 <= revision <= MAX_REVISION or not isinstance(payload, str):
        raise ValueError('微調草稿的已保存版本不符。')
    if len(payload.encode('utf-8')) > MAX_PAYLOAD:
        raise ValueError('微調草稿大小超過上限。')
    draft = strict_json(payload)
    validate(draft)
    return {'revision': revision, 'draft': draft}


def read(db):
    row = db.execute('SELECT revision,payload FROM learning_draft WHERE id=1').fetchone()
    return _decode(*row) if row else {'revision': 0, 'draft': None}


def get(store):
    with store.connect() as db:
        return read(db)


def save(store, revision, draft):
    if type(revision) is not int or not 0 <= revision < MAX_REVISION:
        raise ValueError('微調草稿版本無效。')
    validate(draft)
    payload = encoded(draft)
    if len(payload.encode('utf-8')) > MAX_PAYLOAD:
        raise ValueError('微調草稿大小超過上限。')
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        if read(db)['revision'] != revision:
            raise DraftConflict('微調草稿已由另一個分頁更新。目前輸入保留，可重新載入本機版本。')
        db.execute('''INSERT INTO learning_draft(id,revision,payload) VALUES(1,?,?)
            ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,payload=excluded.payload''',
                   (revision + 1, payload))
    return {'revision': revision + 1, 'draft': draft}


def validate_saved(db):
    for draft_id, revision, payload in db.execute('SELECT id,revision,payload FROM learning_draft'):
        if draft_id != 1:
            raise ValueError('微調草稿的保存位置不符。')
        _decode(revision, payload)
