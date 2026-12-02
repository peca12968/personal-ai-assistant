"""Read and check local operation receipts against their saved chat rows."""
from .acceptance import strict_json
from .documents import check_citations


MAX_JSON_BYTES = 32 * 1024 * 1024
MAX_TEXT_BYTES = 16000 * 4


def load_context(raw):
    if not isinstance(raw, str) or len(raw.encode('utf-8')) > MAX_JSON_BYTES:
        raise ValueError('回答快照不是有效文字或超過32 MiB。')
    try:
        return strict_json(raw)
    except RecursionError as exc:
        raise ValueError('回答快照巢狀結構過深。') from exc


def checked_row(db, mid, context, mode, field, validate, document_based=False, validate_origin=None,
                answer_limit=MAX_TEXT_BYTES):
    rows = db.execute('''SELECT CASE WHEN length(CAST(m.content AS BLOB))<=? THEN m.content END,
        m.role,m.session_id,r.status,
        CASE WHEN length(CAST(r.context_json AS BLOB))<=? THEN r.context_json END,
        CASE WHEN length(CAST(u.content AS BLOB))<=? THEN u.content END,
        u.role,u.session_id,r.session_id,u.id FROM messages m
        JOIN answer_runs r ON r.answer_message_id=m.id
        JOIN messages u ON u.id=r.user_message_id WHERE m.id=? LIMIT 2''',
        (answer_limit, MAX_JSON_BYTES, MAX_TEXT_BYTES, mid)).fetchall()
    if len(rows) != 1:
        raise ValueError('本機操作缺少唯一完成流程。')
    row = rows[0]
    receipt = validate(context.get(field), row[0], context.get('current_request'))
    plan = receipt['plan']
    initial = load_context(row[4])
    if (row[1] != 'assistant' or row[3] != 'succeeded' or row[6] != 'user'
            or not row[2] == row[7] == row[8] or row[5] != plan['request']
            or context.get('current_request') != plan['request']
            or context.get('engine_selection') is not None or context.get('image_inputs')
            or context.get('memories') != [] or context.get('recent_conversation') != []
            or context.get('earlier_user_excerpts') != []
            or not isinstance(initial, dict) or initial.get('response_mode') != mode
            or initial.get('current_request') != plan['request'] or initial.get(field) != plan):
        raise ValueError('本機操作快照與已完成流程不符。')
    sources = context.get('documents')
    if document_based:
        if sources != plan['documents'] or sources != initial.get('documents'):
            raise ValueError('文件來源與原始回答流程不符。')
        # Citation-shaped text is part of a verbatim document reply.
        checks = [] if document_based == 'literal' else check_citations(row[0], sources['excerpts'])
    else:
        if sources != {'catalog': [], 'excerpts': []}:
            raise ValueError('本機操作快照包含未使用的文件。')
        checks = []
    check = db.execute('''SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END
                          FROM answer_checks WHERE message_id=?''', (MAX_JSON_BYTES, mid)).fetchone()
    if check is None or load_context(check[0]) != checks or any(not item['range_valid'] for item in checks):
        raise ValueError('本機操作的引用檢查與保存來源不符。')
    if validate_origin is not None:
        if not 0 < row[9] < mid:
            raise ValueError('本機操作的提問順序與保存來源不符。')
        validate_origin(db, row[2], row[9], plan)
    return receipt


def read(store, mid, mode, field, validate, *, document_based=False, validate_origin=None):
    with store.connect() as db:
        if validate_origin is not None:
            db.execute('BEGIN')
        row = db.execute('''SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END
                            FROM answer_contexts WHERE message_id=?''', (MAX_JSON_BYTES, mid)).fetchone()
        if row is None:
            return None
        context = load_context(row[0])
        if not isinstance(context, dict) or context.get('response_mode') != mode:
            return None
        return checked_row(db, mid, context, mode, field, validate, document_based, validate_origin)


def validate_saved(db, specs, *, scope_validators=None):
    from . import current_handoff_context, historical_handoff_context, named_topics, scoped_handoff_reply, scoped_handoff_table, scoped_named_topics
    from .companion_profile import TONE_SCOPE, validate_tone_saved

    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if 'answer_contexts' not in tables:
        return
    for mid, raw in db.execute('''SELECT message_id,CASE WHEN length(CAST(payload AS BLOB))<=?
                                THEN payload END FROM answer_contexts''', (MAX_JSON_BYTES,)):
        context = load_context(raw)
        if isinstance(context, dict):
            mode = context.get('response_mode')
            if isinstance(mode, str) and mode in specs:
                checked_row(db, mid, context, mode, *specs[mode])
            scope = context.get('context_scope')
            if scope_validators and isinstance(scope, str) and scope in scope_validators:
                scope_validators[scope](db, mid, context)
            if TONE_SCOPE in context:
                validate_tone_saved(db, mid, context)
            if named_topics.is_bound(context.get(named_topics.FIELD)):
                named_topics.validate_saved(db, mid, context)
            if scoped_named_topics.FIELD in context:
                scoped_named_topics.validate_saved(db, mid, context)
            if scoped_handoff_reply.FIELD in context:
                scoped_handoff_reply.validate_saved(db, mid, context)
            if scoped_handoff_table.FIELD in context:
                scoped_handoff_table.validate_saved(db, mid, context)
            if historical_handoff_context.FIELD in context:
                historical_handoff_context.validate_saved(db, mid, context)
            if current_handoff_context.FIELD in context or current_handoff_context.CHECK_FIELD in context:
                current_handoff_context.validate_saved(db, mid, context)
