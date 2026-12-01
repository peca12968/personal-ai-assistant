"""Allocate document IDs permanently, including IDs in pre-upgrade receipts."""
import json
import re


_CREATE_TABLE = """CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL REFERENCES sessions(id),
    name TEXT NOT NULL, source_path TEXT NOT NULL, path_key TEXT NOT NULL,
    content TEXT NOT NULL, sha256 TEXT NOT NULL, encoding TEXT NOT NULL, size_bytes INTEGER NOT NULL,
    imported_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, UNIQUE(session_id, path_key))"""
_COLUMNS = 'id,session_id,name,source_path,path_key,content,sha256,encoding,size_bytes,imported_at'
_HISTORY = (
    ('answer_contexts', 'payload'), ('answer_runs', 'context_json'),
    ('answer_checks', 'payload'), ('answer_deliveries', 'payload'),
    ('task_runs', 'plan_json'), ('task_runs', 'result_json'),
    ('autonomous_goals', 'sources_json'), ('autonomous_steps', 'observation_json'),
    ('autonomous_handoffs', 'context_json'), ('autonomous_csv_sources', 'config_json'),
    ('autonomous_conversations', 'context_json'), ('autonomous_conversation_history', 'context_json'),
    ('autonomous_partial_rechecks', 'receipt_json'), ('autonomous_comparison_resumes', 'receipt_json'),
)
_SHA256 = re.compile('[0-9a-f]{64}')


def _identity(number, digest):
    # Bare requested ranges may refer to absent documents and do not reserve IDs.
    return (type(number) is int and 0 < number <= 9223372036854775807
            and isinstance(digest, str) and _SHA256.fullmatch(digest) is not None)


def _saved_document_ids(value):
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            if isinstance(item.get('name'), str):
                number = item.get('document_id', item.get('id'))
                if _identity(number, item.get('sha256')):
                    yield number
                matches = item.get('matches')
                if isinstance(matches, list):
                    for pair in matches:
                        if isinstance(pair, list) and len(pair) == 2 and _identity(*pair):
                            yield pair[0]
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def create_document_table(db):
    """Create or upgrade inside the Store initialization write transaction."""
    old = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='documents'").fetchone()
    if old is None:
        db.execute(_CREATE_TABLE)
        return
    if 'AUTOINCREMENT' in old[0].upper():
        return

    last_id = db.execute('SELECT COALESCE(MAX(id),0) FROM documents').fetchone()[0]
    for table, column in _HISTORY:
        for (payload,) in db.execute(f'SELECT {column} FROM {table} WHERE {column} IS NOT NULL'):
            try:
                value = json.loads(payload)
            except (ValueError, TypeError, RecursionError):
                # The backup validator can still report invalid receipts.
                continue
            last_id = max(last_id, max(_saved_document_ids(value), default=0))

    db.execute('ALTER TABLE documents RENAME TO documents_before_sequence')
    db.execute(_CREATE_TABLE)
    db.execute(f'INSERT INTO documents({_COLUMNS}) SELECT {_COLUMNS} FROM documents_before_sequence')
    db.execute('DROP TABLE documents_before_sequence')
    if not db.execute("UPDATE sqlite_sequence SET seq=? WHERE name='documents'", (last_id,)).rowcount:
        db.execute("INSERT INTO sqlite_sequence(name,seq) VALUES('documents',?)", (last_id,))
