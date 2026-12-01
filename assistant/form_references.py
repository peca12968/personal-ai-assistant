"""Bind explicit form-field reapprovals to earlier user registrations."""
import re

from .goal_guidance_sources import standalone_clauses

_OBJECT = r'「(?P<subject>[^「」\r\n\x00]{1,60})」'
_FIELD = r'(?:「(?P<quoted>[^「」\r\n\x00]{1,60})」|(?P<plain>[\u3400-\u9fff]{2,20}?))'
_LABELS = _OBJECT + '的' + _FIELD
_RESTORE = re.compile(
    rf'(?:(?:我)?(?:已)?(?:確認|確定|核定){_LABELS})'
    r'(?:改回|恢復(?:為)?|重新採用)(?:我(?:在本對話)?)?(?:先前|之前|原先|原本)'
    r'(?:正式)?(?:登記|登錄)的(?:原)?值[。.]?')
_REGISTER = re.compile(
    rf'{_LABELS}(?:正式)?(?:登記|登錄)(?:為|成)「(?P<value>[^「」\r\n\x00]{{1,120}})」[。.]?')
_MAX_ROWS = 48
_MAX_BYTES = 8192


def explicit_restore(text):
    match = _RESTORE.fullmatch(text.strip())
    if match:
        return _pair(match)


def _pair(match):
    return match['subject'], match['quoted'] or match['plain']


def capture(db, sid, scope, through, before, *, since=0):
    """Use the complete bounded set of matching user statements on either side."""
    if scope is None or through >= before:
        return None
    rows = db.execute('''SELECT id,
        CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
        FROM messages WHERE session_id=? AND role='user' AND id>? AND id<?
        AND id NOT IN (SELECT message_id FROM local_memory_messages)
        ORDER BY id DESC LIMIT ?''', (_MAX_BYTES, sid, through, before, _MAX_ROWS)).fetchall()
    reply_id = None
    for mid, text in rows:
        if text is None:
            return None
        if explicit_restore(text) == scope:
            reply_id = mid
            break
        if f'「{scope[0]}」' in text and scope[1] in text:
            return None  # Let a later statement about the same field take priority.
    if reply_id is None:
        return None

    # Search all matching named records before the confirmed action, independent of excerpt ranking.
    originals = db.execute('''SELECT id,
        CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
        FROM messages WHERE session_id=? AND role='user' AND id>=? AND id<=?
        AND instr(content,?)>0 AND instr(content,?)>0
        AND id NOT IN (SELECT message_id FROM local_memory_messages)
        ORDER BY id DESC LIMIT ?''',
        (_MAX_BYTES, sid, since, through, f'「{scope[0]}」', scope[1], _MAX_ROWS + 1)).fetchall()
    if len(originals) > _MAX_ROWS or any(text is None for _, text in originals):
        return {'reply_id': reply_id, 'state': 'incomplete', 'originals': []}
    values = {}
    for mid, text in originals:
        if '登記' not in text and '登錄' not in text:
            continue
        clauses = standalone_clauses(text)
        matches = [_REGISTER.fullmatch(clause) if not question else None for _, clause, question in clauses]
        if not matches or any(match is None for match in matches):
            return {'reply_id': reply_id, 'state': 'incomplete', 'originals': []}
        for match in matches:
            if _pair(match) == scope and match['value'].strip():
                values.setdefault(match['value'], mid)
    if len(values) > 4:
        return {'reply_id': reply_id, 'state': 'ambiguous', 'originals': []}
    sources = [{'message_id': mid, 'value': value} for value, mid in values.items()]
    return {'reply_id': reply_id, 'state': ('resolved' if len(values) == 1 else 'ambiguous' if values else 'missing'),
            'originals': sources}


def validate(reference, through):
    if (not isinstance(reference, dict) or set(reference) != {'reply_id', 'state', 'originals'}
            or type(reference['reply_id']) is not int or not through < reference['reply_id'] < 2**63
            or reference['state'] not in ('resolved', 'ambiguous', 'missing', 'incomplete')
            or not isinstance(reference['originals'], list)):
        raise ValueError('改回舊值的來源格式不符。')
    originals = reference['originals']
    limits = {'resolved': {1}, 'ambiguous': {0, 2, 3, 4}, 'missing': {0}, 'incomplete': {0}}
    if len(originals) not in limits[reference['state']]:
        raise ValueError('改回舊值的來源數量不符。')
    values = set()
    for row in originals:
        if (not isinstance(row, dict) or set(row) != {'message_id', 'value'}
                or type(row['message_id']) is not int or not 1 <= row['message_id'] <= through
                or not isinstance(row['value'], str) or not 1 <= len(row['value']) <= 120
                or not row['value'].strip() or row['value'] in values):
            raise ValueError('改回舊值的原始登記不符。')
        values.add(row['value'])
