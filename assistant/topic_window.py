"""Limit ordinary Web questions to an explicitly selected active topic."""
import re
import unicodedata

from .context import _instruction_text, context_reset, current_message_only, is_followup
from .named_topics import opening_title


FIELD = 'topic_history_since'
_MAX_ID = 2**63 - 1
_CHANGE = re.compile(
    r'^(?:(?:好|好的)[,。]\s*)?(?:請\s*|please\s+)?'
    r'(?:換個話題|換一個話題|另起話題|另外一件事|新問題|new topic|unrelated question|change the subject)'
    r'(?=[ \t]*(?:$|[,。:!\r\n]))', re.IGNORECASE,
)
_RETURN = re.compile(r'^(?:(?:那就?|請)\s*|(?:then|please)\s+)?(?:回到|接回|(?:back|return) to\b)', re.IGNORECASE)
_HISTORICAL = re.compile(
    r'回到|接回|前一個話題|舊話題|舊(?:工作|任務|版本|資料)|先前|之前|更早|較早|上上[一則輪次]|'
    r'前文|對照|比對|跨話題|\b(?:prior|earlier|previous|before|back to|compare)\b', re.IGNORECASE,
)
_NAMED_SCOPE = re.compile(
    r'^(?:關於|就|針對)[ \t]*「([^「」『』\x00-\x1f\x7f]{2,48})」'
    r'(?:這(?:個|項)話題)?[ \t]*[，,：:][ \t]*(?=\S)',
)
_NAMED_CROSS_SCOPE = re.compile(r'比較|以前|(?:上一個|另一個|其他)話題')


def _change(text, visible):
    return (_CHANGE.match(visible) is not None and _HISTORICAL.search(visible) is None
            and context_reset(text))


def _candidate(text, include_named):
    prefix = unicodedata.normalize('NFKC', text).lstrip()
    return bool(_CHANGE.match(prefix) or _RETURN.match(prefix) or (include_named and opening_title(text)))


def lower_bound(store, sid, question, before=None):
    from scripts.learning.runtime import web_chat_routes_allowed

    if not web_chat_routes_allowed():
        return 0
    visible = _instruction_text(question.strip(), mask_unclosed=True)
    if _change(question, visible):
        return _MAX_ID
    if _HISTORICAL.search(visible):
        return 0
    scope = _NAMED_SCOPE.match(question.lstrip())
    if scope is None and not is_followup(question):
        return 0
    if scope is not None and (context_reset(question) or _NAMED_CROSS_SCOPE.search(visible)):
        return 0
    with store.connect() as db:
        db.create_function('topic_opening_prefix', 2, _candidate, deterministic=True)
        rows = db.execute('''SELECT id, CASE WHEN length(CAST(content AS BLOB))<=64004 THEN content END
            FROM messages WHERE session_id=? AND role='user' AND id<?
            AND id NOT IN (SELECT message_id FROM local_memory_messages)
            AND topic_opening_prefix(substr(content,1,96),?)
            ORDER BY id DESC LIMIT 32''', (sid, before if before is not None else _MAX_ID, scope is not None))
        for mid, text in rows:
            if text is None:
                return 0
            visible = _instruction_text(text.lstrip(), mask_unclosed=True)
            if _RETURN.match(visible):
                return 0
            if scope is not None:
                title = opening_title(text)
                if title is not None or _CHANGE.match(visible):
                    if (title == scope[1] and not _HISTORICAL.search(visible)
                            and not _NAMED_CROSS_SCOPE.search(visible) and not current_message_only(text)):
                        return mid
                    return 0
            if _change(text, visible):
                return mid
    return 0
