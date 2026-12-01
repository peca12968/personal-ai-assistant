"""Frozen syntax for copying the sole inline quoted value of a named field."""
import re

from .literal_request_v1 import MAX_CHARS, sha


_VALUE = r'[^「」『』\x00-\x1f\x7f-\x9f\ufeff]+'
FIELD_PATTERN = r'標籤|代號|代碼|編號|字串'
_DECLARATION = (
    r'[ \t]*(?:[A-Za-z0-9\u3400-\u9fff -]{0,16}(?:欄|格|牌|卡|表|單|回條)的)?'
    rf'(?P<field>{FIELD_PATTERN})(?:目前(?:填寫|填|為|是)|(?:填寫|填|標示)為|為|是)[ \t]*'
    rf'(?:「(?P<corner>{_VALUE})」|『(?P<double>{_VALUE})』)[。．.][ \t]*'
)
_REQUEST = re.compile(
    _DECLARATION +
    r'(?:請)?(?:只|僅)(?:回覆|回|輸出|照錄)(?:一行)?(?P=field)'
    r'(?:[，,][ \t]*(?:不加|不要加)(?:引號|說明))?[。．.!！]?[ \t]*'
)


_HISTORICAL_DECLARATION = re.compile(r'[ \t]*(?:(?:正式核定|正式更正)[：:][ \t]*)?' + _DECLARATION)


def declared_value_range(text, field):
    if len(text) > MAX_CHARS:
        return None
    match = _HISTORICAL_DECLARATION.fullmatch(text) or _REQUEST.fullmatch(text)
    if match is None or match['field'] != field:
        return None
    start, end = match.span('corner' if match['corner'] is not None else 'double')
    return (start, end) if text[start:end].strip() else None


def parse(question):
    if not isinstance(question, str) or not 1 <= len(question) <= MAX_CHARS:
        return None
    if not (match := _REQUEST.fullmatch(question)):
        return None
    start, end = match.span('corner' if match['corner'] is not None else 'double')
    source = question[start:end]
    if not source.strip():
        return None
    try:
        request_hash = sha(question)
        source_hash = sha(source)
    except UnicodeError:
        return None
    return {'schema': 'local_transcription_plan_v3', 'request': question, 'request_sha256': request_hash,
            'content_range': [start, end], 'source_sha256': source_hash,
            'outer_delimiters': [question[start - 1], question[end]], 'outer_quotes': 'omit'}
