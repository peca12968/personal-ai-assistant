"""Copy a single explicitly supplied inline quotation."""

import re

from .literal_request_v1 import sha


_REQUEST = re.compile(r'(?:請)?逐字讀回這句引文「([^「」\x00-\x1f]{1,160})」。?')


def parse(question):
    match = _REQUEST.fullmatch(question) if isinstance(question, str) and len(question) <= 180 else None
    if not match:
        return None
    try:
        question_digest = sha(question)
    except UnicodeError:
        return None
    return dict(schema='local_transcription_plan_v4', request=question, request_sha256=question_digest,
                content_range=list(match.span(1)), source_sha256=sha(match[1]),
                outer_delimiters=['「', '」'], outer_quotes='omit')
