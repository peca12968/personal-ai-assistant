"""Read and save a bounded history snapshot of the configured public GitHub repository."""
from contextlib import closing
from datetime import UTC, datetime
from http.client import HTTPException, HTTPSConnection
import re
import time
import unicodedata

from . import local_answer_receipts
from .acceptance import strict_json
from .engine import EngineError, IIS_CHAT_INTERFACE
from scripts.learning.runtime import web_lookup_allowed


MODE = 'public_github_history'
FIELD = 'github_public_history'
REPOSITORY = 'peca12968/personal-ai-assistant'
_REQUEST = re.compile(r'(?:請)? *(?:查詢|查看|列出) *GitHub *公開庫 *最近 *'
                      r'([1-5一二兩三四五]) *(?:次|筆) *提交[。.!?]?', re.I)
_SHA = re.compile(r'[0-9a-f]{40}')
_TIMESTAMP = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z')
_MAX_BODY = 256 * 1024
_MAX_TITLE = 220
_INVALID = 'GitHub 回傳的提交資料無法核對。'


def requested_count(question):
    if isinstance(question, str) and len(question) <= 80:
        match = _REQUEST.fullmatch(unicodedata.normalize('NFKC', question).strip())
        if match:
            value = match[1]
            return int(value) if value.isascii() else '一二三四五'.index(value.replace('兩', '二')) + 1
    return None


def accepts(engine, question):
    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed()
            and requested_count(question) is not None)


def _check(deadline, cancel):
    if cancel is not None and cancel.is_set():
        raise EngineError('已停止 GitHub 查詢。', 'cancelled')
    if time.monotonic() >= deadline:
        raise ValueError('GitHub 查詢逾時，請稍後重試。')


def get_json(path, cancel, *, limit=_MAX_BODY, deadline=None):
    if deadline is None:
        deadline = time.monotonic() + 8
    headers = {'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2026-03-10',
               'User-Agent': 'personal-ai-assistant-local'}
    data = bytearray()
    try:
        _check(deadline, cancel)
        with closing(HTTPSConnection('api.github.com', timeout=3)) as connection:
            connection.request('GET', path, headers=headers)
            with connection.getresponse() as response:
                _check(deadline, cancel)
                if response.status != 200:
                    raise ValueError(f'GitHub 公開庫查詢目前未成功（HTTP {response.status}）。')
                while chunk := response.read1(16384):
                    _check(deadline, cancel)
                    data.extend(chunk)
                    if len(data) > limit:
                        raise ValueError('GitHub 回傳的資料超過查詢上限。')
    except TimeoutError:
        raise ValueError('GitHub 查詢逾時，請稍後重試。') from None
    except (OSError, HTTPException):
        raise ValueError('無法連線到 GitHub 公開 API，請稍後重試。') from None
    _check(deadline, cancel)
    try:
        return strict_json(data.decode('utf-8'))
    except (ValueError, RecursionError):
        raise ValueError('GitHub 回傳的資料無法核對。') from None


def _fetch(count, cancel):
    return get_json(f'/repos/{REPOSITORY}/commits?per_page={count}', cancel)


def _title(message):
    first_line = message.partition('\n')[0].removesuffix('\r')
    text = ''.join(char if char.isprintable() else ascii(char)[1:-1] for char in first_line[:_MAX_TITLE + 1])
    return text if len(text) <= _MAX_TITLE else text[:_MAX_TITLE - 1] + '…'


def _is_timestamp(value):
    if not isinstance(value, str) or not _TIMESTAMP.fullmatch(value):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def capture(question, _work, cancel=None):
    count = requested_count(question)
    if count is None:
        raise ValueError('GitHub 公開庫查詢格式不符。')
    raw = _fetch(count, cancel)
    if not isinstance(raw, list) or len(raw) > count:
        raise ValueError(_INVALID)
    try:
        rows = [{'commit': row['sha'], 'date': row['commit']['committer']['date'],
                 'subject': _title(row['commit']['message'])} for row in raw]
    except (AttributeError, KeyError, TypeError):
        raise ValueError(_INVALID) from None
    observed = datetime.now(UTC).isoformat(timespec='seconds').replace('+00:00', 'Z')
    return {'request': question, 'repository': REPOSITORY, 'checked_at': observed, 'commits': rows}


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) != {'request', 'repository', 'checked_at', 'commits'}
            or plan['repository'] != REPOSITORY or (count := requested_count(plan['request'])) is None
            or not _is_timestamp(observed := plan['checked_at'])
            or not isinstance(rows := plan['commits'], list) or len(rows) > count):
        raise ValueError(_INVALID)
    lines = [f'GitHub 遠端公開庫 {REPOSITORY}', f'預設分支 · 查詢時間 {observed}（UTC）']
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {'commit', 'date', 'subject'}
                or not isinstance(commit := row['commit'], str) or not _SHA.fullmatch(commit) or commit in seen
                or not _is_timestamp(date := row['date'])
                or not isinstance(subject := row['subject'], str) or len(subject) > _MAX_TITLE
                or not (subject or ' ').isprintable()):
            raise ValueError(_INVALID)
        seen.add(commit)
        lines.extend(('', commit, f'{date} · {subject or "（無標題）"}'))
    if not rows:
        lines.extend(('', '此查詢未回傳提交。'))
    output = '\n'.join(lines)
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or question != expected['plan']['request']:
        raise ValueError('回答與保存的 GitHub 查詢紀錄不符。')
    return receipt


def saved_commits(db, message_id, context):
    try:
        receipt = local_answer_receipts.checked_row(db, message_id, context, MODE, FIELD, validate)
    except ValueError:
        return None
    return [row['commit'] for row in receipt['plan']['commits']]
