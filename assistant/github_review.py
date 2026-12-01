"""Show bounded file changes for recent commits in the configured public repository."""
import re
import time
import unicodedata

from . import github_public, local_answer_receipts
from .engine import IIS_CHAT_INTERFACE
from scripts.learning.runtime import web_lookup_allowed


MODE = 'public_github_review'
FIELD = 'github_public_review'
_QUESTION = re.compile(
    r'(?:請 *(?:幫我 *)?|幫我 *)?(?:(?:查看|查詢|整理) *)?(?:(?P<owner>我的)|到|去|上)? *'
    rf'GitHub *(?P<repo>公開庫|{re.escape(github_public.REPOSITORY)})? *'
    r'(?:(?:看一下|看下|看看|查一下|查看) *)?(?P<project>這個專案|這個庫)? *'
    r'(?:最近|最新) *(?:(?P<count>[1-5一二兩三四五]) *(?:筆|次) *(?:提交 *)?)?'
    r'(?:改了什麼|有哪些變更|改動了哪些檔案|變更摘要)[。.!?]?', re.I,
)
_FILE_LIMIT = 8
_STATUS = {'added': '新增', 'removed': '刪除', 'modified': '修改', 'renamed': '更名',
           'copied': '複製', 'changed': '變更', 'unchanged': '未變更'}
_INVALID = 'GitHub 提交的檔案變更無法核對。'


def requested_listing(question):
    if not isinstance(question, str) or len(question) > 160:
        return None
    match = _QUESTION.fullmatch(unicodedata.normalize('NFKC', question).strip())
    if match and any(match[key] for key in ('owner', 'repo', 'project')):
        return f'查看 GitHub 公開庫最近{match["count"] or "三"}筆提交。'
    return None


def accepts(engine, question):
    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed()
            and requested_listing(question) is not None)


def _path(value):
    return (isinstance(value, str) and 0 < len(value) <= 512 and value.isprintable() and len(value.encode('utf-8')) <= 512
            and not any(part in ('', '.', '..') for part in value.split('/')))


def _check_files(files):
    if not isinstance(files, list) or len(files) > _FILE_LIMIT:
        raise ValueError(_INVALID)
    seen = set()
    for row in files:
        if (not isinstance(row, dict) or set(row) != {'path', 'status', 'previous'}
                or not _path(path := row['path']) or path in seen
                or not isinstance(status := row['status'], str) or status not in _STATUS):
            raise ValueError(_INVALID)
        previous = row['previous']
        if status == 'renamed' or previous is not None:
            if status not in ('renamed', 'copied') or not _path(previous) or previous == path:
                raise ValueError(_INVALID)
        seen.add(path)


def _fetch_files(commit, cancel, deadline):
    endpoint = f'/repos/{github_public.REPOSITORY}/commits/{commit}?per_page={_FILE_LIMIT}&page=1'
    details = github_public.get_json(endpoint, cancel, limit=2 * 1024 * 1024, deadline=deadline)
    if not isinstance(details, dict) or details.get('sha') != commit or not isinstance(raw := details.get('files'), list):
        raise ValueError(_INVALID)
    if not all(isinstance(row, dict) for row in raw[:_FILE_LIMIT]):
        raise ValueError(_INVALID)
    files = [{'path': row.get('filename'), 'status': row.get('status'), 'previous': row.get('previous_filename')}
             for row in raw[:_FILE_LIMIT]]
    _check_files(files)
    return files


def capture(question, _work, cancel=None):
    listing_request = requested_listing(question)
    if listing_request is None:
        raise ValueError('GitHub 變更查閱格式不符。')
    listing = github_public.capture(listing_request, None, cancel)
    github_public.evaluate(listing)
    deadline = time.monotonic() + 18
    changes = []
    for row in listing['commits']:
        commit = row['commit']
        try:
            files = _fetch_files(commit, cancel, deadline)
        except ValueError:
            files = None
        changes.append({'commit': commit, 'files': files})
    return {'request': question, 'listing': listing, 'changes': changes}


def evaluate(plan):
    if not isinstance(plan, dict) or set(plan) != {'request', 'listing', 'changes'}:
        raise ValueError(_INVALID)
    request = requested_listing(plan['request'])
    if request is None or not isinstance(listing := plan['listing'], dict) or listing.get('request') != request:
        raise ValueError(_INVALID)
    github_public.evaluate(listing)
    changes, commits = plan['changes'], listing['commits']
    if not isinstance(changes, list) or len(changes) != len(commits):
        raise ValueError(_INVALID)
    lines = [f'GitHub 遠端公開庫 {github_public.REPOSITORY}',
             f'預設分支 · 查詢時間 {listing["checked_at"]}（UTC）',
             f'每筆最多顯示 {_FILE_LIMIT} 個變更檔案，可開啟提交連結查閱其餘內容。']
    for row, change in zip(commits, changes):
        if not isinstance(change, dict) or set(change) != {'commit', 'files'} or change['commit'] != row['commit']:
            raise ValueError(_INVALID)
        lines.extend(('', row['commit'], row['date'] + ' · ' + (row['subject'] or '（無標題）')))
        files = change['files']
        if files is None:
            lines.append('這筆提交的檔案變更未能核對。')
            continue
        _check_files(files)
        for file in files:
            path = file['path'] if file['previous'] is None else f'{file["previous"]} → {file["path"]}'
            lines.append(f'• {_STATUS[file["status"]]} {path}')
        if not files:
            lines.append('GitHub 未回傳變更檔案。')
    if not commits:
        lines.extend(('', '此查詢未回傳提交。'))
    output = '\n'.join(lines)
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def saved_commits(db, mid, context):
    try:
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate)
    except ValueError:
        return None
    return [row['commit'] for row in receipt['plan']['listing']['commits']]
