"""Retrieve exact lines from a verified file at a public GitHub commit."""
import base64
import hashlib
import re
import time

from . import github_public, local_answer_receipts, project_source
from .engine import IIS_CHAT_INTERFACE
from scripts.learning.runtime import web_lookup_allowed


MODE = 'public_github_source'
FIELD = 'github_public_source'
_SHA = re.compile(r'[0-9a-f]{40}')
_MAX_FILE = 1024 * 1024
_MAX_EXCERPT = 12000
_INVALID = 'GitHub 檔案原文與保存的來源不符。'


def requested_source(question):
    selected = project_source.requested_source(question, target='GitHub')
    return selected if selected is not None and _SHA.fullmatch(selected['commit']) else None


def accepts(engine, question):
    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed()
            and requested_source(question) is not None)


def file_lines(text):
    return re.findall(r'[^\n]*\n|[^\n]+$', text)


def capture(question, _work, cancel=None):
    selected = requested_source(question)
    if selected is None:
        raise ValueError('GitHub 原文查閱格式不符。')
    return {'request': question, **read_file(selected, cancel)}


def read_file(selected, cancel):
    deadline = time.monotonic() + 12
    _, tree_id = read_commit(selected['commit'], cancel, deadline)
    entry = find_entry(tree_id, selected['path'], cancel, deadline)
    return read_entry(selected, tree_id, entry, cancel, deadline)


def read_commit(commit, cancel, deadline):
    endpoint = f'/repos/{github_public.REPOSITORY}/git/commits/{commit}'
    details = github_public.get_json(endpoint, cancel, deadline=deadline)
    tree = details.get('tree') if isinstance(details, dict) and details.get('sha') == commit else None
    if not isinstance(tree, dict) or not isinstance(tree_id := tree.get('sha'), str) or not _SHA.fullmatch(tree_id):
        raise ValueError('GitHub 提交與檔案樹無法核對。')
    return details, tree_id


def find_entry(tree_id, path, cancel, deadline):
    endpoint = f'/repos/{github_public.REPOSITORY}/git/trees/{tree_id}?recursive=1'
    index = github_public.get_json(endpoint, cancel,
                                 limit=2 * _MAX_FILE, deadline=deadline)
    if (not isinstance(index, dict) or index.get('sha') != tree_id or index.get('truncated') is not False
            or not isinstance(rows := index.get('tree'), list)):
        raise ValueError('GitHub 檔案樹不完整或無法核對。')
    matches = [row for row in rows if isinstance(row, dict) and row.get('path') == path]
    if len(matches) > 1:
        raise ValueError('GitHub 檔案樹有重複路徑，無法核對。')
    return matches[0] if matches else None


def read_entry(selected, tree_id, entry, cancel, deadline):
    if entry is None or entry.get('mode') not in ('100644', '100755') or entry.get('type') != 'blob':
        raise ValueError('指定的 GitHub 提交沒有這份一般檔案。請核對檔名和大小寫。')
    size, blob = entry.get('size'), entry.get('sha')
    if type(size) is not int or not 0 <= size <= _MAX_FILE or not isinstance(blob, str) or not _SHA.fullmatch(blob):
        raise ValueError('GitHub 檔案大小超限或指紋無法核對。')
    text = read_blob(blob, cancel, deadline, expected_size=size)
    lines = file_lines(text)
    if selected['end'] > len(lines):
        raise ValueError(f'當時的檔案共 {len(lines)} 行，請縮小行號範圍。')
    excerpt = ''.join(lines[selected['start'] - 1:selected['end']])
    if len(excerpt) > _MAX_EXCERPT:
        raise ValueError('指定片段太長，請縮小行號範圍。')
    return {**selected, 'tree': tree_id, 'blob': blob, 'text': excerpt}


def blob_digest(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode('ascii') + raw, usedforsecurity=False).hexdigest()


def read_blob(blob, cancel, deadline, *, expected_size=None, max_size=_MAX_FILE):
    if not isinstance(blob, str) or not _SHA.fullmatch(blob):
        raise ValueError('GitHub 檔案指紋無法核對。')
    endpoint = f'/repos/{github_public.REPOSITORY}/git/blobs/{blob}'
    response = github_public.get_json(endpoint, cancel, limit=2 * max_size + 4096, deadline=deadline)
    if (not isinstance(response, dict) or response.get('sha') != blob or type(response.get('size')) is not int
            or (expected_size is not None and response['size'] != expected_size)
            or response.get('encoding') != 'base64' or not isinstance(encoded := response.get('content'), str)):
        raise ValueError('GitHub 回傳的檔案指紋或格式無法核對。')
    if not 0 <= response['size'] <= max_size:
        raise ValueError('GitHub 檔案大小超過此查詢上限。')
    try:
        raw = base64.b64decode(encoded.replace('\n', '').replace('\r', ''), validate=True)
    except ValueError:
        raise ValueError('GitHub 回傳的檔案編碼不符。') from None
    if len(raw) != response['size'] or blob_digest(raw) != blob:
        raise ValueError('GitHub 檔案的實際指紋不符。')
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError('指定 GitHub 檔案無法以 UTF-8 讀取。') from None
    if '\0' in text:
        raise ValueError('指定 GitHub 檔案含二進位資料。')
    return text


def evaluate(plan):
    fields = {'request', 'commit', 'path', 'start', 'end', 'tree', 'blob', 'text'}
    selected = requested_source(plan['request']) if isinstance(plan, dict) and set(plan) == fields else None
    if (selected is None or any(type(plan[key]) is not type(value) or plan[key] != value for key, value in selected.items())
            or any(not isinstance(plan[key], str) or not _SHA.fullmatch(plan[key]) for key in ('tree', 'blob'))
            or not isinstance(text := plan['text'], str) or '\0' in text or len(text) > _MAX_EXCERPT
            or len(file_lines(text)) != selected['end'] - selected['start'] + 1):
        raise ValueError(_INVALID)
    start, end = selected['start'], selected['end']
    span = str(start) if start == end else f'{start}–{end}'
    output = f'GitHub 遠端原文 · {selected["commit"]}\n{selected["path"]} · 第 {span} 行\n\n{text}'
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or receipt['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate)


def saved_source(db, mid, context):
    try:
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate)
    except ValueError:
        return None
    return {key: receipt['plan'][key] for key in ('commit', 'path', 'start', 'end')}
