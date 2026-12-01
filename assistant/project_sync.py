"""Compare the local checked-out commit with the dedicated public GitHub repository."""
from functools import partial
import re
import unicodedata

from . import github_public, local_answer_receipts, project_history
from .engine import IIS_CHAT_INTERFACE
from scripts.learning.runtime import web_lookup_allowed


MODE = 'local_remote_project_comparison'
FIELD = 'project_sync'
_REQUEST = re.compile(r'(?:請)? *比較本機專案 *(?:與|和|及) *GitHub *(?:的)?版本[。.!?]?', re.I)
_REMOTE_REQUEST = '查看 GitHub 公開庫最近一次提交。'
_COMMIT_ID = re.compile(r'[0-9a-f]{40}(?:[0-9a-f]{24})?')
_COUNTS = re.compile(rb'([0-9]{1,19})\t([0-9]{1,19})')
_SAMPLE_LIMIT = 3
_INVALID = '本機與 GitHub 版本比對資料無法核對。'


def matches(question):
    return (isinstance(question, str) and len(question) <= 80
            and _REQUEST.fullmatch(unicodedata.normalize('NFKC', question).strip()) is not None)


def accepts(engine, question):
    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed() and matches(question))


def _commit_counts(read, local, remote):
    if local == remote:
        return [0, 0]
    try:
        if read('rev-parse', '--is-shallow-repository', limit=16).strip() != b'false':
            return None
        resolved = read('rev-parse', '--verify', remote + '^{commit}', limit=80).strip()
        if resolved != remote.encode('ascii'):
            return None
        result = read('rev-list', '--left-right', '--count', local + '...' + remote, '--', limit=64)
    except ValueError:
        return None
    match = _COUNTS.fullmatch(result.strip())
    return [int(value) for value in match.groups()] if match else None


def _commit_samples(read, local, remote, counts):
    if counts is None:
        return None
    samples = []
    for side, count in zip(('left', 'right'), counts, strict=True):
        if not count:
            samples.append([])
            continue
        try:
            values = read('rev-list', '--' + side + '-only', f'--max-count={_SAMPLE_LIMIT}',
                          local + '...' + remote, '--', limit=256)
        except ValueError:
            return None
        samples.append(values.decode('ascii', errors='replace').splitlines())
    return samples


def capture(question, work, cancel=None):
    if not matches(question):
        raise ValueError('本機與 GitHub 版本比對格式不符。')
    git, repo, environment = project_history.git_project()
    read = partial(project_history.git_read, git, repo, work, environment, cancel)
    local = read('rev-parse', '--verify', 'HEAD^{commit}', limit=80).decode('ascii', errors='replace').strip()
    if not _COMMIT_ID.fullmatch(local):
        raise ValueError('本機專案的 HEAD 無法核對。')
    remote_snapshot = github_public.capture(_REMOTE_REQUEST, work, cancel)
    github_public.evaluate(remote_snapshot)
    if not remote_snapshot['commits']:
        raise ValueError('GitHub 公開庫沒有回傳可比對的提交。')
    remote = remote_snapshot['commits'][0]['commit']
    counts = _commit_counts(read, local, remote)
    return {'request': question, 'local': local, 'remote': remote_snapshot,
            'counts': counts, 'samples': _commit_samples(read, local, remote, counts)}


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) != {'request', 'local', 'remote', 'counts', 'samples'} or not matches(plan['request'])
            or not isinstance(local := plan['local'], str) or not _COMMIT_ID.fullmatch(local)
            or not isinstance(remote_snapshot := plan['remote'], dict) or remote_snapshot.get('request') != _REMOTE_REQUEST):
        raise ValueError(_INVALID)
    github_public.evaluate(remote_snapshot)
    if not remote_snapshot['commits']:
        raise ValueError(_INVALID)
    remote = remote_snapshot['commits'][0]['commit']
    counts = plan['counts']
    if ((counts is not None and (not isinstance(counts, list) or len(counts) != 2
                                 or any(type(value) is not int or not 0 <= value < 10**19 for value in counts)))
            or ((local == remote) != (counts == [0, 0]))):
        raise ValueError(_INVALID)
    samples = plan['samples']
    if samples is not None:
        if (counts is None or not isinstance(samples, list) or len(samples) != 2
                or any(not isinstance(ids, list) or len(ids) != min(count, _SAMPLE_LIMIT)
                       or any(not isinstance(sha, str) or not _COMMIT_ID.fullmatch(sha) for sha in ids)
                       for ids, count in zip(samples, counts, strict=True))):
            raise ValueError(_INVALID)
        ids = samples[0] + samples[1]
        if len(set(ids)) != len(ids):
            raise ValueError(_INVALID)
    lines = ['本機專案與 GitHub 版本比對', '本機 HEAD', local,
             f'GitHub 遠端預設分支 · {github_public.REPOSITORY}', remote,
             f'遠端查詢時間 · {remote_snapshot["checked_at"]}（UTC）', '']
    if counts == [0, 0]:
        lines.append('兩邊是同一筆提交。')
    elif counts is None:
        lines.append('兩邊提交編號不同。目前的本機 Git 資料不足以核對獨有提交數。')
    else:
        lines.append(f'本機獨有 {counts[0]} 筆提交，GitHub 獨有 {counts[1]} 筆提交。')
        if samples is not None:
            for side, ids in zip(('本機', 'GitHub'), samples, strict=True):
                if ids:
                    lines.extend(('', f'{side}獨有提交（最多列出 {_SAMPLE_LIMIT} 筆）', *ids))
    output = '\n'.join(lines)
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError('回答與保存的 Git 版本比對紀錄不符。')
    return receipt


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate)


def saved_commits(db, mid, context):
    try:
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate)
    except ValueError:
        return None
    plan = receipt['plan']
    remote = plan['remote']['commits'][0]['commit']
    additional = plan['samples'][1] if plan['samples'] is not None else []
    return list(dict.fromkeys([remote, *additional]))
