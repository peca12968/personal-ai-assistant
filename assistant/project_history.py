"""Read commit metadata for the assistant's own local repository."""
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryFile
import unicodedata

from . import local_answer_receipts
from .engine import EngineError, IIS_CHAT_INTERFACE
from scripts.learning.runtime import web_lookup_allowed


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODE = 'local_project_history'
FIELD = 'project_history'
_PROJECT_LABEL = 'personal-ai-assistant'
_NUMBERS = '一二三四五六七八九十'
_REQUEST = re.compile(r'(?:請)?(?:查閱|查看|查|列出|顯示|讀取) *本機專案 *最近 *'
                      r'(?P<count>[1-9]|10|[一二三四五六七八九十]) *(?:次|筆|個) *(?:Git *)?提交[。!?]?', re.I)
_HASH = re.compile(r'[0-9a-f]{40}(?:[0-9a-f]{24})?')
_DATE = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:Z|[+-][0-9]{2}:[0-9]{2})')
_MAX_PATHS = 6
_PATH_CHARS = 170
_SUBJECT_CHARS = 220
_MAX_BYTES = 128 * 1024


def requested_count(question):
    if not isinstance(question, str) or len(question) > 80:
        return None
    match = _REQUEST.fullmatch(unicodedata.normalize('NFKC', question).strip())
    if match is None:
        return None
    count = match['count']
    return int(count) if count.isascii() else _NUMBERS.index(count) + 1


def accepts(engine, question):
    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed()
            and requested_count(question) is not None)


def _not_stopped(cancel):
    if cancel is not None and cancel.is_set():
        raise EngineError('已停止本機 Git 查閱。', 'cancelled')


def git_read(git, repo, work, environment, cancel, *args, limit=_MAX_BYTES):
    _not_stopped(cancel)
    with TemporaryFile(dir=work) as output:
        command = [git, '--no-pager', '-c', f'safe.directory={repo.as_posix()}',
                   '-c', 'core.commitGraph=false', '-c', 'i18n.logOutputEncoding=UTF-8', *args]
        try:
            subprocess.run(command, cwd=repo, env=environment, stdin=subprocess.DEVNULL, stdout=output,
                           stderr=subprocess.DEVNULL, check=True, timeout=4,
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        except subprocess.TimeoutExpired:
            raise ValueError('本機 Git 查閱逾時，請稍後重試。') from None
        except (OSError, subprocess.CalledProcessError):
            raise ValueError('無法讀取指定的本機 Git 資料。') from None
        _not_stopped(cancel)
        if output.tell() > limit:
            raise ValueError('本機 Git 回報的提交資料超過可查閱範圍。')
        output.seek(0)
        return output.read(limit + 1)


def _git(git, repo, work, environment, cancel, *args):
    raw = git_read(git, repo, work, environment, cancel, *args)
    if raw and not raw.endswith(b'\0'):
        raise ValueError('本機 Git 提交資料無法核對。')
    return raw[:-1].split(b'\0') if raw else []


def _display(raw, limit):
    value = ''.join(char if char.isprintable() else ascii(char)[1:-1] for char in raw.decode('utf-8', errors='backslashreplace'))
    return value if len(value) <= limit else value[:limit - 1] + '…'


def git_project():
    repo = PROJECT_ROOT.resolve()
    git = shutil.which('git.exe' if os.name == 'nt' else 'git')
    if git is None or not (repo / '.git').exists():
        raise ValueError('找不到本機 Git 或指定的助理專案儲存庫。')
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith('GIT_')}
    environment.update(GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL=os.devnull, GIT_NO_REPLACE_OBJECTS='1',
                       GIT_NO_LAZY_FETCH='1', GIT_TERMINAL_PROMPT='0', GIT_OPTIONAL_LOCKS='0')
    return git, repo, environment


def capture(question, work, cancel=None):
    count = requested_count(question)
    if count is None:
        raise ValueError('本機 Git 查閱請求格式不符。')
    git, repo, environment = git_project()
    values = _git(git, repo, work, environment, cancel, 'log', '--first-parent', '-n', str(count),
                  '--no-notes', '--no-decorate', '--no-color', '--no-show-signature',
                  '--format=%H%x00%cI%x00%s', '-z', 'HEAD', '--')
    commits = []
    for raw_commit, raw_date, subject in zip(values[::3], values[1::3], values[2::3], strict=True):
        commit, date = raw_commit.decode('ascii', errors='replace'), raw_date.decode('ascii', errors='replace')
        if not _HASH.fullmatch(commit) or not _DATE.fullmatch(date):
            raise ValueError('本機 Git 提交資料無法核對。')
        paths = _git(git, repo, work, environment, cancel, 'diff-tree', '--no-commit-id', '--name-only',
                     '--no-ext-diff', '--no-textconv', '--no-renames', '--root', '--diff-merges=first-parent',
                     '-r', '-z', commit, '--')
        commits.append({'commit': commit, 'date': date, 'subject': _display(subject, _SUBJECT_CHARS),
                        'paths': [_display(path, _PATH_CHARS) for path in paths[:_MAX_PATHS]],
                        'additional_paths': max(0, len(paths) - _MAX_PATHS)})
    return {'request': question, 'repository': _PROJECT_LABEL, 'commits': commits}


def evaluate(plan):
    valid = isinstance(plan, dict) and set(plan) == {'request', 'repository', 'commits'}
    count = requested_count(plan['request']) if valid else None
    if (count is None or plan['repository'] != _PROJECT_LABEL or not isinstance(plan['commits'], list)
            or not 1 <= len(plan['commits']) <= count):
        raise ValueError('本機 Git 回答與保存的查閱計畫不符。')
    rows = plan['commits']
    lines = [f'{_PROJECT_LABEL} 本機 Git 主線最近 {len(rows)} 筆提交']
    seen = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) != {'commit', 'date', 'subject', 'paths', 'additional_paths'}:
            raise ValueError('本機 Git 回答的提交紀錄不符。')
        commit, date, subject = row['commit'], row['date'], row['subject']
        paths, extra = row['paths'], row['additional_paths']
        if (not isinstance(commit, str) or not _HASH.fullmatch(commit) or commit in seen
                or not isinstance(date, str) or not _DATE.fullmatch(date)
                or not isinstance(subject, str) or len(subject) > _SUBJECT_CHARS or not (subject or ' ').isprintable()
                or not isinstance(paths, list) or len(paths) > _MAX_PATHS
                or any(not isinstance(path, str) or not 1 <= len(path) <= _PATH_CHARS or not path.isprintable() for path in paths)
                or type(extra) is not int or not 0 <= extra < _MAX_BYTES or (extra and len(paths) != _MAX_PATHS)):
            raise ValueError('本機 Git 回答的提交內容無法核對。')
        seen.add(commit)
        lines.extend(('', f'{index}. {commit}', f'{date} · {subject or "（無標題）"}'))
        if paths:
            lines.append('變更路徑 · ' + '、'.join(paths) + (f'（另有 {extra} 項）' if extra else ''))
    output = '\n'.join(lines)
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('本機 Git 查閱紀錄格式不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError('回答與當時查閱的 Git 紀錄不符。')
    return receipt


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate)
