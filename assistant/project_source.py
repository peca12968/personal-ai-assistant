"""Read exact lines of a normal file in a specified local Git commit."""
import re

from . import local_answer_receipts, project_history
from .engine import IIS_CHAT_INTERFACE
from scripts.learning.runtime import web_lookup_allowed


MODE = 'local_project_source'
FIELD = 'project_source'
_ID = r'[0-9a-f]{40}(?:[0-9a-f]{24})?'
_REQUEST = re.compile(rf'(?:請)?(?:查閱|查看|讀取)(?P<target>本機專案|[ \t]*(?i:GitHub)[ \t]*)提交'
                      rf'[ \t]+(?P<commit>{_ID})[ \t]*的[ \t]*'
                      r'「(?P<path>[^「」\r\n]{1,200})」[ \t]*第[ \t]*(?P<start>[1-9][0-9]{0,5})'
                      r'(?:[ \t]*[-到至–][ \t]*(?P<end>[1-9][0-9]{0,5}))?[ \t]*行[。？?]?')
_MAX_FILE = 1024 * 1024
_MAX_LINES = 200
_MAX_EXCERPT = 12000


def requested_source(question, *, target='本機專案'):
    if not isinstance(question, str) or len(question) > 360 or not (match := _REQUEST.fullmatch(question.strip())):
        return None
    if match['target'].strip().casefold() != target.casefold():
        return None
    path = match['path']
    if (not path.isprintable() or any(char in path for char in '\\:*?"<>|')
            or any(part in ('', '.', '..', '.git') for part in path.casefold().split('/'))):
        return None
    start, end = int(match['start']), int(match['end'] or match['start'])
    if not 0 <= end - start < _MAX_LINES:
        return None
    return {'commit': match['commit'], 'path': path, 'start': start, 'end': end}


def accepts(engine, question):
    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed()
            and requested_source(question) is not None)


def capture(question, work, cancel=None):
    selected = requested_source(question)
    if selected is None:
        raise ValueError('本機 Git 原文查閱請求格式不符。')
    git, repo, environment = project_history.git_project()
    commit, path = selected['commit'], selected['path']
    if project_history.git_read(git, repo, work, environment, cancel, 'cat-file', '-t', commit, limit=64).strip() != b'commit':
        raise ValueError('指定的完整編號不是本機 Git 提交。')
    tree = project_history.git_read(git, repo, work, environment, cancel, 'ls-tree', '-z', '--full-tree',
                                    commit, '--', ':(literal)' + path)
    entry = re.fullmatch(rb'(?:100644|100755) blob ([0-9a-f]{40}(?:[0-9a-f]{24})?)\t([^\x00]+)\x00', tree)
    if entry is None or entry[2] != path.encode('utf-8'):
        raise ValueError('指定的提交沒有這份一般檔案。請核對檔名和大小寫。')
    blob = entry[1].decode('ascii')
    raw = project_history.git_read(git, repo, work, environment, cancel, 'cat-file', 'blob', blob, limit=_MAX_FILE)
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError('指定檔案無法以 UTF-8 讀取。') from None
    if '\0' in text:
        raise ValueError('指定檔案含二進位資料。')
    lines = text.splitlines(keepends=True)
    if selected['end'] > len(lines):
        raise ValueError(f'當時的檔案共 {len(lines)} 行，請縮小行號範圍。')
    excerpt = ''.join(lines[selected['start'] - 1:selected['end']])
    if len(excerpt) > _MAX_EXCERPT:
        raise ValueError('指定片段太長，請縮小行號範圍。')
    return {'request': question, **selected, 'blob': blob, 'text': excerpt}


def evaluate(plan):
    fields = {'request', 'commit', 'path', 'start', 'end', 'blob', 'text'}
    selected = requested_source(plan['request']) if isinstance(plan, dict) and set(plan) == fields else None
    if (selected is None or any(type(plan[key]) is not type(value) or plan[key] != value for key, value in selected.items())
            or not isinstance(plan['blob'], str) or not re.fullmatch(_ID, plan['blob'])
            or not isinstance(plan['text'], str) or '\0' in plan['text'] or len(plan['text']) > _MAX_EXCERPT
            or len(plan['text'].splitlines(keepends=True)) != plan['end'] - plan['start'] + 1):
        raise ValueError('本機 Git 檔案原文與查閱紀錄不符。')
    lines = str(plan['start']) if plan['end'] == plan['start'] else f'{plan["start"]}–{plan["end"]}'
    output = f'本機 Git · {plan["commit"]}\n{plan["path"]} · 第 {lines} 行\n\n{plan["text"]}'
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('本機 Git 原文紀錄格式不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError('回答與當時查閱的 Git 檔案原文不符。')
    return receipt


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate)
