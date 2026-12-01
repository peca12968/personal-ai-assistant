"""Find the first matching file change in a bounded public GitHub history."""
import re
import time
import unicodedata

from . import github_public, github_source, local_answer_receipts


MODE = 'public_github_changed_file'
FIELD = 'github_public_changed_file'
_REQUEST = re.compile(
    r'(?:請 *)?(?:查看|查詢|檢查) *GitHub *公開庫 *(?:最近|最新) *([1-5一二兩三四五]) *(?:筆|次) *提交 *[,。] *'
    r'(?:找出|找)最近一筆(?:有)?(?:改到|修改)「([^「」\r\n]{1,200})」的提交 *[,。] *'
    r'(?:並|再)? *(?:讀取|貼出|查閱) *(第[ \t]*[1-9][0-9]{0,5}(?:[ \t]*[-到至–][ \t]*[1-9][0-9]{0,5})?[ \t]*行)[。?]?',
    re.I,
)
_SHA = re.compile(r'[0-9a-f]{40}')
_NORMAL = ('100644', '100755')
_TYPES = dict.fromkeys((*_NORMAL, '120000'), 'blob') | {'040000': 'tree', '160000': 'commit'}
_INVALID = 'GitHub 檔案變更與保存的核對紀錄不符。'


def request(question):
    if not isinstance(question, str) or len(question) > 360:
        return None
    # Keep quoted filenames literal, including Unicode compatibility characters.
    raw = re.split(r'(「[^「」\r\n]*」)', question)
    normalized = ''.join(part if index % 2 else unicodedata.normalize('NFKC', part)
                         for index, part in enumerate(raw))
    if not (match := _REQUEST.fullmatch(normalized.strip())):
        return None
    count, path, span = match.groups()
    fields = github_source.requested_source(f'查閱 GitHub 提交 {"0" * 40} 的「{path}」{span}。')
    if fields is None:
        return None
    del fields['commit']
    return f'查看 GitHub 公開庫最近{count}筆提交。', fields


def valid_sha(value):
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _identity(entry):
    if entry is None:
        return None
    mode, sha = entry.get('mode'), entry.get('sha')
    if not isinstance(mode, str) or mode not in _TYPES or _TYPES[mode] != entry.get('type') or not valid_sha(sha):
        raise ValueError('GitHub 的路徑類型或指紋無法核對。')
    return [mode, sha]


def valid_identity(value):
    return value is None or (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                             and value[0] in _TYPES and valid_sha(value[1]))


def capture(question, cancel):
    listing_request, selection = request(question)
    listing = github_public.capture(listing_request, None, cancel)
    github_public.evaluate(listing)
    deadline = time.monotonic() + 18
    commits, entries = {}, {}

    def inspect(commit):
        if commit not in commits:
            commits[commit] = github_source.read_commit(commit, cancel, deadline)
        details, tree = commits[commit]
        if tree not in entries:
            entries[tree] = github_source.find_entry(tree, selection['path'], cancel, deadline)
        return details, tree, entries[tree]

    observations, source = [], None
    for row in listing['commits']:
        commit = row['commit']
        details, tree, entry = inspect(commit)
        parents = details.get('parents')
        if not isinstance(parents, list) or (parents and (not isinstance(parents[0], dict)
                or not valid_sha(parents[0].get('sha')) or parents[0]['sha'] == commit)):
            raise ValueError('GitHub 提交的第一父版本無法核對。')
        parent = parents[0]['sha'] if parents else None
        _, parent_tree, parent_entry = inspect(parent) if parent is not None else (None, None, None)
        current, previous = _identity(entry), _identity(parent_entry)
        observations.append({'tree': tree, 'parent': parent, 'parent_tree': parent_tree,
                             'entry': current, 'parent_entry': previous})
        if current != previous:
            if current is not None and current[0] in _NORMAL:
                source = github_source.read_entry({'commit': commit, **selection}, tree, entry, cancel, deadline)
            break
    return {'request': question, 'listing': listing, 'observations': observations, 'source': source}


def evaluate(plan):
    parsed = (request(plan['request']) if isinstance(plan, dict)
              and set(plan) == {'request', 'listing', 'observations', 'source'} else None)
    if parsed is None or not isinstance(listing := plan['listing'], dict) or listing.get('request') != parsed[0]:
        raise ValueError(_INVALID)
    github_public.evaluate(listing)
    rows, observed = listing['commits'], plan['observations']
    if not isinstance(observed, list) or len(observed) > len(rows):
        raise ValueError(_INVALID)
    known_commits, known_trees = {}, {}
    change = None
    for index, (row, item) in enumerate(zip(rows, observed), 1):
        commit = row['commit']
        if (not isinstance(item, dict) or set(item) != {'tree', 'parent', 'parent_tree', 'entry', 'parent_entry'}
                or not valid_sha(tree := item['tree']) or not valid_identity(entry := item['entry'])
                or not valid_identity(previous := item['parent_entry'])):
            raise ValueError(_INVALID)
        parent, parent_tree = item['parent'], item['parent_tree']
        if (parent is None and (parent_tree is not None or previous is not None)
                or parent is not None and (not valid_sha(parent) or parent == commit or not valid_sha(parent_tree))):
            raise ValueError(_INVALID)
        if (known_commits.setdefault(commit, tree) != tree or known_trees.setdefault(tree, entry) != entry
                or (parent is not None and (known_commits.setdefault(parent, parent_tree) != parent_tree
                    or known_trees.setdefault(parent_tree, previous) != previous))):
            raise ValueError(_INVALID)
        if entry != previous:
            if index != len(observed):
                raise ValueError(_INVALID)
            change = index, commit, tree, entry
    source = plan['source']
    selection = parsed[1]
    path = selection['path']
    title = (f'GitHub 遠端公開庫 {github_public.REPOSITORY}\n'
             f'預設分支 · 查詢時間 {listing["checked_at"]}（UTC）')
    if change is None:
        if len(observed) != len(rows) or source is not None:
            raise ValueError(_INVALID)
        detail = f'已依次核對 {len(rows)} 筆提交和各自的第一父版本，未找到「{path}」的變更。'
    else:
        index, commit, tree, entry = change
        detail = f'在 {len(rows)} 筆提交中，第 {index} 筆最先查到「{path}」相對第一父版本有變更。'
        if entry is None or entry[0] not in _NORMAL:
            if source is not None:
                raise ValueError(_INVALID)
            status = '這筆提交已移除該路徑。' if entry is None else '這筆提交中的路徑屬於非一般檔案。'
            detail += f'\n{commit}\n{status}'
        else:
            binding = {'commit': commit, 'tree': tree, 'blob': entry[1], **selection}
            if (not isinstance(source, dict) or set(source) != {*binding, 'text'}
                    or any(source[key] != value for key, value in binding.items())):
                raise ValueError(_INVALID)
            canonical = f'查閱 GitHub 提交 {commit} 的「{path}」第 {selection["start"]}–{selection["end"]} 行。'
            source_answer, _ = github_source.evaluate({**source, 'request': canonical})
            detail += '\n\n' + source_answer
    output = f'{title}\n\n{detail}'
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def saved_change(db, mid, context):
    try:
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate)
    except ValueError:
        return None
    plan = receipt['plan']
    if source := plan['source']:
        return None, {key: source[key] for key in ('commit', 'path', 'start', 'end')}
    observed = plan['observations']
    if observed and observed[-1]['entry'] != observed[-1]['parent_entry']:
        return plan['listing']['commits'][len(observed) - 1]['commit'], None
    return None
