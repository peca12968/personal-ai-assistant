"""Inspect and adopt an exact, previously verified local style proposal."""
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

from . import evolution, style_proposals
from .acceptance import compare, strict_json, validate_suite


_ID = re.compile(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}')
_SHA = re.compile(r'[a-f0-9]{64}')
_INVALID = '試跑紀錄、候選檔案或驗收內容無法核對。'


def web_examples(body):
    from .learning_queue import text

    required = {'example', 'style', 'expected_model'}
    if not required <= set(body) <= required | {'holdout', 'holdout_style'}:
        raise ValueError('請提供原問與預期的回答長度。')
    style = body['style']
    if style not in ('concise', 'detailed'):
        raise ValueError('請選擇簡短或詳細。')
    example = text(body['example'], 4000, '原問').strip()
    holdout = body.get('holdout', '')
    holdout_style = body.get('holdout_style', style)
    if (holdout_style not in ('concise', 'detailed', 'unspecified', 'mixed')
            or not isinstance(holdout, str) or len(holdout) > 4000):
        raise ValueError('保留驗收例子或預期的回答長度無效。')

    def suite(case_id, question, expected):
        return {'version': 1, 'cases': [{'id': case_id, 'kind': 'communication', 'question': question,
                                        'history': [], 'expect': {'length_hint': expected}}]}

    withheld = None
    if holdout.strip():
        holdout = text(holdout, 4000, '保留例句').strip()
        if holdout == example:
            raise ValueError('保留例句請使用不同的原問。')
        withheld = suite('web_holdout', holdout, holdout_style)
    return suite('web_example', example, style), withheld


def _read(folder, name, limit):
    path = folder / name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(folder):
        raise ValueError(_INVALID)
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(_INVALID)
    return data


def list_previews(*, root=evolution.ROOT):
    folder = Path(root).resolve() / 'data' / 'evolution'
    if not folder.is_dir() or folder.resolve() != folder:
        return []
    runs = sorted((path for path in folder.iterdir() if _ID.fullmatch(path.name)), reverse=True)
    available = []
    for path in runs[:50]:
        try:
            if path.resolve() != path:
                continue
            report = strict_json(_read(path, 'report.json', 2_000_000).decode('utf-8'))
            if (isinstance(report, dict) and report.get('id') == path.name
                    and report.get('status') == 'preview_verified'
                    and report.get('proposal_mode') == 'local_style' and report.get('preview') is True):
                available.append(path.name)
        except (OSError, ValueError, RecursionError):
            continue
        if len(available) == 12:
            break
    return available


def _suite(folder, name, expected, *, selected=None):
    raw = _read(folder, name, 2_000_000)
    if evolution.digest(raw) != expected:
        raise ValueError(_INVALID)
    return validate_suite(strict_json(raw.decode('utf-8')), selected)


def _check_observed(folder, suite, result, *, holdout=False):
    suffix = '-holdout' if holdout else ''
    baseline = strict_json(_read(folder, f'baseline{suffix}-observations.json', 2_000_000).decode('utf-8'))
    candidate = strict_json(_read(folder, f'candidate{suffix}-observations.json', 2_000_000).decode('utf-8'))
    checked = compare(suite, baseline, candidate)
    if holdout:
        if checked['candidate_passed'] != checked['total']:
            raise ValueError(_INVALID)
        checked['status'] = 'passed'
    elif checked['status'] != 'verified_improvement':
        raise ValueError(_INVALID)
    if checked != result:
        raise ValueError(_INVALID)


def _snapshot(root, run_id):
    if not isinstance(run_id, str) or not _ID.fullmatch(run_id):
        raise ValueError('無效的自我改進試跑 ID。')
    folder = root / 'data' / 'evolution' / run_id
    if folder.resolve() != folder:
        raise ValueError(_INVALID)
    report = strict_json(_read(folder, 'report.json', 2_000_000).decode('utf-8'))
    module = style_proposals.MODULE
    if (not isinstance(report, dict) or report.get('id') != run_id or report.get('status') != 'preview_verified'
            or report.get('proposal_mode') != 'local_style' or report.get('preview') is not True
            or report.get('selected') != [module] or not isinstance(files := report.get('files'), dict)
            or set(files) != {module} or not isinstance(base := report.get('base_commit'), str)
            or not re.fullmatch('[a-f0-9]{40}', base)
            or not isinstance(engine := report.get('proposal_engine'), dict) or engine.get('runs_on_this_computer') is not True
            or not isinstance(goal := report.get('goal'), str) or not 1 <= len(goal.strip()) <= 4000):
        raise ValueError(_INVALID)
    if evolution.git(root, 'rev-parse', '--verify', base + '^{commit}') != base:
        raise ValueError(_INVALID)
    suite = _suite(folder, 'acceptance.json', report.get('acceptance_sha256'), selected=[module])
    _check_observed(folder, suite, report.get('acceptance'))
    holdout_sha = report.get('holdout_sha256')
    holdout = _suite(folder, 'holdout.json', holdout_sha) if holdout_sha is not None else None
    if holdout is None and (report.get('holdout') != {'status': 'not_provided'} or (folder / 'holdout.json').exists()):
        raise ValueError(_INVALID)
    if holdout is not None:
        _check_observed(folder, holdout, report.get('holdout'), holdout=True)
    raw = _read(folder, 'proposal.json', 400_000).decode('utf-8')
    if strict_json(raw) != report.get('style_change'):
        raise ValueError(_INVALID)
    revised = _read(folder, 'candidate/' + module, 100_000)
    if evolution.digest(revised) != files[module]:
        raise ValueError(_INVALID)
    object_name = f'{base}:{module}'
    if int(evolution.git(root, 'cat-file', '-s', object_name)) > 100_000:
        raise ValueError(_INVALID)
    original = subprocess.check_output(['git', 'cat-file', 'blob', object_name], cwd=root,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    if len(original) > 100_000:
        raise ValueError(_INVALID)
    # Legacy previews store checkout bytes. Try both Git's bytes and the
    # Windows line-ending representation without invoking checkout filters.
    sources = [original]
    if b'\r' not in original:
        sources.append(original.replace(b'\n', b'\r\n'))
    for source in sources:
        expected = style_proposals.apply_proposal(source.decode('utf-8'), raw, suite).encode('utf-8')
        if expected == revised:
            break
    else:
        raise ValueError(_INVALID)
    binding = {'id': run_id, 'base_commit': base, 'module': module, 'goal_sha256': evolution.digest(goal.encode('utf-8')),
               'original_sha256': evolution.digest(source), 'candidate_sha256': files[module],
               'proposal_sha256': evolution.digest(raw.encode('utf-8')), 'proposal_engine': engine,
               'acceptance_sha256': report['acceptance_sha256'], 'holdout_sha256': holdout_sha}
    binding['fingerprint'] = evolution.digest(json.dumps(binding, ensure_ascii=False, sort_keys=True,
                                                          separators=(',', ':')).encode('utf-8'))
    return binding, source, revised, goal, raw, suite, holdout


def review_preview(run_id, *, root=evolution.ROOT):
    root = Path(root).resolve()
    binding, original, revised, _, _, suite, holdout = _snapshot(root, run_id)
    module = binding['module']
    diff = '\n'.join(difflib.unified_diff(original.decode('utf-8').splitlines(), revised.decode('utf-8').splitlines(),
                                         fromfile='a/' + module, tofile='b/' + module, lineterm=''))
    current = evolution.git(root, 'rev-parse', 'HEAD') == binding['base_commit']
    reason = '目前基底已改變，請依新版本重新試跑。' if not current else None
    if current:
        try:
            if evolution.clean_head(root) != binding['base_commit']:
                current = False
                reason = '目前基底已改變，請依新版本重新試跑。'
        except ValueError as exc:
            reason = str(exc)
    return {key: binding[key] for key in ('id', 'base_commit', 'module', 'candidate_sha256', 'fingerprint')} | {
        'diff': diff, 'examples': len(suite['cases']), 'holdout_examples': len(holdout['cases']) if holdout else 0,
        'base_is_head': current, 'ready': reason is None, 'blocked_reason': reason,
    }


def apply_preview(run_id, expected_fingerprint, *, root=evolution.ROOT, cancel=None, progress=None):
    if not isinstance(expected_fingerprint, str) or not _SHA.fullmatch(expected_fingerprint):
        raise ValueError('請提供查看差異時取得的完整試跑指紋。')
    root = Path(root).resolve()
    binding, _, _, goal, raw, suite, holdout = _snapshot(root, run_id)
    if binding['fingerprint'] != expected_fingerprint:
        raise ValueError('試跑內容已變更，請重新查看差異。')
    replay = SimpleNamespace(describe=lambda: binding['proposal_engine'], answer=lambda prompt, cancel: raw)
    return evolution.improve(goal, [binding['module']], root=root, engine=replay, local_style=True,
                             cancel=cancel, progress=progress, acceptance=suite, holdout=holdout,
                             _reviewed_preview=binding)
