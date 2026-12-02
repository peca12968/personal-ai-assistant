"""Package a frozen native spoken-handoff study for offline web review."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess

from .evaluation_reports import canonical_digest, load_json, strict_json
from .native_web_reports import FILES, HELDOUT_MODE, MODE, ROLES, revision, summarize


_LIMIT = 2 * 1024 * 1024


def _read(path):
    with path.open('rb') as stream:
        raw = stream.read(_LIMIT + 1)
    if len(raw) > _LIMIT:
        raise ValueError('網頁評測單檔上限為 2 MiB。')
    return raw


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _indexed(raw, key):
    result = {}
    for line in raw.splitlines():
        if not line:
            continue
        row = strict_json(line)
        if (identifier := key(row)) is not None:
            if identifier in result:
                raise ValueError('原生紀錄包含重複案例。')
            result[identifier] = row
    return result


def _engine_source(root, folder, frozen, provenance, kind, project, *, heldout):
    if heldout:
        if kind == 'baseline':
            source = _read(root / 'staged-v3.py')
        else:
            ref = frozen['engine_commit']
            if not revision(ref):
                raise ValueError('未見題的引擎 Git 版本無效。')
            source = subprocess.check_output(['git', 'show', f'{ref}:assistant/qwen27_engine.py'], cwd=project)
        if _sha(source) != frozen['engine_sha256']:
            raise ValueError('未見題的引擎來源與重建請求時的版本不符。')
        return source
    if kind == 'baseline':
        return subprocess.check_output(['git', 'show', f'{provenance["head"]}:assistant/qwen27_engine.py'], cwd=project)
    source = _read(folder / 'qwen27_engine.py')
    if source != _read(root / 'staged-v3.py'):
        raise ValueError('候選引擎與歷史測試版本不符。')
    return source


def _cohort(root, frozen, kind, cases, project, *, heldout):
    name = frozen['folder']
    if not isinstance(name, str) or Path(name).name != name or name in ('', '.', '..'):
        raise ValueError('評測批次資料夾名稱無效。')
    folder = root / name
    raw = {file: _read(folder / file) for file in sorted(FILES)}
    hashes = {file: _sha(data) for file, data in raw.items()}
    if hashes != frozen['files']:
        raise ValueError('原始評測檔案與凍結指紋不符。')
    provenance = strict_json(raw['provenance.json'])
    if not revision(provenance['head']):
        raise ValueError('評測程式或模型版次與凍結紀錄不符。')
    if heldout:
        if frozen['role'] != 'full' or provenance != frozen['provenance']:
            raise ValueError('未見題須使用凍結的完整助理紀錄與原執行設定。')
        script = 'unseen.py'
    else:
        if any(provenance[key] != frozen[key] for key in ('model', 'revision', 'head', 'settings')):
            raise ValueError('評測程式或模型版次與凍結紀錄不符。')
        script = 'study.py' if kind == 'baseline' else 'native.py'
    if _sha(_read(root / script)) != provenance['script_sha256']:
        raise ValueError('原始測試器與已記錄指紋不符。')
    engine = _engine_source(root, folder, frozen, provenance, kind, project, heldout=heldout)

    requests = _indexed(raw['requests.jsonl'], _full_wire_key)
    responses = _indexed(raw['responses.jsonl'], _full_wire_key)
    results = _indexed(raw['results.jsonl'], lambda row: row['key'] if row['arm'] == 'full' else None)
    grading = strict_json(raw['grading.json'])['full']
    grades = {key: passed for key, passed, _note in grading['cases']}
    if (not set(requests) == set(responses) == set(results) == set(grades) == set(cases)
            or len(grades) != len(grading['cases'])):
        raise ValueError('原生請求、回覆、交付或評讀未完整對應案例。')

    attempts = []
    database = folder / 'restored' / 'assistant.sqlite3'
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as db:
        for key in cases:
            row = results[key]
            answer = db.execute('''SELECT m.content,c.payload,r.status,r.session_id,u.content
                FROM messages m JOIN answer_contexts c ON c.message_id=m.id
                JOIN answer_runs r ON r.answer_message_id=m.id
                JOIN messages u ON u.id=r.user_message_id AND u.session_id=m.session_id AND u.role='user'
                WHERE m.id=? AND m.session_id=? AND m.role='assistant' ''', (row['answer_id'], row['sid'])).fetchall()
            response = responses[key]['response']
            context = row['context']
            selection = context['engine_selection']
            if (len(answer) != 1 or answer[0][0] != row['visible'] or strict_json(answer[0][1]) != context
                    or answer[0][2:] != ('succeeded', row['sid'], cases[key]['question'])
                    or row['stage'] != 'done' or row['origin'] != 'model'
                    or type(row['calls']) is not int or row['calls'] != 1 or row['raw'] != row['visible']
                    or context['current_request'] != cases[key]['question'] or context['answer_origin'] != 'model'
                    or selection['precision'] != 'Q8_0' or selection['revision'] != provenance['revision']
                    or selection['runs_on_this_computer'] is not True or selection['interface'] != 'local_iis_chat'
                    or selection['confirmed_batch'] is not False
                    or context['answer_token_usage']['input_tokens'] != response['usage']['prompt_tokens']
                    or context['answer_token_usage']['output_tokens'] != response['usage']['completion_tokens']
                    or row['usage'] != response['usage'] or row['settings'] != provenance['settings']):
                raise ValueError('原始請求或交付與已還原的網頁紀錄不符。')
            attempt = {'id': key, 'request': requests[key]['request'], 'response': response,
                       'delivery': answer[0][0], 'passed': grades[key]}
            if heldout:
                attempt['arm'] = row['arm']
            attempts.append({**attempt, 'evidence_sha256': canonical_digest(attempt)})
    cohort = {'kind': kind, 'provenance': provenance, 'engine_sha256': _sha(engine), 'files': hashes, 'attempts': attempts}
    totals = {'pass': grading['passes'], 'total': grading['n'], 'input': grading['input'], 'output': grading['output']}
    if (totals['pass'], totals['total']) != (frozen['passed'], frozen['total']):
        raise ValueError('原始評讀與凍結紀錄不符。')
    return {**cohort, 'cohort_sha256': canonical_digest(cohort)}, totals


def _full_wire_key(row):
    identifier, role = row['key']
    return identifier if role == 'full' else None


def package(archive, frozen, project):
    heldout = frozen.get('study') == 'heldout'
    suite = _read(archive / ('unseen.json' if heldout else 'cases.json'))
    suite_hash = _sha(suite)
    if frozen['suite_sha256' if heldout else 'cases_sha256'] != suite_hash:
        raise ValueError('原案例集與凍結指紋不符。')
    if heldout and len({row['folder'] for row in frozen['cohorts']}) != len(ROLES):
        raise ValueError('未見題比較須使用兩次不同的執行紀錄。')
    cases = {case['key']: case for case in strict_json(suite)}
    reports, recorded = [], []
    for kind, original in zip(ROLES, frozen['cohorts'], strict=True):
        cohort, totals = _cohort(archive, original, kind, cases, project, heldout=heldout)
        reports.append(cohort)
        recorded.append(totals)
    result = {'mode': HELDOUT_MODE if heldout else MODE, 'case_sha256': suite_hash, 'cohorts': reports}
    summary = summarize(result, suite)
    for cohort, totals in zip(summary['cohorts'], recorded, strict=True):
        if totals != {'total': summary['total'], **{k: cohort[k] for k in ('pass', 'input', 'output')}}:
            raise ValueError('逐題評讀與原始計數不符。')
    return result, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    try:
        report, summary = package(args.archive.resolve(), load_json(args.frozen), Path(__file__).resolve().parents[1])
        content = json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
        if len(content) > _LIMIT:
            raise ValueError('可匯入網頁的報告上限為 2 MiB。')
        with args.output.open('xb') as stream:
            stream.write(content)
        print(json.dumps(summary, ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
