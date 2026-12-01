"""Bounded text artifacts in a goal-owned directory; never overwrite existing bytes.

Persist the intended content before I/O. Retrying verifies matching bytes or
creates a missing file, including after backup restoration. Receipts describe
verification at a point in time, not permanent filesystem state.
"""
import hashlib
import math
import os
import re
import stat
import unicodedata
import uuid
from pathlib import Path

from . import delivery_preference
from .acceptance import strict_json
from .answer_runs import lease
from .tasks import parse_csv

MAX_FILES = 4
MAX_CHARS = 12000
MAX_BYTES = MAX_CHARS * 4


def filename(value):
    if not isinstance(value, str) or not re.fullmatch(r'\w[\w .-]{0,63}', value) or value[-1] in '. ':
        raise ValueError('檔名需為1–64字，只能含文字、數字、底線、空格、點與連字號，不可含路徑。')
    if value != unicodedata.normalize('NFC', value):
        raise ValueError('檔名的Unicode形式不一致，請使用一般文字檔名。')
    if re.fullmatch(r'(CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])', value.split('.')[0].upper()):
        raise ValueError('不能使用系統保留檔名。')
    if Path(value).suffix.lower() not in {'.md', '.txt', '.json', '.csv'}:
        raise ValueError('目前支援 Markdown、TXT、JSON 與 CSV 文件。')
    return value


def payload(name, content):
    filename(name)
    if not isinstance(content, str) or not content.strip() or len(content) > MAX_CHARS or '\x00' in content:
        raise ValueError('文件內容需為1–12000字，且不含空字元。')
    extension = Path(name).suffix.lower()
    if extension == '.json':
        strict_json(content)
    elif extension == '.csv':
        parse_csv(content.removeprefix('\ufeff'))
    try:
        return content.encode('utf-8')
    except UnicodeError:
        raise ValueError('文件含無效文字。') from None


def enabled(db, gid):
    return delivery_preference.enabled(db, gid)


def inventory(db, gid):
    return [dict(row) for row in db.execute('''SELECT name,sha256,size_bytes,status AS recorded_status,error,verified_at
        FROM autonomous_artifacts WHERE goal_id=? ORDER BY rowid''', (gid,))]


def _ordinary(path, *, directory):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0):
        raise ValueError('成果位置含連結或重新解析點，未繼續讀寫。')
    if directory and not stat.S_ISDIR(info.st_mode) or not directory and not stat.S_ISREG(info.st_mode):
        raise ValueError('成果位置的檔案類型不符。')


def directory(store, gid, *, create=False):
    if not isinstance(gid, str) or not re.fullmatch('[0-9a-f]{32}', gid):
        raise ValueError('目標編號格式不符。')
    anchor = store.path.resolve(strict=True).parent
    current = anchor
    for name in ('autonomy-artifacts', gid):
        current = current / name
        if create:
            try:
                current.mkdir()
            except FileExistsError:
                pass
        _ordinary(current, directory=True)
        if current.resolve(strict=True) != current:
            raise ValueError('成果位置超出此目標資料夾。')
    return current


def _record(store, gid, name):
    with store.connect() as db:
        if not delivery_preference.initially_enabled(db, gid):
            raise ValueError('此目標未啟用交付文件，請另建已勾選交付文件的目標。')
        row = db.execute('SELECT * FROM autonomous_artifacts WHERE goal_id=? AND file_key=?', (gid, filename(name).casefold())).fetchone()
    if row is None:
        raise ValueError('此目標沒有保存指定文件。')
    return dict(row)


class ContentMismatch(ValueError):
    pass


class ArtifactConflict(ValueError):
    def __init__(self, names):
        self.names = validate_names(list(names))
        self.digests = None
        labels = '、'.join(f'「{name}」' for name in self.names)
        super().__init__(f'{labels}已有內容不同的同名文件，未覆寫。請將既有檔案移至別處或改名，再接續交付。')


def _verify_file(path, expected):
    _ordinary(path, directory=False)
    with path.open('rb') as stream:
        actual = stream.read(MAX_BYTES + 1)
    if actual != expected:
        raise ContentMismatch()


def _publish_file(store, gid, target, expected):
    pending = target.with_name(f'.artifact-{uuid.uuid4().hex}.pending')
    created = False
    try:
        with pending.open('xb') as stream:
            created = True
            if stream.write(expected) != len(expected):
                raise OSError('Incomplete artifact write')
            stream.flush()
            os.fsync(stream.fileno())
        try:
            _verify_file(pending, expected)
        except ContentMismatch:
            raise OSError('Staged artifact read-back mismatch') from None
        directory(store, gid)
        try:
            # Windows rename fails on an existing destination, including on exFAT.
            if os.name == 'nt':
                os.rename(pending, target)
            else:
                os.link(pending, target)
        except FileExistsError:
            # The caller will verify the winning file against the saved content.
            pass
    finally:
        if created:
            try:
                pending.unlink(missing_ok=True)
            except OSError:
                pass


def delivery_record(name, content, row_label):
    """Return a single record; CSV row identity is the first column."""
    if name.lower().endswith('.csv'):
        header, rows = parse_csv(content.removeprefix('\ufeff'))
        if row_label is not None:
            rows = [row for row in rows if row[0] == row_label]
        elif len(rows) > 1:
            return {'status': 'select_row', 'row_key': header[0]}, None
        if len(rows) != 1:
            return {'status': 'row_ambiguous' if rows else 'row_missing', 'row_key': header[0]}, None
        return {'status': 'record', 'row_key': header[0]}, dict(zip(header, rows[0], strict=True))
    if name.lower().endswith('.json') and row_label is None:
        fields = strict_json(content)
        if isinstance(fields, dict):
            return {'status': 'record'}, fields
    return {'status': 'field_unverified'}, None


def bounded_scalar(value):
    return (not isinstance(value, (dict, list)) and (not isinstance(value, float) or math.isfinite(value))
            and len(str(value)) <= 240 and (not isinstance(value, str) or not value or value.isprintable()))


def _project_field(name, content, keys, row_label):
    detail, fields = delivery_record(name, content, row_label)
    unknown = {'status': 'field_unverified'}
    if fields is None:
        return detail if detail['status'] == 'select_row' else unknown
    found = [key for key in keys if key in fields]
    if len(found) != 1:
        return unknown
    key, = found
    value = fields[key]
    if not bounded_scalar(value):
        return unknown
    result = {'status': 'verified', 'field': key, 'value': value}
    if row_label is not None:
        result['row'] = row_label
    return result


def saved_delivery(db, sid, gid, requested_file, *, match_stem=False):
    """Verify the delivered database bytes against the final action and receipt."""
    step = db.execute('''SELECT g.status,g.result,s.action_json,s.observation_json FROM autonomous_goals g
        LEFT JOIN autonomous_steps s ON s.goal_id=g.id WHERE g.session_id=? AND g.id=?
        ORDER BY s.sequence DESC LIMIT 1''', (sid, gid)).fetchone()
    if step is None or step[0] != 'report_ready':
        return {'status': 'not_delivered'}, None
    _, report, raw_action, raw_observation = step
    try:
        action, obs = strict_json(raw_action), strict_json(raw_observation)
        if action['tool'] == 'finish':
            return {'status': 'not_delivered'}, None
        names = validate_names(action['args']['filenames'])
        receipts = obs['artifacts']
        if (action['tool'] != 'deliver' or obs['report'] != report
                or action['args']['report'] != report or [r['name'].casefold() for r in receipts]
                != [name.casefold() for name in names]):
            return {'status': 'unverified'}, None
        if requested_file is None and len(names) > 1:
            return {'status': 'select_file', 'names': names}, None
        if match_stem:
            matches = [n for n in names if Path(n).stem.casefold() == requested_file.casefold()]
            if not matches:
                return {'status': 'not_in_delivery'}, None
            if len(matches) > 1:
                return {'status': 'select_file', 'names': matches}, None
            requested_file = matches[0]
        name = requested_file or names[0]
        receipt = next((r for r in receipts if r['name'].casefold() == name.casefold()), None)
        if receipt is None:
            return {'status': 'not_in_delivery'}, None
        row = db.execute('SELECT name,content,size_bytes,sha256 FROM autonomous_artifacts WHERE goal_id=? AND file_key=?',
                         (gid, name.casefold())).fetchone()
        if row is None or row[0] != receipt['name']:
            return {'status': 'unverified'}, None
        saved_name, content, size, sha = row
        data = payload(saved_name, content)
        if not (len(data) == size == receipt['size_bytes']
                and hashlib.sha256(data).hexdigest() == sha == receipt['sha256']):
            return {'status': 'unverified'}, None
    except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
        return {'status': 'unverified'}, None
    return {'name': saved_name, 'sha256': sha}, content


def read_delivery(store, db, sid, gid, requested_file, *, match_stem=False):
    """Return receipt metadata and the verified historical text, without rebuilding."""
    receipt, content = saved_delivery(db, sid, gid, requested_file, match_stem=match_stem)
    if content is None:
        return receipt, None
    try:
        _verify_file(directory(store, gid) / receipt['name'], content.encode('utf-8'))
        disk = 'matches'
    except FileNotFoundError:
        disk = 'missing'
    except ContentMismatch:
        disk = 'changed'
    except (OSError, ValueError):
        disk = 'unverified'
    return {**receipt, 'disk': disk}, content


def delivered_field(store, db, sid, gid, requested_file, keys, row_label):
    receipt, content = read_delivery(store, db, sid, gid, requested_file)
    if content is None:
        return receipt
    return {**receipt, **_project_field(receipt['name'], content, keys, row_label)}


def _saved_bytes(row):
    expected = payload(row['name'], row['content'])
    if hashlib.sha256(expected).hexdigest() != row['sha256'] or len(expected) != row['size_bytes']:
        raise ValueError('已保存文件的內容與指紋不一致，未建立文件。')
    return expected


def _mark_uncertain(store, row, error):
    if isinstance(error, ContentMismatch):
        issue = ArtifactConflict([row['name']])
    elif isinstance(error, ValueError):
        issue = error
    else:
        issue = ValueError(f'「{row["name"]}」讀寫未完成。已保存內容可供核對或重建。')
    with store.connect() as db:
        db.execute("UPDATE autonomous_artifacts SET status='uncertain',error=? WHERE id=?", (str(issue), row['id']))
    return issue


def _ensure_file(store, gid, name, expected):
    target = directory(store, gid, create=True) / name
    try:
        _verify_file(target, expected)
    except FileNotFoundError:
        _publish_file(store, gid, target, expected)
        directory(store, gid)
        _verify_file(target, expected)


def materialize(store, gid, name):
    """Caller holds the goal lease. Published files are never deleted or replaced."""
    row = _record(store, gid, name)
    expected = _saved_bytes(row)
    try:
        _ensure_file(store, gid, row['name'], expected)
    except (OSError, ValueError) as exc:
        raise _mark_uncertain(store, row, exc) from None
    with store.connect() as db:
        db.execute("UPDATE autonomous_artifacts SET status='verified',error='',verified_at=CURRENT_TIMESTAMP WHERE id=?", (row['id'],))
        verified_at = db.execute('SELECT verified_at FROM autonomous_artifacts WHERE id=?', (row['id'],)).fetchone()[0]
    return {'name': row['name'], 'sha256': row['sha256'], 'size_bytes': len(expected), 'verified_at': verified_at,
            'verification': 'UTF-8 bytes read back and matched saved content'}


def write(store, gid, name, content):
    """Reserve an immutable file intent, then materialize it idempotently."""
    data = payload(name, content)
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        if not enabled(db, gid):
            raise ValueError('此目標未啟用交付文件。')
        old = db.execute('SELECT content FROM autonomous_artifacts WHERE goal_id=? AND file_key=?', (gid, name.casefold())).fetchone()
        if old:
            if old['content'] != content:
                raise ValueError('同名文件已保存不同內容，請使用新檔名。')
        else:
            if db.execute('SELECT COUNT(*) FROM autonomous_artifacts WHERE goal_id=?', (gid,)).fetchone()[0] >= MAX_FILES:
                raise ValueError('每個目標最多保存4份文件，請建立下一階段目標。')
            db.execute('''INSERT INTO autonomous_artifacts(id,goal_id,name,file_key,content,sha256,size_bytes,status)
                VALUES(?,?,?,?,?,?,?,'prepared')''',
                (uuid.uuid4().hex, gid, name, name.casefold(), content, hashlib.sha256(data).hexdigest(), len(data)))
    return materialize(store, gid, name)


def validate_names(names):
    if not isinstance(names, list) or not 1 <= len(names) <= MAX_FILES:
        raise ValueError('交付需列出1到4份已保存的文件。')
    keys = [filename(name).casefold() for name in names]
    if len(set(keys)) != len(keys):
        raise ValueError('交付檔名不可重複。')
    return names


def deliver(store, gid, names, *, expected=None, expected_digests=None, before_publish=None):
    names = validate_names(names)
    with store.connect() as db:
        if not enabled(db, gid):
            raise ValueError('此目標目前採用文字交付，請在視窗交付文字。')
    selected = []
    for name in names:
        row = _record(store, gid, name)
        if expected is not None and row['content'] != expected.get(name.casefold()):
            raise ValueError('檔案登記的內容與目前已核對的成果不一致。')
        selected.append((row, _saved_bytes(row)))
    digests = {row['file_key']: row['sha256'] for row, _ in selected}
    if expected_digests is not None and digests != expected_digests:
        raise ValueError('已保存的交付檔案已變更，請重新核對。')
    if before_publish is not None:
        before_publish(digests)
    # Find visible conflicts before reconstructing any missing files. Materialization
    # will still recheck files and handle changes by other processes after this scan.
    try:
        folder = directory(store, gid)
    except FileNotFoundError:
        folder = None
    except OSError:
        raise ValueError('無法讀取此目標的成果資料夾。已保存內容可供核對或重建。') from None
    conflicts = []
    if folder is not None:
        for row, data in selected:
            try:
                _verify_file(folder / row['name'], data)
            except FileNotFoundError:
                continue
            except ContentMismatch as exc:
                _mark_uncertain(store, row, exc)
                conflicts.append(row['name'])
            except (OSError, ValueError) as exc:
                raise _mark_uncertain(store, row, exc) from None
    try:
        if conflicts:
            raise ArtifactConflict(conflicts)
        return [materialize(store, gid, name) for name in names]
    except ArtifactConflict as exc:
        exc.digests = digests
        raise


def rebuild(store, sid, gid, cancel=None):
    with lease(store, gid):
        with store.connect() as db:
            if db.execute('SELECT 1 FROM autonomous_goals WHERE id=? AND session_id=?', (gid, sid)).fetchone() is None:
                raise ValueError('找不到此對話的目標。')
            names = [row['name'] for row in inventory(db, gid)]
        validate_names(names)
        receipts = []
        for name in names:
            if cancel is not None and cancel.is_set():
                raise ValueError('已停止核對／重建；先前已完成的文件保留。')
            receipts.append(materialize(store, gid, name))
    return {'directory': str(directory(store, gid)), 'artifacts': receipts,
            'note': '核對或重建已保存的歷史內容，未重新驗證內容是否符合目前資料。'}
