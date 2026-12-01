"""Inspect and repair disk files against a pending or completed delivery."""
import hashlib
import os
import uuid

from . import artifacts, goal_stages
from .answer_runs import lease
from .chat_history import assert_active


def _disk(path, expected):
    try:
        artifacts._ordinary(path, directory=False)
        with path.open('rb') as stream:
            opened = os.fstat(stream.fileno())
            artifacts._ordinary(path, directory=False)
            if not os.path.samestat(opened, path.lstat()):
                return 'unavailable', None
            data = stream.read(artifacts.MAX_BYTES + 1)
        if len(data) > artifacts.MAX_BYTES:
            return 'too_large', None
        actual = hashlib.sha256(data).hexdigest()
        return ('matches' if actual == expected else 'changed'), actual
    except FileNotFoundError:
        return 'missing', None
    except (OSError, ValueError):
        return 'unavailable', None


def _ticket(token, name, expected, actual):
    return goal_stages.digest([token, name, expected, actual])


def _review_files(store, gid, files, token, *, restore_missing=False):
    if not files:
        return []
    try:
        folder = artifacts.directory(store, gid)
    except FileNotFoundError:
        folder = None
    except (OSError, ValueError):
        return [{'name': row['name'], 'status': 'unavailable', 'ticket': None} for row in files]
    reviewed = []
    for row in files:
        name, expected = row['name'], row['sha256']
        status, actual = ('missing', None) if folder is None else _disk(folder / name, expected)
        ticket = None
        if status == 'changed' or restore_missing and status == 'missing':
            ticket = _ticket(token, name, expected, actual)
        reviewed.append({'name': name, 'status': status, 'ticket': ticket})
    return reviewed


def review(store, gid, retry, inventory):
    if not retry:
        return []
    stored = {row['name'].casefold(): row['name'] for row in inventory}
    files = [{'name': stored[name.casefold()], 'sha256': retry['digests'][name.casefold()]}
             for name in retry['action']['args']['filenames']]
    return _review_files(store, gid, files, retry['token'])


def review_completed(store, gid, files, fingerprint):
    return _review_files(store, gid, files, 'report_ready:' + fingerprint, restore_missing=True)


def _archive(folder, source):
    # Reserve a private new destination before moving the file. Both entries are
    # within the same verified goal directory, with no replacement of saved bytes.
    private = folder / ('保留磁碟版本-' + uuid.uuid4().hex)
    private.mkdir(mode=0o700)
    artifacts._ordinary(private, directory=True)
    if private.resolve(strict=True) != private:
        raise ValueError('無法確認本機保留資料夾。')
    destination = private / source.name
    if os.path.lexists(destination):
        raise ValueError('保留位置已有檔案，請重新整理後重試。')
    try:
        os.rename(source, destination)
    except OSError:
        try:
            private.rmdir()
        except OSError:
            pass
        raise
    return destination


def _recover_file(store, gid, name, token, expected, ticket, *, delivered=None):
    from . import goal_guidance

    try:
        folder = artifacts.directory(store, gid)
    except FileNotFoundError:
        if delivered is None:
            raise goal_guidance.StaleGuidance('成果資料夾已變更，請重新查看。') from None
        folder = None
    except (OSError, ValueError):
        raise ValueError('目前無法核對成果資料夾。') from None
    status, actual = ('missing', None) if folder is None else _disk(folder / name, expected)
    if ((status != 'changed' and (status != 'missing' or delivered is None))
            or ticket != _ticket(token, name, expected, actual)):
        raise goal_guidance.StaleGuidance('磁碟檔案已變更，請重新查看後再操作。')
    relative = None
    if status == 'changed':
        try:
            archived = _archive(artifacts.directory(store, gid), folder / name)
        except OSError as exc:
            raise ValueError('目前無法移動磁碟檔案。請關閉占用該檔的程式後再查看。') from exc
        relative = str(archived.relative_to(folder))
        if _disk(archived, actual)[0] != 'matches':
            raise ValueError(f'磁碟內容在保留時變動。檔案已留在「{relative}」，請重新查看交付狀態。')
    try:
        if delivered is None:
            artifacts.materialize(store, gid, name)
        else:
            artifacts._ensure_file(store, gid, name, delivered)
    except (OSError, ValueError) as exc:
        if relative is not None:
            raise ValueError(f'磁碟版本已保留在「{relative}」，重建尚未完成。請重新查看交付狀態。') from exc
        raise ValueError('重建尚未完成。請重新查看交付狀態。') from exc
    return {'name': name, 'archived': relative, 'archived_sha256': actual}


def recover(store, sid, gid, name, fingerprint, ticket):
    from . import goal_guidance

    name = artifacts.filename(name)
    with lease(store, gid):
        with store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            assert_active(db, sid)
            checked = goal_guidance._snapshot(db, sid, gid)
            if checked['fingerprint'] != fingerprint:
                raise goal_guidance.StaleGuidance('交付或原始條件已變更，請重新查看。')
            if checked['goal']['status'] == 'report_ready' and checked['sources_match'] and artifacts.enabled(db, gid):
                receipt, content = artifacts.saved_delivery(db, sid, gid, name)
                if content is None or receipt['name'] != name:
                    raise goal_guidance.StaleGuidance('找不到已核對的交付檔案，請重新查看。')
                # Keep this receipt and its source records stable through disk recovery.
                return _recover_file(store, gid, name, 'report_ready:' + fingerprint, receipt['sha256'], ticket,
                                     delivered=content.encode('utf-8'))
            retry = goal_guidance.delivery_retry(db, checked)
            record = db.execute('SELECT name FROM autonomous_artifacts WHERE goal_id=? AND file_key=?',
                                (gid, name.casefold())).fetchone()
            if not retry or name.casefold() not in retry['digests'] or record is None or record[0] != name:
                raise goal_guidance.StaleGuidance('交付或原始條件已變更，請重新查看。')
        return _recover_file(store, gid, name, retry['token'], retry['digests'][name.casefold()], ticket)
