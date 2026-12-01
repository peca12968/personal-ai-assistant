"""Save a checked delivery action before any file publication."""
import hashlib
import json
import re

from . import artifacts
from .acceptance import strict_json


ERROR = '保存的交付動作與原成果不符，請重新核對目標。'


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _hash(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def _valid_hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _check(db, gid, raw, digest):
    from .autonomy import MAX_STEPS, validate_action

    if not isinstance(raw, str) or len(raw) > 160_000 or not _valid_hash(digest) or _hash(raw) != digest:
        raise ValueError(ERROR)
    try:
        data = strict_json(raw)
        if (set(data) != {'goal', 'sequence', 'conditions', 'action', 'candidate', 'digests'}
                or data['goal'] != gid or not _valid_hash(data['conditions'])
                or type(data['sequence']) is not int or not 1 <= data['sequence'] <= MAX_STEPS
                or data['action']['tool'] != 'deliver' or data['candidate']['tool'] != 'deliver'):
            raise ValueError(ERROR)
        names = data['action']['args']['filenames']
        if data['candidate']['args']['filenames'] != names:
            raise ValueError(ERROR)
        validate_action(data['action'])
        if data['candidate'] != data['action']:
            args = data['candidate']['args']
            if (set(data['candidate']) != {'tool', 'args', 'note'}
                    or data['candidate']['note'] != data['action']['note']
                    or set(args) != {'filenames', 'calculation_report'}
                    or not isinstance(args['calculation_report'], list) or not args['calculation_report']):
                raise ValueError(ERROR)
        files = {}
        for name in names:
            columns = ('name', 'content', 'sha256', 'size_bytes')
            row = db.execute('''SELECT name,content,sha256,size_bytes FROM autonomous_artifacts
                WHERE goal_id=? AND file_key=?''', (gid, name.casefold())).fetchone()
            record = dict(zip(columns, row, strict=True))
            artifacts._saved_bytes(record)
            files[name.casefold()] = record['sha256']
        if files != data['digests'] or _encoded(data) != raw:
            raise ValueError(ERROR)
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise ValueError(ERROR) from exc
    return data


def save(store, sid, gid, sequence, conditions, action, candidate, digests):
    from . import goal_artifact_manifest, goal_guidance, work_plan

    data = {'goal': gid, 'sequence': sequence, 'conditions': conditions,
            'action': action, 'candidate': candidate, 'digests': digests}
    raw = _encoded(data)
    digest = _hash(raw)
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        current = goal_guidance._snapshot(db, sid, gid)
        goal = current['goal']
        if (goal['status'] != 'running' or not current['sources_match'] or sequence != current['step_count'] + 1
                or not artifacts.enabled(db, gid)
                or work_plan.conditions(goal_guidance._condition_goal(db, goal, goal['notes'])) != conditions):
            raise ValueError('交付來源剛變更，未發布成果。')
        _check(db, gid, raw, digest)
        goal_artifact_manifest.check(goal_artifact_manifest.saved_plan(db, goal, current['step_count']),
                                     action['args']['filenames'])
        db.execute('''INSERT INTO autonomous_delivery_attempts(goal_id,payload,sha256) VALUES(?,?,?)
            ON CONFLICT(goal_id) DO UPDATE SET payload=excluded.payload,sha256=excluded.sha256''', (gid, raw, digest))


def prepared(db, checked):
    goal = checked['goal']
    row = db.execute('SELECT payload,sha256 FROM autonomous_delivery_attempts WHERE goal_id=?', (goal['id'],)).fetchone()
    if row is None:
        return None
    saved = _check(db, goal['id'], *row)
    return (saved, row[1]) if saved['sequence'] == checked['step_count'] + 1 else None


def retry(db, checked, conditions):
    attempt = prepared(db, checked)
    if attempt is None:
        return None
    saved, digest = attempt
    if saved['conditions'] != conditions:
        return None
    return {**saved, 'interrupted': True, 'token': _hash(_encoded([checked['fingerprint'], digest]))}


def validate_saved(db):
    for gid, raw, digest in db.execute('SELECT goal_id,payload,sha256 FROM autonomous_delivery_attempts'):
        _check(db, gid, raw, digest)
