"""Replay reference-based withdrawals through the normal JSON delivery path."""
import argparse
from pathlib import Path
from shutil import copyfile

from assistant import (artifacts, autonomy, backup, goal_draft_cause_updates, goal_draft_gates, goal_draft_history,
                       goal_draft_reference_withdrawal, goal_replies, goal_source_draft, learned_models, local_models)
from assistant.acceptance import strict_json
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_cause_updates import LABEL, NAME
from scripts.learning.measure_cause_withdrawal import BASE, source_token, start
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_supplement_citations import guidance, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine


def freeze(base):
    modules = (autonomy, goal_draft_reference_withdrawal, goal_source_draft, goal_draft_cause_updates,
               goal_draft_gates, goal_draft_history)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {'files': {path.name: file_hash(path) for path in paths},
            'inputs': {name: file_hash(base / name) for name in ('plan.json', 'start.paibackup')},
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def note(store, ids, text):
    sid, gid = ids['session'], ids['goal']
    guidance(store, sid, gid, text)
    return autonomy.get_goal(store, sid, gid)['guidance_sources'][-1]['citation']


def restored_reply(area, store, ids, answer):
    archive = backup.create_backup(store.path, area / 'waiting.paibackup')['path']
    backup.restore_backup(archive, area / 'waiting')
    store = Store(area / 'waiting/assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    view = goal_replies.snapshot(store, sid, gid)
    goal_replies.save(store, sid, gid, answer, expected_fingerprint=view['fingerprint'])
    return store, autonomy.get_goal(store, sid, gid)['reply_sources'][-1]['citation']


def run_case(root, ids, name, *, role, wording, resume=None, local_engine=None):
    area, store = start(root, name, ids)
    sid, gid = ids['session'], ids['goal']
    original, other = (source_token(ids['reasons'][i]) for i in (0, 3))
    amendment = note(store, ids, f'正式更正{LABEL}由 HR-16 改為 HR-31 的原因 {original} 為「重新配載」。')
    request = wording.format(original=original, edit=amendment, value=source_token(ids['current']))
    citation = note(store, ids, request)
    if local_engine is not None:
        note(store, ids, '請用口語重述變更說明。')
        note(store, ids, '前後值原句照抄，不要加標題。')
    engine = ObservedLocal(local_engine) if local_engine is not None else ReplayEngine()
    result = autonomy.run_goal(store, sid, gid, engine, max_steps=4)
    initial = result['status']
    if role in ('value', 'clarify'):
        assert initial == 'needs_input' and not result['artifacts'], (name, initial, result['steps'][-1])
        assert goal_source_draft.REFERENCE_ASK_MARK in result['steps'][-1]['observation']
        assert ('的核定值' if role == 'value' else '要撤回哪筆紀錄') in result['question']
        if resume is not None:
            store, reply = restored_reply(area, store, ids, resume.format(original=original))
            if role == 'clarify':
                role, citation = 'source', reply
            result = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=4)
    if role != 'clarify':
        assert result['status'] == 'report_ready', (name, result['steps'][-1])
        file = artifacts.directory(store, gid) / NAME
        content = file.read_bytes()
        row, = strict_json(content.decode('utf-8'))
        assert (row['歷史值'], row['現行值']) == ('HR-16', 'HR-31')
        if role == 'value':
            assert row['現行來源'] == reply
        description = row['變更說明']
        assert other in description
        if role == 'source':
            assert original not in description and amendment not in description
            assert f'已撤回的原因紀錄見{citation}' in description
        if role == 'edit':
            assert original in description and amendment not in description
            assert f'取消原因更正的紀錄見{citation}' in description
        if role == 'value':
            assert f'「重新配載」{amendment}' in description
        if local_engine is not None:
            assert len(engine.turns) == 1 and engine.turns[0]['raw'].strip() in ('A', 'B')
            assert description.startswith(f'{LABEL}由 HR-16 {row["歷史來源"]} 改為 HR-31 {row["現行來源"]}。')
        assert all(goal_source_draft.REFERENCE_MARK in step['observation'] for step in result['steps'][-2:])
        archive = backup.create_backup(store.path, area / 'complete.paibackup')['path']
        backup.restore_backup(archive, area / 'complete')
        restored = Store(area / 'complete/assistant.sqlite3')
        artifacts.rebuild(restored, sid, gid)
        assert (artifacts.directory(restored, gid) / NAME).read_bytes() == content
    save(area / 'result.json', {'input': request, 'initial': initial, 'status': result['status'],
                                'question': result['question'], 'rows': [row] if role != 'clarify' else [],
                                'inferences': engine.turns if local_engine is not None else []})
    print(name, initial, result['status'], flush=True)


def run(root, ids, engine):
    shared = '先把{} 那一項擱下，其餘照原樣。'
    run_case(root, ids, 'source-matched', role='source', wording=shared.format('{original}'))
    run_case(root, ids, 'edit-matched', role='edit', wording=shared.format('{edit}'))
    run_case(root, ids, 'value-matched', role='value', wording=shared.format('{value}'),
             resume=f'{LABEL}已核定為 HR-31。')
    run_case(root, ids, 'source-colloquial', role='source',
             wording='比較表先撇開{original}那條理由，我說的是這份文件上的記載。')
    run_case(root, ids, 'edit-colloquial', role='edit',
             wording='{edit}是我後補進去的原因，當作沒修過，把原來那句接回來。')
    run_case(root, ids, 'missing-reference', role='clarify', wording='這筆先作廢，剩下的別動。',
             resume='{original}')
    run_case(root, ids, 'unknown-reference', role='clarify', wording=shared.format('[D900:L1]'))
    run_case(root, ids, 'wrong-role', role='clarify',
             wording='拿掉{value}那個解釋就好，另一個來源與核定編號繼續用。')
    run_case(root, ids, 'native-source', role='source', wording=shared.format('{original}'), local_engine=engine)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root, base = local_folder(args.name), local_folder(BASE)
    fixed = freeze(base)
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', fixed)
        copyfile(base / 'start.paibackup', root / 'start.paibackup')
    else:
        assert fixed == read(root / 'plan.json') and file_hash(root / 'start.paibackup') == fixed['inputs']['start.paibackup']
        engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True, timeout=150)
        assert engine.selection == fixed['selection']
        run(root, read(base / 'plan.json')['ids'], engine)
        assert freeze(base) == fixed
