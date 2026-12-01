"""Replay scoped cause corrections and compare results across different read orders."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from assistant import (artifacts, autonomy, backup, goal_draft_cause_updates, goal_draft_explanation, goal_draft_history,
                       goal_replies, goal_source_draft)
from assistant.acceptance import strict_json
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_draft_explanation import FORMAT, REQUEST
from scripts.learning.measure_supplement_citations import attach, guidance, mapping, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


BASE = 'json-history-cause-correction-base-20261125'
NAME = '交件核對.json'
GROUP_REQUEST = '請逐項並列原因說法及來源。'
LABEL = '「竹盒」的「識別碼」'
REASONS = ['工區重排', '盒標破損', '批次拆分', '工區重排']


def plan():
    base = local_folder(BASE)
    modules = (autonomy, goal_draft_cause_updates, goal_draft_explanation, goal_draft_history, goal_source_draft)
    files = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {'code': {part.name: file_hash(part) for part in files}, 'reasons': REASONS,
            'base': {name: file_hash(base / name) for name in ('baseline.json', 'before-correction-comparison.paibackup')}}


def finish(area, store, ids, *, count=2):
    sid, gid = ids['session'], ids['goal']
    result = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=count)
    assert result['status'] == 'report_ready' and not result['question']
    assert all(goal_source_draft.CAUSE_MARK in step['observation'] for step in result['steps'][-2:])
    file = artifacts.directory(store, gid) / NAME
    body = file.read_bytes()
    archived = backup.create_backup(store.path, area / 'complete.paibackup')
    backup.restore_backup(archived['path'], area / 'complete')
    restored = Store(area / 'complete/assistant.sqlite3')
    artifacts.rebuild(restored, sid, gid)
    assert (artifacts.directory(restored, gid) / NAME).read_bytes() == body
    rows = strict_json(body.decode('utf-8'))
    save(area / 'result.json', {'status': result['status'], 'rows': rows, 'restored': True})
    print(area.name, result['status'], len(rows), flush=True)
    return rows


def compare_correction(root):
    base = local_folder(BASE)
    seed = read(base / 'baseline.json')
    ids = seed['ids']
    sid, gid, doc = ids['session'], ids['goal'], ids['new']
    area = root / 'corrected'
    backup.restore_backup(base / 'before-correction-comparison.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    with patch.object(goal_source_draft.Draft, 'automatic_json', return_value=None):
        invalid = autonomy.run_goal(store, sid, gid, ReplayEngine('交件\n' + json.dumps(seed['rows'], ensure_ascii=False)), max_steps=1)
    assert seed['status'] == 'needs_input' and invalid['steps'][-1]['action']['tool'] == 'invalid' and not invalid['artifacts']
    note = next(row['citation'] for row in invalid['guidance_sources'] if row['content'] == seed['correction'])
    rows = finish(area, store, ids)
    west = next(row['變更說明'] for row in rows if row['對象'] == '西架')
    assert f'「追加檢驗」{note}' in west and f'「批次重編」[D{doc}:L6]' in west and '更換封條' not in west
    assert all({key: val for key, val in row.items() if key != '變更說明'} ==
               {key: val for key, val in orig.items() if key != '變更說明'} for row, orig in zip(rows, seed['rows'], strict=True))
    save(area / 'trial.json', {'baseline_question': seed['question'], 'blocked': invalid['steps'][-1]})

    area = root / 'recover-correction'
    backup.restore_backup(base / 'before-correction-comparison.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    command = '正式更正「西架」的「封條號」由 067 改為 071 的原因 '
    guidance(store, sid, gid, command + f'[D{doc}:L3] 為「停機檢修」。')
    waiting = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=1)
    assert waiting['status'] == 'needs_input' and '原因更正' in waiting['question'] and '西架' in waiting['question']
    assert '071' in waiting['partial_result'] and not waiting['artifacts']
    assert goal_source_draft.CAUSE_ASK_MARK in waiting['steps'][-1]['observation']
    archived = backup.create_backup(store.path, area / 'waiting.paibackup')
    backup.restore_backup(archived['path'], area / 'waiting')
    store = Store(area / 'waiting/assistant.sqlite3')
    view = goal_replies.snapshot(store, sid, gid)
    goal_replies.save(store, sid, gid, command + f'[D{doc}:L6] 為「停機檢修」。', expected_fingerprint=view['fingerprint'])
    reply = autonomy.get_goal(store, sid, gid)['reply_sources'][-1]['citation']
    rows = finish(area, store, ids)
    west = next(row['變更說明'] for row in rows if row['對象'] == '西架')
    assert f'「停機檢修」{reply}' in west and f'「追加檢驗」{note}' in west and '批次重編' not in west


def fixture(area):
    store = Store(area / 'assistant.sqlite3')
    sid = store.new_session()
    orig = attach(store, sid, area / '交班.txt', '核對位置：棗木台。')
    historic = attach(store, sid, area / '前期.txt', f'{LABEL}已核定為 HR-16。')
    docs = [attach(store, sid, area / f'原因-{i}.txt', f'{LABEL}由 HR-16 改為 HR-31，原因是{reason}。')
            for i, reason in enumerate(REASONS)]
    objective = (f'完整查讀 [D{orig}:L1-L2]。比較{LABEL}的歷史值與現行值。{LABEL}核定後才可交件。'
                 + FORMAT + REQUEST + GROUP_REQUEST)
    gid = autonomy.create_goal(store, sid, objective, file_delivery=True)
    first = autonomy.run_goal(store, sid, gid, ReplayEngine(artifact_action('read', document_id=orig, start_line=1, end_line=1),
        artifact_action('ask', question=f'請補上 D{orig} 第2行的原文。')), max_steps=2)
    assert first['status'] == 'needs_input'
    old = attach(store, sid, area / '舊補件/交班.txt', '上班識別碼：HR-10。')
    guidance(store, sid, gid, mapping(orig, old))
    waiting = autonomy.run_goal(store, sid, gid, ReplayEngine(artifact_action('read', document_id=old, start_line=1, end_line=1),
        artifact_action('ask', question='請提供本輪正式識別碼原文。', partial_result=f'這是較早的識別碼，待補本輪。[D{old}:L1]')), max_steps=2)
    assert waiting['status'] == 'needs_input'
    current = attach(store, sid, area / '本期.txt', f'{LABEL}已核定為 HR-31。')
    guidance(store, sid, gid, mapping(orig, current))
    guidance(store, sid, gid, f'定稿檔名為「{NAME}」。')
    guidance(store, sid, gid, f'{LABEL}的歷史來源為 [D{historic}:L1]。')
    staged = autonomy.run_goal(store, sid, gid, ReplayEngine(artifact_action('write_artifact', filename=NAME, content='{}')), max_steps=1)
    assert staged['steps'][-1]['action']['tool'] == 'read_ranges'
    save(area / 'fixture.json', {'session': sid, 'goal': gid, 'historic': historic, 'current': current, 'reasons': docs})
    backup.create_backup(store.path, area / 'before-causes.paibackup')


def order_variant(root, ids, label, *, backwards=False, edit=False):
    area = root / label
    backup.restore_backup(root / 'fixture/before-causes.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    forward = ids['reasons']
    doc_order = list(reversed(forward)) if backwards else forward
    for doc in doc_order:
        guidance(store, sid, gid, f'完整查讀 [D{doc}:L1]。')
    if edit:
        command = f'正式更正{LABEL}由 HR-16 改為 HR-31 的原因 [D{forward[0]}:L1] 為「重新配載」。'
        guidance(store, sid, gid, command)
    read_result = autonomy.run_goal(store, sid, gid, ReplayEngine(artifact_action('write_artifact', filename=NAME, content='{}')), max_steps=1)
    assert [item['document_id'] for item in read_result['steps'][-1]['action']['args']['ranges']] == doc_order
    rows = finish(area, store, ids, count=3)
    explanation = rows[0]['變更說明']
    assert '現有資料無法判定' in explanation
    supporters = f'[D{forward[3]}:L1]' if edit else f'[D{forward[0]}:L1] [D{forward[3]}:L1]'
    assert f'「工區重排」{supporters}' in explanation
    for index in (1, 2):
        assert f'「{REASONS[index]}」[D{forward[index]}:L1]' in explanation
    if edit:
        token = next(row['citation'] for row in read_result['guidance_sources'] if row['content'] == command)
        assert f'「重新配載」{token}' in explanation and f'[D{forward[0]}:L1]' not in explanation
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root, frozen = local_folder(args.name), plan()
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', frozen)
        fixture(root / 'fixture')
    else:
        assert read(root / 'plan.json') == frozen
        compare_correction(root)
        ids = read(root / 'fixture/fixture.json')
        assert order_variant(root, ids, 'forward') == order_variant(root, ids, 'reversed', backwards=True)
        order_variant(root, ids, 'independent-duplicate', edit=True)
        assert plan() == frozen
