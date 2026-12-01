"""Verify an explicitly selected historical document and an isolated current citation."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, backup, goal_draft_history, goal_replies, goal_required_supplement, goal_source_draft
from assistant.acceptance import strict_json
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_supplement_citations import attach, guidance, mapping, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


BASELINE = 'json-history-document-base-20261125'
NAME = '交件核對.json'
ROWS = '用 JSON 陣列。每筆包含對象、欄位、歷史值、歷史來源、現行值、現行來源。'


def plan():
    upstream = local_folder(BASELINE)
    modules = (autonomy, goal_draft_history, goal_source_draft, goal_required_supplement)
    return {'files': {path.name: file_hash(path) for path in (Path(__file__), *(Path(m.__file__) for m in modules))},
            'baseline': {name: file_hash(upstream / name) for name in ('before-comparison.paibackup', 'baseline.json')}}


def delivered(area, store, ids, expected, *, steps=2):
    sid, gid = ids['session'], ids['goal']
    result = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=steps)
    assert result['status'] == 'report_ready' and not result['question']
    assert all(goal_source_draft.HISTORY_DOCUMENT_MARK in step['observation'] for step in result['steps'][-2:])
    path = artifacts.directory(store, gid) / NAME
    body = path.read_bytes()
    assert strict_json(body.decode('utf-8')) == expected
    archive = backup.create_backup(store.path, area / 'completed.paibackup')
    backup.restore_backup(archive['path'], area / 'completed')
    restored = Store(area / 'completed/assistant.sqlite3')
    artifacts.rebuild(restored, sid, gid)
    assert (artifacts.directory(restored, gid) / NAME).read_bytes() == body
    save(area / 'result.json', {'rows': expected, 'verified': True, 'final_steps': result['steps'][-steps:]})
    print(area.name, 'report_ready', len(expected), flush=True)


def controls(root):
    base = local_folder(BASELINE)
    ids = read(base / 'baseline.json')
    sid, gid = ids['session'], ids['goal']
    falsified = root / 'blocked-old-current'
    backup.restore_backup(base / 'before-comparison.paibackup', falsified)
    store = Store(falsified / 'assistant.sqlite3')
    old = ids['expected'][0]
    wrong = [{**old, '現行值': old['歷史值'], '現行來源': old['歷史來源']}]
    with patch.object(goal_source_draft.Draft, 'automatic_json', return_value=None):
        blocked = autonomy.run_goal(store, sid, gid, ReplayEngine('交件\n' + json.dumps(wrong, ensure_ascii=False)), max_steps=1)
    step = blocked['steps'][-1]
    assert not blocked['artifacts'] and step['action']['tool'] == 'invalid'
    assert 'JSON 比較' in step['observation']['error']
    save(falsified / 'trial.json', {'proposal': wrong, 'last_step': step, 'prior_error': ids['baseline_error']})
    delivered(falsified, store, ids, ids['expected'])

    corrected = root / 'corrected-selection'
    backup.restore_backup(base / 'before-comparison.paibackup', corrected)
    store = Store(corrected / 'assistant.sqlite3')
    other = ids['related']
    guidance(store, sid, gid, f'「北架」的「封條號」的歷史來源改為 [D{other}:L1]。')
    waiting = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=2)
    assert waiting['status'] == 'needs_input' and not waiting['artifacts']
    assert waiting['steps'][-2]['action']['args']['ranges'] == [{'document_id': other, 'start_line': 1, 'end_line': 1}]
    assert goal_source_draft.HISTORY_DOCUMENT_ASK_MARK in waiting['steps'][-1]['observation']
    assert '北架' in waiting['question'] and '歷史原文' in waiting['question']
    assert old['現行值'] in waiting['partial_result'] and old['現行來源'] in waiting['partial_result']
    saved = backup.create_backup(store.path, corrected / 'waiting.paibackup')
    backup.restore_backup(saved['path'], corrected / 'waiting')
    store = Store(corrected / 'waiting/assistant.sqlite3')
    view = goal_replies.snapshot(store, sid, gid)
    goal_replies.save(store, sid, gid, f'「北架」的「封條號」的歷史來源改為 [D{ids["old"]}:L1]。',
                      expected_fingerprint=view['fingerprint'])
    save(corrected / 'trial.json', {'question': waiting['question'], 'partial': waiting['partial_result']})
    delivered(corrected, store, ids, ids['expected'])


def fixture(area):
    store = Store(area / 'assistant.sqlite3')
    sid = store.new_session()
    original = attach(store, sid, area / '原件/交接.txt', '集合位置：朝菊台。')
    historical = attach(store, sid, area / '上期/核定.txt',
                        '「西段」的「分派碼」已核定為 W-58。\n「東段」的「分派碼」已核定為 E-12。')
    request = (f'完整查讀 [D{original}:L1-L2]。比較「東段」的「分派碼」的歷史值與現行值。'
               '「東段」的「分派碼」核定後才可交件。' + ROWS)
    gid = autonomy.create_goal(store, sid, request, file_delivery=True)
    first = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('read', document_id=original, start_line=1, end_line=1),
        artifact_action('ask', question=f'請補上 D{original} 第2行的原文。')), max_steps=2)
    assert first['status'] == 'needs_input'
    wrong = attach(store, sid, area / '舊補件/交接.txt', '上班分派碼：E-09。')
    guidance(store, sid, gid, mapping(original, wrong))
    waiting = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('read', document_id=wrong, start_line=1, end_line=1),
        artifact_action('ask', question='請提供本輪正式分派碼原文。',
                        partial_result=f'這是較早的分派碼，待補本輪。[D{wrong}:L1]')), max_steps=2)
    assert waiting['status'] == 'needs_input'
    new = attach(store, sid, area / '本期/核定.txt', '「東段」的「分派碼」已核定為 E-35。')
    guidance(store, sid, gid, mapping(original, new))
    guidance(store, sid, gid, f'定稿檔名為「{NAME}」。')
    guidance(store, sid, gid, f'「東段」的「分派碼」的歷史來源為 [D{historical}:L1-L2]。')
    read_current = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('write_artifact', filename=NAME, content='{}')), max_steps=1)
    assert read_current['steps'][-1]['action']['args']['ranges'] == [{'document_id': new, 'start_line': 1, 'end_line': 1}]
    save(area / 'case.json', {'session': sid, 'goal': gid, 'old': historical, 'new': new})
    backup.create_backup(store.path, area / 'pending.paibackup')


def held(root):
    area = root / 'unread-history'
    origin = root / 'fixture'
    ids = read(origin / 'case.json')
    backup.restore_backup(origin / 'pending.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    old, new = ids['old'], ids['new']
    expected = [{'對象': '東段', '欄位': '分派碼', '歷史值': 'E-12', '歷史來源': f'[D{old}:L2]',
                 '現行值': 'E-35', '現行來源': f'[D{new}:L1]'}]
    delivered(area, store, ids, expected, steps=3)
    final = read(area / 'result.json')
    assert final['final_steps'][0]['action']['args']['ranges'] == [{'document_id': old, 'start_line': 1, 'end_line': 2}]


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
        if read(root / 'plan.json') != frozen:
            raise ValueError('固定的程式或起始紀錄已有變更。')
        controls(root)
        held(root)
        if plan() != frozen:
            raise ValueError('量測期間固定內容已變更。')
