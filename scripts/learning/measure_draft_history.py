"""Verify current and historical entries in saved JSON comparisons."""
import argparse
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, backup, goal_draft_gates, goal_draft_history, goal_replies, goal_source_draft
from assistant.acceptance import strict_json
from assistant.store import Store
from scripts.learning import measure_source_draft
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_supplement_citations import guidance, mapping, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


BASELINE = 'json-history-replay-base-20261125'
CONTROLS = ('withdrawal', 'dispatch')
NAME = '交件核對.json'
KEYS = ['對象', '欄位', '歷史值', '歷史來源', '現行值', '現行來源']
FORMAT = '用 JSON 陣列。每筆包含' + '、'.join(KEYS)
CASES = [
    {'id': 'two-racks', 'desk': '梨花台', 'container': '新禾箱', 'field': '封條號', 'previous': '003',
     'request': ('比較「北架」的「封條號」與「南架」的「封條號」的歷史值與現行值。'
                 '「北架」的「封條號」與「南架」的「封條號」核定後才可交件。' + FORMAT + '、變更說明。'),
     'line': '「北架」的「封條號」已核定為 030。「南架」的「封條號」已核定為 048。',
     'notes': ['正式更正：「北架」的「封條號」改為 037。', '正式更正：「南架」的「封條號」改為 048。'],
     'history': [], 'old': ['030', '048'], 'new': ['037', '048']},
    {'id': 'missing-old', 'desk': '榆木台', 'container': '青藤箱', 'field': '批號', 'previous': 'BP-10',
     'request': ('比較「東段」的「批號」的上一個不同的核定值與現行值。'
                 '「東段」的「批號」核定後才可交件。' + FORMAT + '。'),
     'line': '「東段」的「批號」已核定為 BX-91。「西段」的「批號」已核定為 QX-20。',
     'notes': [], 'history': ['還沒找到。', '「東段」的「批號」的歷史核定值為 BX-14。'],
     'old': ['BX-14'], 'new': ['BX-91']},
]


def plan():
    modules = (autonomy, goal_draft_gates, goal_draft_history, goal_source_draft, measure_source_draft)
    code = {file.name: file_hash(file) for file in (Path(__file__), *(Path(module.__file__) for module in modules))}
    base = local_folder(BASELINE)
    trials = {label: {name: file_hash(base / label / name) for name in ('ready.paibackup', 'baseline.json')}
              for label in CONTROLS}
    return {'held': CASES, 'controls': trials, 'code': code}


def deliver(area, store, ids, expected, waits=()):
    sid, gid = ids['session'], ids['goal']
    result = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=2)
    assert result['status'] == 'report_ready' and not result['question']
    assert all(goal_source_draft.HISTORY_MARK in row['observation'] for row in result['steps'][-2:])
    path = artifacts.directory(store, gid) / NAME
    content = path.read_bytes()
    parsed = strict_json(content.decode('utf-8'))
    assert parsed == expected
    archived = backup.create_backup(store.path, area / 'complete.paibackup')
    backup.restore_backup(archived['path'], area / 'complete')
    restored = Store(area / 'complete/assistant.sqlite3')
    artifacts.rebuild(restored, sid, gid)
    assert (artifacts.directory(restored, gid) / NAME).read_bytes() == content
    save(area / 'result.json', {'status': result['status'], 'rows': parsed, 'waits': list(waits), 'verified': True})
    print(area.name, result['status'], len(parsed), len(waits), flush=True)


def check_adverse(root, label):
    baseline = local_folder(BASELINE) / label
    record = read(baseline / 'baseline.json')
    ids = record['ids']
    sid, gid = ids['session'], ids['goal']
    area = root / label
    backup.restore_backup(baseline / 'ready.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    with patch.object(goal_source_draft.Draft, 'automatic_json', return_value=None):
        invalid = autonomy.run_goal(store, sid, gid, ReplayEngine(record['proposal']), max_steps=1)
    taken = invalid['steps'][-1]
    save(area / 'trial.json', {'prior_status': record['status'], 'last_step': taken, 'artifacts': invalid['artifacts']})
    assert record['status'] == 'report_ready' and not invalid['artifacts']
    assert taken['action']['tool'] == 'invalid' and 'JSON 比較' in taken['observation']['error']
    deliver(area, store, ids, record['expected'])


def check_held(root, case):
    fixture = root / 'fixture' / case['id']
    ids = read(fixture / 'checkpoint.json')
    area = root / case['id']
    backup.restore_backup(fixture / 'before-replacement.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    guidance(store, sid, gid, mapping(ids['original'], ids['new']))
    guidance(store, sid, gid, f'定稿檔名為「{NAME}」。')
    for note in case['notes']:
        guidance(store, sid, gid, note)
    staged = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('write_artifact', filename=NAME, content='{}')), max_steps=1)
    assert staged['steps'][-1]['action']['args']['ranges'] == [{'document_id': ids['new'], 'start_line': 1, 'end_line': 1}]
    cited = f'[D{ids["new"]}:L1]'
    waits = []
    for index, answer in enumerate(case['history']):
        result = autonomy.run_goal(store, sid, gid, ReplayEngine())
        assert result['status'] == 'needs_input' and not result['artifacts']
        assert goal_source_draft.HISTORY_ASK_MARK in result['steps'][-1]['observation']
        assert '「東段」的「批號」先前已核定的值' in result['question'] and '西段' not in result['question']
        assert case['new'][0] in result['partial_result'] and cited in result['partial_result']
        waits.append({'question': result['question'], 'partial': result['partial_result']})
        archive = backup.create_backup(store.path, area / f'wait-{index}.paibackup')
        restored = area / f'wait-{index}'
        backup.restore_backup(archive['path'], restored)
        store = Store(restored / 'assistant.sqlite3')
        view = goal_replies.snapshot(store, sid, gid)
        goal_replies.save(store, sid, gid, answer, expected_fingerprint=view['fingerprint'])
    goal = autonomy.get_goal(store, sid, gid)
    if waits:
        old_source = goal['reply_sources'][-1]['citation']
        expected = [dict(zip(KEYS, ('東段', '批號', case['old'][0], old_source, case['new'][0], cited), strict=True))]
    else:
        expected = []
        for index, owner in enumerate(('北架', '南架')):
            token = next(row['citation'] for row in goal['guidance_sources'] if row['content'] == case['notes'][index])
            old, new = case['old'][index], case['new'][index]
            row = dict(zip(KEYS, (owner, '封條號', old, cited, new, token), strict=True))
            row['變更說明'] = f'「{owner}」的「封條號」' + (f'維持 {new}。' if old == new else f'由 {old} 改為 {new}。')
            expected.append(row)
    deliver(area, store, ids, expected, waits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root, frozen = local_folder(args.name), plan()
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', frozen)
        for case in CASES:
            measure_source_draft.setup(root / 'fixture' / case['id'], case, request=case['request'], current_line=case['line'])
    else:
        if read(root / 'plan.json') != frozen:
            raise ValueError('固定的程式、題目或起始紀錄已有變更。')
        for label in CONTROLS:
            check_adverse(root, label)
        for case in CASES:
            check_held(root, case)
        if plan() != frozen:
            raise ValueError('量測期間固定內容已變更。')
