"""Verify native JSON drafts after a format change, corrections and source checks."""
import argparse
from pathlib import Path
from unittest.mock import patch

from assistant import (artifacts, autonomy, backup, goal_draft_gates, goal_draft_json, goal_draft_rows,
                       goal_required_supplement, goal_source_draft, learned_models, local_models)
from assistant.acceptance import strict_json
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning import measure_draft_gates, measure_source_draft
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_supplement_citations import guidance, mapping, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


KEYS = ['對象', '欄位', '值', '來源']
FILENAME = '交件核對.json'
BASELINE = 'json-row-binding-baseline-20261125'
HELD = [
    {'id': 'stock', 'title': '庫格交班', 'desk': '橋西台', 'container': '赭石盒',
     'field': '封條號', 'previous': '014', 'keys': ['subject', 'field', 'value', 'source'],
     'request': ('彙整庫格交班資料，列出共用的集合位置、送交箱，以及北庫和南庫各自的封條號。'
                 '用 JSON array。每筆包含 "subject", "field", "value", "source"。'
                 '「北庫」的「封條號」及「南庫」的「封條號」核定後才可交件。'),
     'current': '「北庫」的「封條號」已核定為 007。「南庫」的「封條號」已核定為 018。',
     'final': [['北庫', '封條號', '007', 'new'], ['南庫', '封條號', '018', 'new']],
     'obsolete': ['014']},
    {'id': 'dispatch', 'title': '交付代碼更新', 'desk': '白桐台', 'container': '墨羽箱',
     'field': '交接代碼', 'previous': 'MH-10', 'keys': KEYS,
     'request': ('整理交班資料，列出共用的集合位置、送交箱、甲段交接代碼及乙段交接代碼。'
                 '請用 JSON 陣列。每筆包含對象、欄位、值、來源。'
                 '「甲段」的「交接代碼」與「乙段」的「交接代碼」核定後才可交件。'),
     'current': '「甲段」的「交接代碼」已核定為 MH-21。「乙段」的「交接代碼」已核定為 MB-34。',
     'guidance': '正式更正：「甲段」的「交接代碼」改為 MA-72。',
     'final': [['甲段', '交接代碼', 'MA-72', 'guidance'], ['乙段', '交接代碼', 'MB-34', 'new']],
     'obsolete': ['MH-10', 'MH-21']},
]


def plan():
    modules = (autonomy, goal_draft_gates, goal_draft_json, goal_draft_rows, goal_required_supplement,
               goal_source_draft, measure_source_draft, measure_draft_gates)
    code = {file.name: file_hash(file) for file in (Path(__file__), *(Path(module.__file__) for module in modules))}
    baseline = local_folder(BASELINE)
    cases = {case['id']: {name: file_hash(baseline / case['id'] / name)
                         for name in ('ready.paibackup', 'baseline.json')}
             for case in measure_draft_gates.CASES}
    return {'held': HELD, 'control': cases, 'code': code,
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def report(area, store, ids, engine, keys, expected, obsolete):
    sid, gid = ids['session'], ids['goal']
    observed = ObservedLocal(engine)
    delivered = autonomy.run_goal(store, sid, gid, observed, max_steps=4)
    result = {'status': delivered['status'], 'inferences': observed.turns, 'passed': False,
              'steps': delivered['steps'][-4:]}
    if result['status'] == 'report_ready':
        file = artifacts.directory(store, gid) / FILENAME
        content = file.read_text(encoding='utf-8')
        rows = strict_json(content)
        actual = [tuple(row[key] for key in keys) for row in rows]
        verified = all(goal_source_draft.JSON_LITERAL_MARK in step['observation'] for step in delivered['steps'][-2:])
        archived = backup.create_backup(store.path, area / 'complete.paibackup')
        backup.restore_backup(archived['path'], area / 'complete')
        restored = Store(area / 'complete/assistant.sqlite3')
        artifacts.rebuild(restored, sid, gid)
        restored_bytes = (artifacts.directory(restored, gid) / FILENAME).read_bytes() == file.read_bytes()
        passed = (actual == expected and not observed.turns and verified and restored_bytes
                  and all(value not in {row[2] for row in actual} for value in obsolete))
        result.update(passed=passed, content=content, parsed=rows, restored=restored_bytes)
    save(area / 'result.json', result)
    print(area.name, result['status'], len(observed.turns), result['passed'], flush=True)
    return result['passed']


def expected_rows(case, ids, goal):
    refs = {'original': f'[D{ids["original"]}:L1]', 'old': f'[D{ids["old"]}:L2]', 'new': f'[D{ids["new"]}:L1]'}
    refs.update({f'reply{index}': row['citation'] for index, row in enumerate(goal.get('reply_sources', ()))})
    if case.get('guidance'):
        refs['guidance'] = next(row['citation'] for row in goal['guidance_sources'] if row['content'] == case['guidance'])
    shared = [('', '集合位置', case['desk'], refs['original']), ('', '送交箱', case['container'], refs['old'])]
    fields = [(row[0], row[1], row[2], refs[row[3]]) if len(row) == 4 else ('', row[0], row[1], refs[row[2]])
              for row in case['final']]
    return shared + fields


def check_adverse(root, case, engine):
    baseline = local_folder(BASELINE) / case['id']
    record = read(baseline / 'baseline.json')
    area = root / case['id']
    backup.restore_backup(baseline / 'ready.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    ids = record['ids']
    sid, gid = ids['session'], ids['goal']
    # Inject the old draft at the write boundary while retaining every normal validation check.
    with patch.object(goal_source_draft.Draft, 'automatic_json', return_value=None):
        trial = autonomy.run_goal(store, sid, gid, ReplayEngine(record['proposal']), max_steps=1)
    save(area / 'trial.json', {'prior_status': record['status'], 'result': trial, 'proposal': record['proposal']})
    if trial['steps'][-1]['action']['tool'] != 'invalid' or trial['artifacts'] or record['status'] != 'report_ready':
        raise ValueError('未在寫檔前攔下舊版已交付的錯稿。')
    expected = expected_rows(case, ids, trial)
    return report(area, store, ids, engine, KEYS, expected, [case['previous'], *case['obsolete']])


def check_held(root, case, engine):
    fixture = root / 'fixture' / case['id']
    ids = read(fixture / 'checkpoint.json')
    area = root / case['id']
    backup.restore_backup(fixture / 'before-replacement.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    guidance(store, sid, gid, mapping(ids['original'], ids['new']))
    guidance(store, sid, gid, f'定稿檔名為「{FILENAME}」。')
    if case.get('guidance'):
        guidance(store, sid, gid, case['guidance'])
    staged = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('write_artifact', filename=FILENAME, content='{}')), max_steps=1)
    if staged['steps'][-1]['action']['args'].get('ranges') != [
            {'document_id': ids['new'], 'start_line': 1, 'end_line': 1}]:
        raise ValueError('前置步驟未補讀現行原行。')
    return report(area, store, ids, engine, case['keys'], expected_rows(case, ids, staged), case['obsolete'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root, fixed = local_folder(args.name), plan()
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', fixed)
        for case in HELD:
            measure_source_draft.setup(root / 'fixture' / case['id'], case, request=case['request'], current_line=case['current'])
    else:
        if read(root / 'plan.json') != fixed:
            raise ValueError('固定的題目、備份、程式或模型已有變更。')
        engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True, timeout=150)
        if engine.selection != fixed['selection']:
            raise ValueError('未取得選定的本機引擎。')
        results = [check_adverse(root, case, engine) for case in measure_draft_gates.CASES]
        results.extend(check_held(root, case, engine) for case in HELD)
        if plan() != fixed or not all(results):
            raise ValueError('環境變更，或有任一 JSON 交件核對未通過。')
