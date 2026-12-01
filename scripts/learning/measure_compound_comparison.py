"""Compare compound corrections through native-model comparison deliveries."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, autonomy_status, backup, goal_chat_fields, goal_comparison_handoff
from assistant import goal_replies, learned_models, local_models
from assistant.acceptance import strict_json
from assistant.engine import Assistant
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_action_repair import read
from scripts.learning.measure_notice_terms import ObservedLocal, save_note
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


CASES = (
    ('handover', ('杏澗 P2 的備品交接', '杏澗 P20 的備品交接'),
     (('北側的承辦代碼', '北側', 'N-14', None), ('南側的承辦代碼', '南側', 'S-14', 'S-18'),
      ('作廢批次代碼', '', 'X-14', 'X-18'), ('北側的承辦代碼', '北側', 'R-90', None)),
     '正式更正：南側的承辦代碼改為 S-18。作廢批次代碼改為 X-18。'),
    ('registration', ('慈蒲 M7 的借證登記', '慈蒲 M70 的借證登記'),
     (('證件代碼', '', 'ID-10', None), ('作廢證件代碼', '', 'VOID-12', 'VOID-41'),
      ('核查桌', '', '花杉臺', '銀梧臺'), ('證件代碼', '', 'ID-70', None)),
     '正式更正：作廢證件代碼改為 VOID-41。核查桌改為銀梧臺。'),
    ('archive', ('宮澤 K4 的夜間閱覽', '宮澤 K40 的夜間閱覽'),
     (('早班的門鎖碼', '早班', 'LK-12', None), ('夜班的門鎖碼', '夜班', 'LK-13', 'LK-19'),
      ('抽查位', '', '二號格', '四號格'), ('早班的門鎖碼', '早班', 'LK-40', None)),
     '夜班的門鎖碼正式改為 LK-19。正式更正：抽查位改為四號格。'),
    ('inspection', ('白棋 A12 的年檢作業', '白棋 A120 的年檢作業'),
     (('第一輪的審核代碼', '第一輪', 'T1-12', None), ('第二輪的審核代碼', '第二輪', 'T2-12', 'T2-58'),
      ('留存櫃位', '', '柚杉格', '景杉格'), ('第一輪的審核代碼', '第一輪', 'T1-20', None)),
     '正式更正：第二輪的審核代碼改為 T2-58。提議：第一輪的審核代碼改為 BAD-7。留存櫃位正式改為景杉格。'),
)
KEYS = ('工作', '欄位', '範圍', '確認值', '來源種類', '來源編號')
OBJECTIVE = ('沿用剛才的比較表。交付 JSON 陣列，每列只包含' +
             '、'.join(f'「{key}」' for key in KEYS) + '。定稿檔名為「比較結果.json」。')


def plan():
    files = (Path(__file__), Path(autonomy.__file__), Path(autonomy_status.__file__), Path(goal_chat_fields.__file__),
             Path(goal_comparison_handoff.__file__))
    cases = []
    for label, works, inputs, note in CASES:
        fields = []
        for index, (name, scope, before, correction) in enumerate(inputs):
            work = works[1] if index == 3 else works[0]
            fields.append({'work': work, 'name': name, 'scope': scope, 'before': before,
                           'value': correction or before, 'citation': '更正' if correction else '補充',
                           'number': 1 if index == 3 or correction else index + 1})
        cases.append({'id': label, 'work': list(works), 'fields': fields, 'note': note})
    return {'cases': cases, 'sources': {file.name: file_hash(file) for file in files}, 'objective': OBJECTIVE,
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def setup(folder, case):
    store = Store(folder / 'fixture/assistant.sqlite3')
    sid = store.new_session()
    parents = {title: autonomy.create_goal(store, sid, title) for title in case['work']}
    for field in case['fields']:
        owner = parents[field['work']]
        ask = ReplayEngine(artifact_action('ask', question=f'請提供{field["name"]}。'))
        state = autonomy.run_goal(store, sid, owner, ask)
        if state['status'] != 'needs_input':
            raise ValueError('無法建立固定來源問題。')
        view = goal_replies.snapshot(store, sid, owner)
        goal_replies.save(store, sid, owner, field['before'], expected_fingerprint=view['fingerprint'])
    pairs = '、'.join(f'「{f["work"]}」的「{f["name"]}」' for f in case['fields'])
    trial = f'比較{pairs}最後已確認的欄值。每件一行。'
    answer = Assistant(store, ReplayEngine('\n'.join(f['before'] for f in case['fields']))).ask(sid, trial)
    goal = autonomy.create_goal(store, sid, OBJECTIVE, file_delivery=True, from_chat=True)
    if not autonomy.get_goal(store, sid, goal)['conversation_context'][goal_comparison_handoff.BASIS]:
        raise ValueError('合成比較沒有綁定到原工作的欄值。')
    save_note(store, sid, parents[case['work'][0]], case['note'])
    info = {'session': sid, 'goal': goal, 'source_answer': answer['id']}
    backup.create_backup(store.path, folder / 'fixture.paibackup')
    save(folder / 'checkpoint.json', info)


def expected(case):
    return [dict(zip(KEYS, (f['work'], f['name'], f['scope'], f['value'], f['citation'], f['number']), strict=True))
            for f in case['fields']]


def projections(folder, case):
    info = read(folder / 'checkpoint.json')
    store = Store(folder / 'fixture/assistant.sqlite3')
    sid, goal = info['session'], info['goal']
    basis = autonomy.get_goal(store, sid, goal)['conversation_context'][goal_comparison_handoff.BASIS]
    with store.connect() as db:
        db.execute('BEGIN')
        originals = goal_comparison_handoff.selected(db, sid, OBJECTIVE, basis)
        old = goal_comparison_handoff.evidence(db, sid, originals, version=1)
        new = goal_comparison_handoff.evidence(db, sid, originals)
        if not all(goal_comparison_handoff.matches_evidence(db, sid, originals, row) for row in (old, new)):
            raise ValueError('無法重現兩個版本的核對證據。')
    if goal_comparison_handoff.json_rows(new) != expected(case):
        raise ValueError('已核對欄值與固定真值不同。')
    return {'id': case['id'], 'before': old['rows'], 'after': new['rows']}


def file_case(folder, case, engine, phase):
    metadata = read(folder.parent / 'fixture' / case['id'] / 'checkpoint.json')
    sid, gid = metadata['session'], metadata['goal']
    backup.restore_backup(folder.parent / 'fixture' / case['id'] / 'fixture.paibackup', folder)
    store = Store(folder / 'assistant.sqlite3')
    observed = ObservedLocal(engine)
    original = goal_comparison_handoff.evidence
    if phase == 'before':
        guard = patch.object(goal_comparison_handoff, 'evidence',
                             side_effect=lambda *args, **kwargs: original(*args, **{**kwargs, 'version': 1}))
    else:
        guard = nullcontext()
    with guard:
        result = autonomy.run_goal(store, sid, gid, observed, max_steps=3)
    summary = {'id': case['id'], 'status': result['status'], 'steps': result['steps'], 'inferences': observed.turns}
    if result['status'] == 'report_ready':
        files = result['steps'][-1]['action']['args']['filenames']
        if files != ['比較結果.json']:
            raise ValueError('交付檔名與固定目標不同。')
        output = artifacts.directory(store, gid) / files[0]
        actual = output.read_bytes()
        if strict_json(actual.decode('utf-8')) != expected(case):
            raise ValueError('已交付 JSON 與固定真值不同。')
        archive = backup.create_backup(store.path, folder / 'delivery.paibackup')['path']
        copy = folder / 'restored'
        backup.restore_backup(archive, copy)
        restored = Store(copy / 'assistant.sqlite3')
        artifacts.rebuild(restored, sid, gid)
        if (artifacts.directory(restored, gid) / files[0]).read_bytes() != actual:
            raise ValueError('重建比較檔案與實際交付不同。')
        summary['verified_rows'] = len(expected(case))
    backup.validate_database(store.path)
    return summary


def run(folder, phase):
    fixed = read(folder / 'plan.json')
    if fixed != plan():
        raise ValueError('固定題本、程式或本機模型已變更。')
    if phase == 'compare':
        results = [projections(folder / 'fixture' / case['id'], case) for case in fixed['cases']]
        save(folder / 'compare.json', results)
        for result in results:
            print(result['id'], *(sum(row['status'] == 'confirmed' for row in result[arm])
                                  for arm in ('before', 'after')), flush=True)
        return
    engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True)
    if engine.selection != fixed['selection']:
        raise ValueError('實際引擎與固定選擇不同。')
    results = []
    for case in fixed['cases']:
        result = file_case(folder / (phase + '-' + case['id']), case, engine, phase)
        results.append(result)
        save(folder / (phase + '-partial.json'), results)
        print(phase, case['id'], result['status'], result.get('verified_rows', 0), flush=True)
    if fixed != plan():
        raise ValueError('執行期間固定題本、程式或本機模型已變更。')
    save(folder / (phase + '.json'), results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'compare', 'before', 'after'))
    parser.add_argument('name')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.phase == 'prepare':
        folder.mkdir()
        fixed = plan()
        save(folder / 'plan.json', fixed)
        for case in fixed['cases']:
            setup(folder / 'fixture' / case['id'], case)
    else:
        run(folder, args.phase)
