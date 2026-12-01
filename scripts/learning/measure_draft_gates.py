"""Check named prerequisites, saved replies and local draft delivery across a restore."""
import argparse
from pathlib import Path

from assistant import artifacts, autonomy, backup, goal_draft_gates, goal_replies, goal_source_draft, learned_models, local_models
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning import measure_source_draft
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_supplement_citations import guidance, mapping, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


CASES = [
    {'id': 'paired', 'title': '月台箱件接收', 'desk': '棉橋台', 'container': '琥珀櫃', 'field': '批號',
     'previous': 'ZZ-09', 'request': ('整理月台接收資料，依序逐行列集合位置、送交箱、東站批號、西站批號、交付時段。'
                                     '每行都附來源。'
                                     '「東站」的「批號」與「西站」的「批號」及「交付時段」核定後才可交件。'),
     'current': '「東站」的「批號」已核定為 ED-23。「西站」的「批號」尚未核定。交付時段尚未核定。',
     'replies': [{'target': ['批號', '西站'], 'answer': '「西站」的「批號」已核定為 WS-51。交付時段確認為午間。',
                  'preview': [['東站', '批號', 'ED-23', 'new']], 'absent': ['WS-51', '午間']}],
     'final': [['東站', '批號', 'ED-23', 'new'], ['西站', '批號', 'WS-51', 'reply0'], ['交付時段', '午間', 'reply0']],
     'obsolete': []},
    {'id': 'withdrawal', 'title': '巡修工具分配', 'desk': '松露桌', 'container': '白槿箱', 'field': '派送代碼',
     'previous': 'ZY-82', 'request': ('整理巡修工具分配，依序逐行列集合位置、送交箱、派送代碼及簽收代碼。'
                                     '每行都附來源。'
                                     '「派送代碼」核定後才可交件。「簽收代碼」核定後才可交件。'),
     'current': '本輪派送代碼尚未核定。本輪簽收代碼尚未核定。',
     'replies': [{'target': ['派送代碼'], 'answer': '派送代碼已核定為 DK-18。', 'preview': [], 'absent': ['DK-18']},
                 {'target': ['簽收代碼'], 'answer': '撤回「派送代碼」的核定。簽收代碼已核定為 SG-67。',
                  'preview': [['派送代碼', 'DK-18', 'reply0']], 'absent': ['SG-67']},
                 {'target': ['派送代碼'], 'answer': '派送代碼已核定為 DK-42。',
                  'preview': [['簽收代碼', 'SG-67', 'reply1']], 'absent': ['DK-18']}],
     'final': [['派送代碼', 'DK-42', 'reply2'], ['簽收代碼', 'SG-67', 'reply1']], 'obsolete': ['DK-18']},
]


def plan():
    sources = tuple(Path(module.__file__) for module in (autonomy, goal_source_draft, goal_draft_gates, measure_source_draft))
    sources = (Path(__file__), *sources)
    return {'cases': CASES, 'sources': {file.name: file_hash(file) for file in sources},
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def rows_match(text, rows, sources):
    return [any(all(term in line for term in (*row[:-1], sources[row[-1]])) for line in text.splitlines()) for row in rows]


def run(root, case, engine):
    label = case['id']
    origin = root / 'fixture' / label
    ids = read(origin / 'checkpoint.json')
    area = root / label
    backup.restore_backup(origin / 'before-replacement.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    sources = {'original': f'[D{ids["original"]}:L1]', 'old': f'[D{ids["old"]}:L2]', 'new': f'[D{ids["new"]}:L1]'}
    shared = [[case['desk'], 'original'], [case['container'], 'old']]
    filename = measure_source_draft.FILENAME
    guidance(store, sid, gid, mapping(ids['original'], ids['new']))
    guidance(store, sid, gid, f'定稿檔名為「{filename}」。')
    staged = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('write_artifact', filename=filename, content='等待查讀。')), max_steps=1)
    if staged['steps'][-1]['action']['args'].get('ranges') != [
            {'document_id': ids['new'], 'start_line': 1, 'end_line': 1}]:
        raise ValueError('前置步驟未補讀現行原行。')
    observed = ObservedLocal(engine)
    summary = {'case': label, 'waits': [], 'inferences': observed.turns}
    for index, turn in enumerate(case['replies']):
        goal = autonomy.get_goal(store, sid, gid, include_reply_positions=True)
        legacy = goal_source_draft.prepare(goal, legacy=True)
        result = autonomy.run_goal(store, sid, gid, observed, max_steps=1)
        ask = result['steps'][-1]
        partial = result.get('partial_result', '')
        expected = goal_draft_gates.Field(*turn['target']).question
        check = {'question': result.get('question'), 'preview': partial,
                 'legacy_question': legacy.question if legacy else None,
                 'pass': (result['status'] == 'needs_input' and not result.get('artifacts') and not observed.turns
                          and result['question'] == expected and goal_source_draft.ASK_MARK in ask['observation']
                          and all(rows_match(partial, shared + turn['preview'], sources))
                          and all(value not in partial for value in turn['absent']))}
        summary['waits'].append(check)
        save(area / 'result.json', summary)
        if not check['pass']:
            print(label, 'wait_failed', index, flush=True)
            return
        saved = backup.create_backup(store.path, area / f'wait-{index}.paibackup')
        restored = area / f'wait-{index}'
        backup.restore_backup(saved['path'], restored)
        store = Store(restored / 'assistant.sqlite3')
        view = goal_replies.snapshot(store, sid, gid)
        goal_replies.save(store, sid, gid, turn['answer'], expected_fingerprint=view['fingerprint'])
        sources[f'reply{index}'] = autonomy.get_goal(store, sid, gid)['reply_sources'][-1]['citation']
    delivered = autonomy.run_goal(store, sid, gid, observed, max_steps=3)
    summary['status'] = delivered['status']
    if delivered['status'] == 'report_ready':
        file = artifacts.directory(store, gid) / filename
        content = file.read_text(encoding='utf-8')
        checks = rows_match(content, shared + case['final'], sources)
        summary.update(content=content, rows=checks, pass_report=(all(checks) and '？' not in content and '?' not in content
                       and all(value not in content for value in [case['previous'], *case['obsolete']])))
        saved = backup.create_backup(store.path, area / 'delivered.paibackup')
        backup.restore_backup(saved['path'], area / 'delivered')
        restored = Store(area / 'delivered/assistant.sqlite3')
        artifacts.rebuild(restored, sid, gid)
        if (artifacts.directory(restored, gid) / filename).read_bytes() != file.read_bytes():
            raise ValueError('還原的檔案與交付內容不同。')
    save(area / 'result.json', summary)
    print(label, len(summary['waits']), summary['status'], len(observed.turns), summary.get('pass_report'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root = local_folder(args.name)
    fixed = plan()
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', fixed)
        for case in CASES:
            measure_source_draft.setup(root / 'fixture' / case['id'], case, request=case['request'],
                                       current_line=case['current'])
    else:
        if read(root / 'plan.json') != fixed:
            raise ValueError('固定的題目、程式或模型選擇已有變更。')
        engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True, timeout=150)
        if engine.selection != fixed['selection']:
            raise ValueError('未取得選定的本機引擎。')
        for case in CASES:
            run(root, case, engine)
        if plan() != fixed:
            raise ValueError('測試期間固定的題目、程式或模型選擇已有變更。')
