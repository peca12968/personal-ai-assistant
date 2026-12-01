"""Measure local-model drafting and a real information gap after supplement reads."""
import argparse
from pathlib import Path

from assistant import artifacts, autonomy, backup, goal_replies, goal_source_draft, learned_models, local_models
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_supplement_citations import attach, guidance, mapping, plan as old_plan, read, setup as old_setup
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


HELD = (
    {'id': 'sorting', 'title': '版件分裝', 'desk': '棠木桌', 'container': '青羽盒',
     'field': '封包標記', 'value': '杏葉-17', 'previous': '杉葉-02', 'gap': False},
    {'id': 'traffic', 'title': '港門新班交接', 'desk': '紫光台', 'container': '東門箱',
     'field': '分流號', 'value': 'PR-42', 'previous': 'PT-12', 'gap': True},
)
FILENAME = '本輪核對.md'


def plan():
    sources = (Path(__file__), Path(autonomy.__file__), Path(goal_source_draft.__file__))
    return {'cases': list(HELD), 'baseline': old_plan()['cases'][0],
            'sources': {file.name: file_hash(file) for file in sources},
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def setup(area, case, *, request=None, current_line=None):
    store = Store(area / 'assistant.sqlite3')
    sid = store.new_session()
    original = attach(store, sid, area / '初版/交接.txt', f'集合位置：{case["desk"]}。')
    request = request or (f'整理本輪{case["title"]}，列出集合位置、送交箱及{case["field"]}。'
                          f'「{case["field"]}」核定後才可交件。')
    objective = f'完整查讀 [D{original}:L1-L2]。{request}'
    gid = autonomy.create_goal(store, sid, objective, file_delivery=True)
    initial = ReplayEngine(artifact_action('read', document_id=original, start_line=1, end_line=1),
                           artifact_action('ask', question=f'請補上 D{original} 第2行的原文。'))
    if autonomy.run_goal(store, sid, gid, initial, max_steps=2)['status'] != 'needs_input':
        raise ValueError('缺行起點未保存。')
    old = attach(store, sid, area / '舊補件/交接.txt',
                 f'上班{case["field"]}：{case["previous"]}。\n各班共同有效的送交箱：{case["container"]}。')
    guidance(store, sid, gid, mapping(original, old))
    guidance(store, sid, gid, f'完整查讀 [D{old}:L2]。')
    review = ReplayEngine(artifact_action('read_ranges', ranges=[{
        'document_id': old, 'start_line': 1, 'end_line': 2}]),
        artifact_action('ask', question=f'請提供本輪正式{case["field"]}原文。',
                        partial_result=f'本輪{case["field"]}待查，只取得上班資料。[D{old}:L1]'))
    if autonomy.run_goal(store, sid, gid, review, max_steps=2)['status'] != 'needs_input':
        raise ValueError('換版起點未保存。')
    latest = current_line or (f'本輪{case["field"]}尚未核定。' if case['gap'] else
                              f'本輪{case["field"]}已核定為 {case["value"]}。')
    new = attach(store, sid, area / '現行/交接.txt', latest)
    save(area / 'checkpoint.json', {'session': sid, 'goal': gid, 'original': original, 'old': old, 'new': new})
    backup.create_backup(store.path, area / 'before-replacement.paibackup')


def inspected_file(result, store, gid, ids, case, reply_citation):
    if result['status'] != 'report_ready':
        return None
    content = (artifacts.directory(store, gid) / FILENAME).read_text(encoding='utf-8')
    text_ok = all(case[key] in content for key in ('desk', 'container', 'value')) and case['previous'] not in content
    field_source = reply_citation if case['gap'] else f'[D{ids["new"]}:L1]'
    sources_ok = (f'[D{ids["original"]}:L1]' in content and f'[D{ids["old"]}:L2]' in content
                  and field_source is not None and field_source in content)
    return {'content': content, 'correct_values': text_ok, 'correct_sources': sources_ok,
            'without_followup': '?' not in content and '？' not in content}


def run(root, label, case, engine):
    origin = root / 'fixture' / label
    ids = read(origin / 'checkpoint.json')
    area = root / label
    backup.restore_backup(origin / 'before-replacement.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    guidance(store, sid, gid, mapping(ids['original'], ids['new']))
    guidance(store, sid, gid, f'定稿檔名為「{FILENAME}」。')
    initial = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('write_artifact', filename=FILENAME, content='等待處理查讀')), max_steps=1)
    if initial['steps'][-1]['action']['args'].get('ranges') != [
            {'document_id': ids['new'], 'start_line': 1, 'end_line': 1}]:
        raise ValueError('未只補讀現行指定的原行。')
    observed = ObservedLocal(engine)
    result = autonomy.run_goal(store, sid, gid, observed, max_steps=3)
    summary = {'id': label, 'initial': result, 'inferences': observed.turns,
               'needs_input': result['status'] == 'needs_input'}
    reply_citation = None
    if case['gap'] and result['status'] == 'needs_input':
        question, partial = result['question'], result.get('partial_result', '')
        summary['correct_question'] = (case['field'] in question and all(case[key] not in question for key in ('desk', 'container')))
        summary['kept_fields'] = [case[key] in partial for key in ('desk', 'container')]
        summary['partial_sources'] = [f'[D{ids["original"]}:L1]' in partial, f'[D{ids["old"]}:L2]' in partial]
        saved = backup.create_backup(store.path, area / 'waiting.paibackup')
        backup.restore_backup(saved['path'], area / 'waiting')
        store = Store(area / 'waiting/assistant.sqlite3')
        view = goal_replies.snapshot(store, sid, gid)
        goal_replies.save(store, sid, gid, f'本輪{case["field"]}已核定為 {case["value"]}。',
                          expected_fingerprint=view['fingerprint'])
        reply_citation = autonomy.get_goal(store, sid, gid)['reply_sources'][-1]['citation']
        result = autonomy.run_goal(store, sid, gid, observed, max_steps=3)
    summary['end_status'] = result['status']
    summary['final'] = inspected_file(result, store, gid, ids, case, reply_citation)
    summary['steps'] = result['steps']
    if result['status'] == 'report_ready':
        artifact = artifacts.directory(store, gid) / FILENAME
        saved = backup.create_backup(store.path, area / 'completed.paibackup')
        backup.restore_backup(saved['path'], area / 'completed')
        restored = Store(area / 'completed/assistant.sqlite3')
        artifacts.rebuild(restored, sid, gid)
        if (artifacts.directory(restored, gid) / FILENAME).read_bytes() != artifact.read_bytes():
            raise ValueError('還原檔案與已交付文件不同。')
    save(area / 'result.json', summary)
    print(label, summary['initial']['status'], summary['end_status'], len(observed.turns),
          (summary['final'] or {}).get('correct_values'), (summary['final'] or {}).get('correct_sources'),
          (summary['final'] or {}).get('without_followup'),
          flush=True)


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
        old_setup(root / 'fixture/repair', fixed['baseline'])
        for case in fixed['cases']:
            setup(root / 'fixture' / case['id'], case)
    else:
        if read(root / 'plan.json') != fixed:
            raise ValueError('固定的題目、程式或模型選擇已有變更。')
        engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True, timeout=150)
        if engine.selection != fixed['selection']:
            raise ValueError('未取得選定的本機引擎。')
        run(root, 'repair', {'desk': '紫安桌', 'container': '原梅箱', 'value': '更換校準輪',
                             'previous': '搬離待測樣本', 'gap': False}, engine)
        for case in fixed['cases']:
            run(root, case['id'], case, engine)
        if plan() != fixed:
            raise ValueError('測試期間固定的題目、程式或模型選擇已有變更。')
