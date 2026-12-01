"""Replay bad row bindings and verify native drafts and their saved bytes."""
import argparse
from pathlib import Path

from assistant import artifacts, autonomy, backup, goal_draft_rows, goal_replies, goal_source_draft, learned_models, local_models
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning import measure_draft_gates, measure_source_draft
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_supplement_citations import guidance, mapping, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


ADVERSE = {
    'paired': ('wait-0', '「西站」的「批號」已核定為 WS-51。交付時段確認為午間。',
               '集合位置：棉橋台。 [D1:L1]\n送交箱：琥珀櫃。 [D2:L2]\n東站批號：ED-23。 [補充#8]\n'
               '西站批號：WS-51。 [D3:L1]\n交付時段：午間。 [補充#8]'),
    'withdrawal': ('wait-2', '派送代碼已核定為 DK-42。',
                   '集合位置：松露桌。 [D1:L1]\n送交箱：白槿箱。 [D2:L2]\n派送代碼：DK-18。 [補充#8]\n'
                   '簽收代碼：SG-67。 [補充#9]'),
}
HELD = [
    {'id': 'archive', 'title': '庫房入櫃', 'desk': '紫檀工位', 'container': '長枝盒',
     'field': '封條號', 'previous': 'RD-38', 'filename': '入櫃核對.txt',
     'request': ('整理庫房入櫃資料，每欄一行，依序列集合位置、送交箱、北庫封條號、南庫封條號。'
                 '每行附來源。「北庫」的「封條號」及「南庫」的「封條號」核定後才可交件。'),
     'current': '「北庫」的「封條號」已核定為 RN-70。「南庫」的「封條號」已核定為 RS-61。',
     'final': [['北庫', '封條號', 'RN-70', 'new'], ['南庫', '封條號', 'RS-61', 'new']]},
    {'id': 'lanes', 'title': '通道巡驗', 'desk': '前楓台', 'container': '青玉箱',
     'field': '巡驗碼', 'previous': 'YF-12', 'filename': '通道核對.md',
     'request': ('用 Markdown 表格交付巡驗資料。表頭依序為對象、欄位、值、來源。'
                 '列集合位置、送交箱、一號通道巡驗碼、二號通道巡驗碼。每列附來源。'
                 '「一號通道」的「巡驗碼」與「二號通道」的「巡驗碼」核定後才可交件。'),
     'current': '「一號通道」的「巡驗碼」已核定為 YY-37。「二號通道」的「巡驗碼」已核定為 YX-84。',
     'final': [['一號通道', '巡驗碼', 'YY-37', 'new'], ['二號通道', '巡驗碼', 'YX-84', 'new']]},
]


def upstream():
    return local_folder('draft-gates-release-20261125')


def plan():
    modules = (autonomy, goal_draft_rows, goal_source_draft, measure_source_draft)
    code = {file.name: file_hash(file) for file in (Path(__file__), *(Path(module.__file__) for module in modules))}
    backups = {label: file_hash(upstream() / label / f'{turn[0]}.paibackup') for label, turn in ADVERSE.items()}
    fixed = {label: list(turn) for label, turn in ADVERSE.items()}
    return {'adverse': fixed, 'held': HELD, 'code': code, 'backups': backups,
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def result(root, store, ids, case, filename, engine, sources, trial=None):
    sid, gid = ids['session'], ids['goal']
    label = case['id']
    observed = ObservedLocal(engine)
    delivered = autonomy.run_goal(store, sid, gid, observed, max_steps=4)
    report = {'case': label, 'status': delivered['status'], 'trial': trial, 'inferences': observed.turns,
              'steps': delivered['steps'][-4:]}
    if delivered['status'] == 'report_ready':
        path = artifacts.directory(store, gid) / filename
        content = path.read_text(encoding='utf-8')
        expected = [[case['desk'], 'original'], [case['container'], 'old'], *case['final']]
        report.update(content=content, rows=measure_draft_gates.rows_match(content, expected, sources))
        report['checked'] = all(goal_source_draft.ROWS_MARK in step['observation'] for step in delivered['steps'][-2:])
        report['restored'] = False
        archived = backup.create_backup(store.path, root / label / 'complete.paibackup')
        backup.restore_backup(archived['path'], root / label / 'complete')
        restored = Store(root / label / 'complete/assistant.sqlite3')
        artifacts.rebuild(restored, sid, gid)
        report['restored'] = (artifacts.directory(restored, gid) / filename).read_bytes() == path.read_bytes()
    save(root / label / 'result.json', report)
    print(label, delivered['status'], len(observed.turns), report.get('rows'), report.get('restored'), flush=True)


def run_adverse(root, case, engine):
    label = case['id']
    checkpoint, answer, wrong = ADVERSE[label]
    ids = read(upstream() / 'fixture' / label / 'checkpoint.json')
    area = root / label
    backup.restore_backup(upstream() / label / f'{checkpoint}.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    view = goal_replies.snapshot(store, sid, gid)
    goal_replies.save(store, sid, gid, answer, expected_fingerprint=view['fingerprint'])
    engine_input = '交件\n' + wrong
    rejected = autonomy.run_goal(store, sid, gid, ReplayEngine(engine_input), max_steps=1)
    trial = {'input': engine_input, 'status': rejected['status'], 'last_step': rejected['steps'][-1],
             'artifacts': rejected['artifacts']}
    save(area / 'trial.json', trial)
    if trial['last_step']['action']['tool'] != 'invalid' or trial['artifacts']:
        raise ValueError('錯列提案未如預期在寫檔前停止。')
    references = {f'reply{i}': row['citation'] for i, row in enumerate(rejected['reply_sources'])}
    references.update(original=f'[D{ids["original"]}:L1]', old=f'[D{ids["old"]}:L2]', new=f'[D{ids["new"]}:L1]')
    result(root, store, ids, case, measure_source_draft.FILENAME, engine, references, trial)


def run_held(root, case, engine):
    label = case['id']
    fixture = root / 'fixture' / label
    ids = read(fixture / 'checkpoint.json')
    area = root / label
    backup.restore_backup(fixture / 'before-replacement.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    filename = case['filename']
    guidance(store, sid, gid, mapping(ids['original'], ids['new']))
    guidance(store, sid, gid, f'定稿檔名為「{filename}」。')
    staged = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('write_artifact', filename=filename, content='等待查讀。')), max_steps=1)
    if staged['steps'][-1]['action']['args'].get('ranges') != [
            {'document_id': ids['new'], 'start_line': 1, 'end_line': 1}]:
        raise ValueError('前置步驟未補讀現行原行。')
    references = {'original': f'[D{ids["original"]}:L1]', 'old': f'[D{ids["old"]}:L2]', 'new': f'[D{ids["new"]}:L1]'}
    result(root, store, ids, case, filename, engine, references)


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
        for case in measure_draft_gates.CASES:
            run_adverse(root, case, engine)
        for case in HELD:
            run_held(root, case, engine)
        if plan() != fixed:
            raise ValueError('量測期間固定的程式或資料已變更。')
