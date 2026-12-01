"""Exercise reference-free withdrawals with saved user focus and restored replies."""
import argparse
from pathlib import Path
from shutil import copyfile

from assistant import artifacts, autonomy, backup, goal_draft_reference_withdrawal, goal_source_draft, learned_models, local_models
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_cause_updates import LABEL, NAME
from scripts.learning.measure_cause_withdrawal import BASE, source_token, start
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_reference_withdrawal import note, restored_reply
from scripts.learning.measure_supplement_citations import read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine


def freeze(base):
    modules = (autonomy, goal_draft_reference_withdrawal, goal_source_draft)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {'files': {path.name: file_hash(path) for path in paths},
            'inputs': {name: file_hash(base / name) for name in ('plan.json', 'start.paibackup')},
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def run_case(root, ids, name, choices, outcome, *, request='那筆先擱下，別的都照舊。', resume=None, model=None):
    area, store = start(root, name, ids)
    sid, gid = ids['session'], ids['goal']
    original, independent, duplicate = (source_token(ids['reasons'][i]) for i in (0, 1, 3))
    current = source_token(ids['current'])
    correction = note(store, ids, f'正式更正{LABEL}由 HR-16 改為 HR-31 的原因 {original} 為「重新配載」。')
    context = dict(original=original, independent=independent, current=current, correction=correction)
    if model:
        note(store, ids, '請用口語重述變更說明。')
        note(store, ids, '前後值原句照抄，不要加標題。')
    for choice in choices:
        note(store, ids, choice.format(**context))
    request_citation = note(store, ids, request) if request else None
    engine = ObservedLocal(model) if model else ReplayEngine()
    result = autonomy.run_goal(store, sid, gid, engine, max_steps=4)
    initial = result['status']
    comparison = None
    if outcome in ('value', 'ambiguous'):
        assert initial == 'needs_input' and goal_source_draft.FOCUS_ASK_MARK in result['steps'][-1]['observation']
        assert not result['artifacts']
        assert ('的核定值' if outcome == 'value' else '要撤回哪筆紀錄') in result['question']
        if outcome == 'ambiguous':
            assert 'HR-31' in result['partial_result']
        if resume is not None:
            store, reply_citation = restored_reply(area, store, ids, resume.format(**context))
            result = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=4)
    if outcome != 'ambiguous' or resume is not None:
        assert result['status'] == 'report_ready', (name, result['steps'][-1])
        assert all(goal_source_draft.FOCUS_MARK in step['observation'] for step in result['steps'][-2:])
        file = artifacts.directory(store, gid) / NAME
        comparison, = read(file)
        text = comparison['變更說明']
        assert (comparison['歷史值'], comparison['現行值']) == ('HR-16', 'HR-31')
        assert duplicate in text
        if outcome == 'original':
            assert original not in text and correction not in text and independent in text
            assert f'已撤回的原因紀錄見{request_citation}' in text
        if outcome == 'edit':
            assert original in text and correction not in text and independent in text
            assert f'取消原因更正的紀錄見{request_citation}' in text
        if outcome in ('unchanged', 'value'):
            assert f'「重新配載」{correction}' in text and independent in text
        if outcome == 'value':
            assert comparison['現行來源'] == reply_citation
        if outcome == 'ambiguous':
            assert correction in text and independent not in text
            assert f'已撤回的原因紀錄見{reply_citation}' in text
        if model:
            assert len(engine.turns) == 1 and engine.turns[0]['raw'].strip() in ('A', 'B')
            assert text.startswith(f'{LABEL}由 HR-16 {comparison["歷史來源"]} 改為 HR-31 {current}。')
        archive = backup.create_backup(store.path, area / 'complete.paibackup')['path']
        backup.restore_backup(archive, area / 'complete')
        restored = Store(area / 'complete/assistant.sqlite3')
        artifacts.rebuild(restored, sid, gid)
        assert (artifacts.directory(restored, gid) / NAME).read_bytes() == file.read_bytes()
    backup.validate_database(store.path)
    save(area / 'result.json', {'initial': initial, 'status': result['status'], 'request': request,
                                'comparison': comparison, 'inferences': engine.turns if model else []})
    print(name, initial, result['status'], flush=True)


def run(root, ids, model):
    original = '先談 {original} 那條理由。'
    changed = '現在只談 {correction} 那筆更正。'
    approve = '接著請看 {current} 的核定紀錄。'
    run_case(root, ids, 'same-focus', [original], 'original')
    run_case(root, ids, 'edit-after-source', [original, changed], 'edit')
    run_case(root, ids, 'value-after-source', [original, approve], 'value', resume=f'{LABEL}已核定為 HR-31。')
    run_case(root, ids, 'two-candidates', [original, '接著一起看 {original} 和 {independent} 兩筆原文。'],
             'ambiguous', resume='{independent}')
    run_case(root, ids, 'cleared', [original, '先放下剛才的焦點。'], 'ambiguous')
    revised = '正式更正' + LABEL + '由 HR-16 改為 HR-31 的原因 {original} 為「另行盤點」。'
    run_case(root, ids, 'later-instruction', [original, revised], 'ambiguous')
    run_case(root, ids, 'focus-only', [original], 'unchanged', request=None)
    run_case(root, ids, 'native', [original], 'original', model=model,
             request='剛剛講的那筆先別算了，其他照原樣。')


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
