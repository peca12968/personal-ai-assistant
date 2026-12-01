"""Verify that JSON comparison explanations remain tied to their original evidence."""
import argparse
from pathlib import Path
from unittest.mock import patch

from assistant import (artifacts, autonomy, backup, goal_draft_explanation, goal_draft_history, goal_required_supplement,
                       goal_source_draft)
from assistant.acceptance import strict_json
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_draft_history_document import NAME, ROWS
from scripts.learning.measure_supplement_citations import attach, guidance, mapping, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


BASE = 'json-history-reason-base-20261125'
DOCUMENT_BASE = 'json-history-document-base-20261125'
FORMAT = ROWS.removesuffix('。') + '、變更說明。'
REQUEST = '請說明變更原因並附來源。'
SCOPES = [['北架', '030', '037'], ['南架', '041', '053'], ['西架', '067', '071'], ['東架', '085', '085']]
REASONS = [
    '「北架」的「封條號」由 030 改為 037，原因是封條破損。',
    '「南架」的「封條號」先完成盤點，之後由 041 改為 053。',
    '「南架」的「封條號」由 032 改為 041，原因是更換貨架。',
    '「西架」的「封條號」由 067 改為 071，原因是更換封條。',
    '「西架」的「封條號」因批次重編，由 067 改為 071。',
]


def plan():
    modules = (autonomy, goal_draft_explanation, goal_draft_history, goal_source_draft, goal_required_supplement)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {'files': {path.name: file_hash(path) for path in paths}, 'scopes': SCOPES, 'reasons': REASONS,
            'backups': {name: file_hash(local_folder(name) / filename) for name, filename in
                        ((BASE, 'before-explanation.paibackup'), (DOCUMENT_BASE, 'before-comparison.paibackup'))}}


def deliver(area, store, ids, expected, *, steps=2):
    sid, gid = ids['session'], ids['goal']
    goal = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=steps)
    assert goal['status'] == 'report_ready'
    assert all(goal_source_draft.EXPLANATION_MARK in step['observation'] for step in goal['steps'][-2:])
    file = artifacts.directory(store, gid) / NAME
    body = file.read_bytes()
    assert strict_json(body.decode('utf-8')) == expected
    archive = backup.create_backup(store.path, area / 'completed.paibackup')
    backup.restore_backup(archive['path'], area / 'completed')
    restored = Store(area / 'completed/assistant.sqlite3')
    artifacts.rebuild(restored, sid, gid)
    assert (artifacts.directory(restored, gid) / NAME).read_bytes() == body
    save(area / 'result.json', {'rows': expected, 'verified': True, 'final_steps': goal['steps'][-steps:]})
    print(area.name, 'report_ready', len(expected), flush=True)


def controls(root):
    origin = local_folder(BASE)
    seed = read(origin / 'baseline.json')
    area = root / 'invented-cause'
    backup.restore_backup(origin / 'before-explanation.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    ids = seed['ids']
    with patch.object(goal_source_draft.Draft, 'automatic_json', return_value=None):
        result = autonomy.run_goal(store, ids['session'], ids['goal'], ReplayEngine(seed['proposal']), max_steps=1)
    step = result['steps'][-1]
    assert seed['status'] == 'report_ready' and step['action']['tool'] == 'invalid' and not result['artifacts']
    save(area / 'trial.json', {'prior_status': seed['status'], 'failed': step})
    row, = seed['expected']
    deliver(area, store, ids, [{**row, '變更說明': ('「甲段」的「交接代碼」由 MH-21 [D3:L1] 改為 MA-72 [更正#5]。'
                                                  '已查讀的資料未交代變更原因。')}])

    origin = local_folder(DOCUMENT_BASE)
    ids = read(origin / 'baseline.json')
    area = root / 'superseded-explanation'
    backup.restore_backup(origin / 'before-comparison.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    guidance(store, ids['session'], ids['goal'], FORMAT)
    guidance(store, ids['session'], ids['goal'], REQUEST)
    row, = ids['expected']
    explanation = (f'「北架」的「封條號」由 HX-04 [D{ids["old"]}:L1] 改為 HX-27 [D{ids["new"]}:L1]。'
                   '已查讀的資料未交代變更原因。')
    deliver(area, store, ids, [{**row, '變更說明': explanation}])


def facts(area):
    store = Store(area / 'assistant.sqlite3')
    sid = store.new_session()
    original = attach(store, sid, area / '交班.txt', '核對位置：柳影台。')
    labels = [f'「{owner}」的「封條號」' for owner, _, _ in SCOPES]
    old = attach(store, sid, area / '上期/核定.txt', '\n'.join(f'{label}已核定為 {row[1]}。' for label, row in zip(labels, SCOPES)))
    fields = '、'.join(labels)
    objective = (f'完整查讀 [D{original}:L1-L2]。比較{fields}的歷史值與現行值。'
                 f'{fields}核定後才可交件。{FORMAT}{REQUEST}')
    gid = autonomy.create_goal(store, sid, objective, file_delivery=True)
    first = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('read', document_id=original, start_line=1, end_line=1),
        artifact_action('ask', question=f'請補上 D{original} 第2行的原文。')), max_steps=2)
    assert first['status'] == 'needs_input'
    wrong = attach(store, sid, area / '舊補件/交班.txt', '上班封條號：017。')
    guidance(store, sid, gid, mapping(original, wrong))
    waiting = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('read', document_id=wrong, start_line=1, end_line=1),
        artifact_action('ask', question='請提供本輪正式封條號原文。',
                        partial_result=f'這是較早的封條號，待補本輪。[D{wrong}:L1]')), max_steps=2)
    assert waiting['status'] == 'needs_input'
    live = ''.join(f'{label}已核定為 {row[2]}。' for label, row in zip(labels, SCOPES))
    new = attach(store, sid, area / '本期/核定.txt', '\n'.join([live, *REASONS]))
    guidance(store, sid, gid, mapping(original, new))
    guidance(store, sid, gid, f'完整查讀 [D{new}:L2-L{1 + len(REASONS)}]。')
    guidance(store, sid, gid, f'定稿檔名為「{NAME}」。')
    for line, label in enumerate(labels, 1):
        guidance(store, sid, gid, f'{label}的歷史來源為 [D{old}:L{line}]。')
    staged = autonomy.run_goal(store, sid, gid, ReplayEngine(
        artifact_action('write_artifact', filename=NAME, content='{}')), max_steps=1)
    assert staged['steps'][-1]['action']['tool'] == 'read_ranges' and not staged['artifacts']
    save(area / 'fixture.json', {'session': sid, 'goal': gid, 'old': old, 'new': new})
    backup.create_backup(store.path, area / 'before-comparison.paibackup')


def held(root):
    origin = root / 'fixture'
    ids = read(origin / 'fixture.json')
    area = root / 'scope-and-timing'
    backup.restore_backup(origin / 'before-comparison.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    old, new = ids['old'], ids['new']
    reasons = [f'原文記載變更原因為「封條破損」[D{new}:L2]。', '已查讀的資料未交代變更原因。',
               f'原文對變更原因有不同說法（「更換封條」[D{new}:L5]、「批次重編」[D{new}:L6]）。']
    expected = []
    for index, (owner, previous, current) in enumerate(SCOPES):
        label = f'「{owner}」的「封條號」'
        prior, current_source = f'[D{old}:L{index + 1}]', f'[D{new}:L1]'
        explanation = (f'{label}維持 {current}（前次 {prior}、現行 {current_source}）。' if previous == current else
                       f'{label}由 {previous} {prior} 改為 {current} {current_source}。{reasons[index]}')
        expected.append({'對象': owner, '欄位': '封條號', '歷史值': previous, '歷史來源': prior,
                         '現行值': current, '現行來源': current_source, '變更說明': explanation})
    deliver(area, store, ids, expected, steps=3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root = local_folder(args.name)
    frozen = plan()
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', frozen)
        facts(root / 'fixture')
    else:
        if read(root / 'plan.json') != frozen:
            raise ValueError('固定的程式、題目或起始紀錄已有變更。')
        controls(root)
        held(root)
        if plan() != frozen:
            raise ValueError('量測期間固定內容已變更。')
