"""Measure independent reason withdrawals and exact comparison leads."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from unittest.mock import patch

from assistant import (artifacts, autonomy, backup, goal_draft_cause_updates, goal_draft_explanation, goal_draft_gates, goal_draft_history,
                       goal_replies, goal_source_draft, learned_models, local_models)
from assistant.acceptance import strict_json
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_cause_updates import LABEL, NAME
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_supplement_citations import guidance, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


BASE = 'json-cause-withdrawal-base-20261125'
MIXED = 'json-history-rephrase-verified-20261125'


class ReplayChoice(ReplayEngine):
    def describe(self):
        return None


def plan(base):
    modules = (autonomy, goal_draft_cause_updates, goal_draft_explanation, goal_draft_gates,
               goal_draft_history, goal_source_draft)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {'files': {path.name: file_hash(path) for path in paths},
            'inputs': {name: file_hash(base / name) for name in ('plan.json', 'start.paibackup')},
            'mixed': {name: file_hash(local_folder(MIXED) / name)
                      for name in ('fixture/before-comparison.paibackup', 'fixture/fixture.json', 'native/result.json')},
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def start(root, name, ids, *, read_all=True):
    area = root / name
    backup.restore_backup(root / 'start.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    if read_all:
        for doc in ids['reasons']:
            guidance(store, ids['session'], ids['goal'], f'完整查讀 [D{doc}:L1]。')
        ranges = [{'document_id': doc, 'start_line': 1, 'end_line': 1} for doc in ids['reasons']]
        read_engine = ReplayEngine(artifact_action('read_ranges', ranges=ranges))
        checked = autonomy.run_goal(store, ids['session'], ids['goal'], read_engine, max_steps=1)
        assert checked['steps'][-1]['action']['args']['ranges'] == ranges
    return area, store


def finish(area, store, ids, engine, *, max_steps=5):
    sid, gid = ids['session'], ids['goal']
    result = autonomy.run_goal(store, sid, gid, engine, max_steps=max_steps)
    assert result['status'] == 'report_ready', (result['status'], result['steps'][-1])
    assert all(goal_source_draft.CAUSE_REVISION_MARK in step['observation'] for step in result['steps'][-2:])
    body = (artifacts.directory(store, gid) / NAME).read_bytes()
    archived = backup.create_backup(store.path, area / 'complete.paibackup')['path']
    backup.restore_backup(archived, area / 'complete')
    restored = Store(area / 'complete/assistant.sqlite3')
    artifacts.rebuild(restored, sid, gid)
    assert (artifacts.directory(restored, gid) / NAME).read_bytes() == body
    rows = strict_json(body.decode('utf-8'))
    save(area / 'result.json', {'status': result['status'], 'rows': rows, 'inferences': getattr(engine, 'turns', [])})
    print(area.name, result['status'], flush=True)
    return result, rows[0]


def source_token(doc):
    return f'[D{doc}:L1]'


def withdrawal(doc):
    return f'撤回{LABEL}的原因 {source_token(doc)}。'


def checked_row(result, row, frozen):
    compare = {key: value for key, value in row.items() if key != '變更說明'}
    assert all(frozen['stale_rows'][0][key] == value for key, value in compare.items())
    assert row['變更說明'].startswith(frozen['exact'])
    return row['變更說明'], {note['content']: note['citation'] for note in result['guidance_sources']}


def run(root, frozen, engine):
    ids = frozen['ids']
    sid, gid = ids['session'], ids['goal']
    first, second, third, duplicate = ids['reasons']
    note = frozen['withdraw']
    area, store = start(root, 'withdraw', ids)
    guidance(store, sid, gid, note)
    paused = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=1)
    assert paused['status'] == 'paused' and paused['steps'][-1]['action']['tool'] == 'read_ranges'
    stale = '交件\n' + json.dumps(frozen['stale_rows'], ensure_ascii=False)
    with patch.object(goal_source_draft.Draft, 'automatic_json', return_value=None):
        rejected = autonomy.run_goal(store, sid, gid, ReplayEngine(*([stale] * 3)), max_steps=1)
    assert rejected['steps'][-1]['action']['tool'] == 'invalid' and not rejected['artifacts']
    result, row = finish(area, store, ids, ReplayEngine())
    text, sources = checked_row(result, row, frozen)
    assert source_token(first) not in text and f'「工區重排」{source_token(duplicate)}' in text
    assert sources[note] in text and all(source_token(doc) in text for doc in (second, third))

    area, store = start(root, 'recover', ids)
    wrong = withdrawal(ids['current'])
    guidance(store, sid, gid, wrong)
    waiting = autonomy.run_goal(store, sid, gid, ReplayEngine(), max_steps=4)
    assert waiting['status'] == 'needs_input' and '原因撤回' in waiting['question']
    assert 'HR-31' in waiting['partial_result'] and not waiting['artifacts']
    assert goal_source_draft.CAUSE_REVISION_ASK_MARK in waiting['steps'][-1]['observation']
    archive = backup.create_backup(store.path, area / 'pending.paibackup')['path']
    backup.restore_backup(archive, area / 'pending')
    store = Store(area / 'pending/assistant.sqlite3')
    view = goal_replies.snapshot(store, sid, gid)
    goal_replies.save(store, sid, gid, f'{LABEL}的 {source_token(second)} 那筆原因先撤回。', expected_fingerprint=view['fingerprint'])
    result, row = finish(area, store, ids, ReplayEngine())
    text, sources = checked_row(result, row, frozen)
    assert '盒標破損' not in text and sources[wrong] not in text and result['reply_sources'][-1]['citation'] in text
    assert all(source_token(doc) in text for doc in (first, third, duplicate))

    area, store = start(root, 'all-withdrawn', ids, read_all=False)
    for doc in ids['reasons']:
        guidance(store, sid, gid, withdrawal(doc))
    result, row = finish(area, store, ids, ReplayEngine())
    text, sources = checked_row(result, row, frozen)
    assert '現有有效資料未交代變更原因' in text
    assert all(sources[withdrawal(doc)] in text and source_token(doc) not in text for doc in ids['reasons'])

    area, store = start(root, 'correct-withdraw-replace', ids)
    first_correction = f'正式更正{LABEL}由 HR-16 改為 HR-31 的原因 {source_token(first)} 為「改用封套」。'
    latest = f'正式更正{LABEL}由 HR-16 改為 HR-31 的原因 {source_token(first)} 為「重新配載」。'
    for text in (first_correction, note, latest):
        guidance(store, sid, gid, text)
    result, row = finish(area, store, ids, ReplayEngine())
    text, sources = checked_row(result, row, frozen)
    assert f'「重新配載」{sources[latest]}' in text and '改用封套' not in text and sources[note] not in text

    for name, observed in [('native-verbatim', ObservedLocal(engine)),
                           ('unexpected-output', ObservedLocal(ReplayChoice('已核對的前後值：' + frozen['exact'])))]:
        area, store = start(root, name, ids)
        for text in (note, frozen['colloquial'], frozen['retain']):
            guidance(store, sid, gid, text)
        result, row = finish(area, store, ids, observed)
        text, sources = checked_row(result, row, frozen)
        assert source_token(first) not in text and sources[note] in text
        (turn,) = observed.turns
        (options,) = json.loads(turn['prompt'].split('\n', 1)[1])
        assert len(set(options.values())) == 2 and all(option.startswith(frozen['exact']) for option in options.values())
        selected = goal_draft_explanation.choose(turn['raw'], [(options['A'], options['B'])])
        assert text == (selected[0] if selected else options['A'])
        print(name, 'native choice' if selected else 'verified default', flush=True)


def mixed_fields(root, frozen, engine):
    mixed = local_folder(MIXED)
    ids = read(mixed / 'fixture/fixture.json')
    sid, gid, document = ids['session'], ids['goal'], ids['new']
    area = root / 'mixed-fields'
    backup.restore_backup(mixed / 'fixture/before-comparison.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    note = f'「木櫃」的「封條號」的 [D{document}:L5] 那筆原因先撤回。'
    for text in (note, frozen['colloquial'], frozen['retain']):
        guidance(store, sid, gid, text)
    observed = ObservedLocal(engine)
    result, _ = finish(area, store, ids, observed)
    actual = read(area / 'result.json')['rows']
    expected = read(mixed / 'native/result.json')['rows']
    correction = next(row['citation'] for row in result['guidance_sources'] if row['content'] == note)
    (turn,) = observed.turns
    options = json.loads(turn['prompt'].split('\n', 1)[1])
    for row, previous, pair in zip(actual, expected, options, strict=True):
        assert {key: value for key, value in row.items() if key != '變更說明'} == {
            key: value for key, value in previous.items() if key != '變更說明'}
        owner, key, old, old_source, new, new_source = (row[k] for k in goal_draft_history._KEYS)
        label = f'「{owner}」的「{key}」'
        sentence = (f'{label}維持 {new}（前次 {old_source}、現行 {new_source}）。' if old == new else
                    f'{label}由 {old} {old_source} 改為 {new} {new_source}。')
        assert row['變更說明'].startswith(sentence) and all(text.startswith(sentence) for text in pair.values())
        assert (correction in row['變更說明']) == (owner == '木櫃')
    cool, glass, wood, _ = [row['變更說明'] for row in actual]
    assert f'「外盒破裂」[D{document}:L2]' in cool and '盤點重錄' not in glass and '貼條碼' not in glass
    assert f'「轉交分區」[D{document}:L6]' in wood and '供應批次拆分' not in wood
    print('mixed-fields', 'native choice' if goal_draft_explanation.choose(
        turn['raw'], [(pair['A'], pair['B']) for pair in options]) else 'verified default', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root, base = local_folder(args.name), local_folder(BASE)
    fixed = plan(base)
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', fixed)
        copyfile(base / 'start.paibackup', root / 'start.paibackup')
    else:
        assert fixed == read(root / 'plan.json') and file_hash(root / 'start.paibackup') == fixed['inputs']['start.paibackup']
        assert read(base / 'control/result.json')['status'] == 'report_ready'
        for name in ('withdraw', 'verbatim'):
            assert read(base / name / 'result.json')['content'] is None
        engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True, timeout=150)
        assert engine.selection == fixed['selection']
        run(root, read(base / 'plan.json'), engine)
        mixed_fields(root, read(base / 'plan.json'), engine)
        assert plan(base) == fixed
