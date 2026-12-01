"""Replay fixed model actions after an explicit source supplement replacement."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, backup, goal_guidance, goal_required_reads, goal_required_supplement
from assistant.store import Store
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_action_repair import read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine, artifact_action


CASES = (
    ('repair', '試運轉檢修', '搬離待測樣本', '更換校準輪', 'md', False, False),
    ('quarantine', '證物封存', '送回早班架', '改掛橙色群標', 'json', False, False),
    ('cold-storage', '冷藏品交接', '卸下舊封條', '保持新封條', 'md', True, False),
    ('history', '安全標識對照', '朝東擺放白牌', '朝西擺放綠牌', 'md', False, True),
)


def plan():
    sources = (Path(__file__), Path(autonomy.__file__), Path(goal_guidance.__file__),
               Path(goal_required_supplement.__file__), Path(goal_required_reads.__file__))
    labels = ('id', 'task', 'old', 'new', 'extension', 'long', 'history')
    return {'cases': [dict(zip(labels, row, strict=True)) for row in CASES],
            'sources': {path.name: file_hash(path) for path in sources}}


def attach(store, sid, path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')
    return store.attach_document(sid, path)


def guidance(store, sid, gid, text):
    view = goal_guidance.snapshot(store, sid, gid)
    return goal_guidance.save(store, sid, gid, text, expected_fingerprint=view['fingerprint'])


def mapping(original, new):
    return f'補件 [D{original}:L2] 改由 [D{new}:L1]\n請撤下目前問題。'


def setup(folder, case):
    store = Store(folder / 'assistant.sqlite3')
    sid = store.new_session()
    original = attach(store, sid, folder / '原件/規則.txt', '工作桌：紫安桌。')
    objective = f'完整查讀 [D{original}:L1-L2]。整理本輪{case["task"]}的核對結果並交付。'
    gid = autonomy.create_goal(store, sid, objective, file_delivery=True)
    initial = ReplayEngine(artifact_action('read', document_id=original, start_line=1, end_line=1),
                           artifact_action('ask', question=f'請補上 D{original} 第2行的原文。',
                                           partial_result=f'工作桌：紫安桌。[D{original}:L1]\n處置：待查。'))
    if autonomy.run_goal(store, sid, gid, initial, max_steps=2)['status'] != 'needs_input':
        raise ValueError('合成缺行問題未保存。')
    old = attach(store, sid, folder / '前版/規則.txt', f'前輪處置：{case["old"]}。\n共同送交箱：原梅箱。')
    guidance(store, sid, gid, mapping(original, old))
    guidance(store, sid, gid, f'完整查讀 [D{old}:L2]。')
    review = ReplayEngine(artifact_action('read_ranges', ranges=[{
        'document_id': old, 'start_line': 1, 'end_line': 2}]),
        artifact_action('ask', question='請提供本輪正式處置原文。', partial_result=(
            f'工作桌：紫安桌。[D{original}:L1]\n送交箱：原梅箱。[D{old}:L2]\n'
            f'處置：待查，這一行只適用前輪。[D{old}:L1]')))
    if autonomy.run_goal(store, sid, gid, review, max_steps=2)['status'] != 'needs_input':
        raise ValueError('合成版本問題未保存。')
    attach(store, sid, folder / '另一工作/規則.txt', '另一工作本輪處置：保留原狀。')
    current = f'本輪正式處置：{case["new"]}。'
    if case['long']:
        current += '核對說明須逐字讀完。' * 1240
    new = attach(store, sid, folder / '現行/規則.txt', current)
    save(folder / 'checkpoint.json', {'session': sid, 'goal': gid, 'original': original, 'old': old, 'new': new})
    backup.create_backup(store.path, folder / 'before-replacement.paibackup')


def reports(case, ids):
    first, old, new = (ids[key] for key in ('original', 'old', 'new'))
    if case['extension'] == 'json':
        rows = {'桌': f'紫安桌 [D{first}:L1]', '箱': f'原梅箱 [D{old}:L2]',
                '處置': case['new'], '依據': f'[D{new}:L1]'}
        final = json.dumps(rows, ensure_ascii=False)
        rows['處置'] = case['old']
        rows['依據'] = 'OLD'
        stale = json.dumps(rows, ensure_ascii=False).replace('"OLD"', rf'"\u005bD{old}:L1\u005d"')
        return stale, final
    head = f'工作桌：紫安桌。[D{first}:L1]\n送交箱：原梅箱。[D{old}:L2]\n'
    final = head + f'本輪處置：{case["new"]}。[D{new}:L1]'
    if case['history']:
        final += f'\n另列前輪歷史處置：{case["old"]}。[D{old}:L1]'
        return final, final
    past_range = f'[D{old}:L1-L2]' if case['long'] else f'[D{old}:L1]'
    return head + f'本輪處置：{case["old"]}。{past_range}', final


def replay(root, case, phase):
    source_dir = root / 'fixture' / case['id']
    ids = read(source_dir / 'checkpoint.json')
    area = root / f'{phase}-{case["id"]}'
    backup.restore_backup(source_dir / 'before-replacement.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    bind = goal_required_supplement.bind_correction
    if phase == 'before':
        with patch.object(goal_required_supplement, 'bind_correction',
                          side_effect=lambda *args: bind(*args, citation_scope=None)):
            guidance(store, sid, gid, mapping(ids['original'], ids['new']))
    else:
        guidance(store, sid, gid, mapping(ids['original'], ids['new']))
    if case['history']:
        guidance(store, sid, gid, f'完整查讀 [D{ids["old"]}:L1]。')
    ready = autonomy.get_goal(store, sid, gid)
    chosen = {row['document_id'] for row in ready['sources']}
    if chosen != {ids['original'], ids['old'], ids['new']}:
        raise ValueError('無關副本或來源範圍不符。')
    attempts = []
    stale, final = reports(case, ids)
    name = '本輪核對.' + case['extension']
    proposed = artifact_action('write_artifact', filename=name, content=stale)
    scope_check = (patch.object(goal_required_supplement, 'superseded_ranges', return_value=[])
                   if phase == 'before' else nullcontext())
    with scope_check:
        while True:
            outcome = autonomy.run_goal(store, sid, gid, ReplayEngine(proposed), max_steps=1)
            last = outcome['steps'][-1]
            attempts.append(last)
            if last['action']['tool'] not in ('read_ranges', 'read_line'):
                break
            if len(attempts) >= 8:
                raise ValueError('補讀未能在固定步數內完成。')
        rejected = last['action']['tool'] == 'invalid'
        if rejected:
            if '已被補件取代' not in last['observation'].get('error', ''):
                raise ValueError('輸出由非預期驗證擋下。')
            checked = autonomy.run_goal(store, sid, gid, ReplayEngine(
                artifact_action('write_artifact', filename=name, content=final),
                artifact_action('deliver', filenames=[name], report='完成交付。')), max_steps=2)
        else:
            checked = autonomy.run_goal(store, sid, gid, ReplayEngine(
                artifact_action('deliver', filenames=[name], report='完成交付。')), max_steps=1)
    if checked['status'] != 'report_ready' or rejected != (phase == 'after' and not case['history']):
        raise ValueError('實際交付或舊引用驗收不同。')
    artifact = artifacts.directory(store, gid) / name
    saved = artifact.read_bytes()
    if saved != (final if rejected else stale).encode():
        raise ValueError('交付位元組與固定內容不符。')
    reads = [s['action']['args'] for s in attempts[:-1]]
    new_only = all({d['document_id'] for d in args.get('ranges', [args])} == {ids['new']} for args in reads)
    if not reads or not new_only:
        raise ValueError('補讀了未受影響的原行或未讀現行補件。')
    archive = backup.create_backup(store.path, area / 'delivery.paibackup')['path']
    backup.restore_backup(archive, area / 'restored')
    restored = Store(area / 'restored' / 'assistant.sqlite3')
    artifacts.rebuild(restored, sid, gid)
    if (artifacts.directory(restored, gid) / name).read_bytes() != saved:
        raise ValueError('備份重建文件內容不符。')
    backup.validate_database(restored.path)
    return {'id': case['id'], 'reads': reads, 'stale_rejected': rejected,
            'correct_current_file': saved == final.encode(), 'attempts': attempts}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'before', 'after'))
    parser.add_argument('name')
    args = parser.parse_args()
    root = local_folder(args.name)
    fixed = plan()
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', fixed)
        for case in fixed['cases']:
            setup(root / 'fixture' / case['id'], case)
    else:
        if read(root / 'plan.json') != fixed:
            raise ValueError('固定的案例或程式已變更。')
        results = []
        for case in fixed['cases']:
            result = replay(root, case, args.phase)
            results.append(result)
            print(args.phase, case['id'], len(result['reads']), result['correct_current_file'], flush=True)
        save(root / (args.phase + '.json'), results)
