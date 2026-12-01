"""Compare native explanations on new evidence and verify safe wording selection."""
import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, backup, goal_draft_explanation, goal_draft_gates, goal_draft_history, goal_source_draft
from assistant import learned_models, local_models
from assistant.acceptance import strict_json
from assistant.local_engine import LocalEngine
from assistant.store import Store
from scripts.learning import measure_draft_explanation
from scripts.learning.experiment import local_folder, save
from scripts.learning.measure_notice_terms import ObservedLocal
from scripts.learning.measure_supplement_citations import guidance, read
from scripts.learning.protocol import file_hash
from scripts.learning.replay_notice_action_repair import ReplayEngine


SCOPES = [['冷櫃', '010', '012'], ['玻璃櫃', '021', '026'], ['木櫃', '056', '060'], ['備用櫃', '090', '090']]
LINES = [
    '「冷櫃」的「封條號」由 010 改為 012，原因是外盒破裂。',
    '「玻璃櫃」的「封條號」先貼條碼，之後由 021 改為 026。',
    '「玻璃櫃」的「封條號」由 019 改為 021，原因是盤點重錄。',
    '「木櫃」的「封條號」由 056 改為 060，原因是供應批次拆分。',
    '「木櫃」的「封條號」因轉交分區，由 056 改為 060。',
]
FILENAME = '交件核對.json'
REQUEST = '請用口語重述變更說明。'
PROMPT = ('依下列比較資料和原文，用繁體中文逐項重述，每個對象一行。每行保留前後兩份來源。'
          '若值沒變，清楚說維持原值。原文有明寫原因時，說明原因並附引用。'
          '原文只交代先後順序或另一次變更時，說明這次原因未交代。原因有不同說法時逐一列出及引用，不自行選定。\n')


def plan():
    modules = (autonomy, goal_draft_explanation, goal_draft_history, goal_source_draft, measure_draft_explanation)
    paths = (Path(__file__), *(Path(module.__file__) for module in modules))
    return {'files': {path.name: file_hash(path) for path in paths}, 'scopes': SCOPES, 'lines': LINES, 'prompt': PROMPT,
            'selection': learned_models.select(local_models.ROOT / 'data', active=True)}


def inputs(ids):
    latest = ids['new']
    evidence = [(line, f'[D{latest}:L{number}]', True) for number, line in enumerate(LINES, 2)]
    rows, states = [], []
    for number, (owner, previous, current) in enumerate(SCOPES, 1):
        rows.append({'對象': owner, '欄位': '封條號', '歷史值': previous, '歷史來源': f'[D{ids["old"]}:L{number}]',
                     '現行值': current, '現行來源': f'[D{latest}:L1]'})
        field = goal_draft_gates.Field('封條號', owner)
        causes = {} if previous == current else goal_draft_explanation._causes(field, previous, current, evidence)
        state = ('維持原值' if previous == current else '兩份原文的原因說法不同，不能選定' if len(causes) > 1 else
                 '原文有單一原因' if causes else '已讀原文沒有交代這次原因')
        states.append({'情況': state, '說法': [{'原文原因': key, '來源': value} for key, value in causes.items()]})
    return rows, states, evidence


def grade(raw, rows, states):
    lines = [line for line in raw.splitlines() if line.strip()]
    scores = []
    for row, state in zip(rows, states, strict=True):
        candidates = [line for line in lines if row['對象'] in line]
        line = candidates[0] if len(candidates) == 1 else ''
        sources = all(row[key] in line for key in ('歷史值', '現行值', '歷史來源', '現行來源'))
        causes = all(item['原文原因'] in line and item['來源'] in line for item in state['說法'])
        kinds = {'維持原值': r'維持|仍|不變|沒變|沒有變|一致',
                 '兩份原文的原因說法不同，不能選定': r'不同|衝突|不一致|不能選|無法選',
                 '已讀原文沒有交代這次原因': r'未交代|未明確|未說明|沒有.{0,8}交代|沒有.{0,8}說明|未載明|缺乏.{0,8}原因|無法.{0,8}判定',
                 '原文有單一原因': r'原因|因為|源於'}
        kind = bool(re.search(kinds[state['情況']], line))
        if state['情況'] == '已讀原文沒有交代這次原因':
            kind = kind and not any(word in line for word in ('因為先貼', '因貼條碼', '原因是先貼', '盤點重錄'))
        scores.append({'對象': row['對象'], '前後引用': sources, 'passed': sources and causes and kind})
    return scores


def prose_probe(root, engine, ids):
    rows, states, evidence = inputs(ids)
    original = '\n'.join(f'{cite} {line}' for line, cite, _ in evidence)
    results = {}
    for mode, facts in [('original', rows), ('verified', [{**r, **s} for r, s in zip(rows, states, strict=True)])]:
        prompt = PROMPT + json.dumps(facts, ensure_ascii=False) + '\n' + original
        save(root / (mode + '-prompt.json'), {'input': prompt, 'rubric': states})
        raw = engine.answer(prompt)
        results[mode] = {'raw': raw, 'scores': grade(raw, rows, states)}
        save(root / 'prose.json', results)
        print(mode, sum(row['passed'] for row in results[mode]['scores']), flush=True)


def deliver(root, label, engine, *, fallback=False):
    fixture = root / 'fixture'
    ids = read(fixture / 'fixture.json')
    area = root / label
    backup.restore_backup(fixture / 'before-comparison.paibackup', area)
    store = Store(area / 'assistant.sqlite3')
    sid, gid = ids['session'], ids['goal']
    guidance(store, sid, gid, REQUEST)
    observed = ObservedLocal(engine)
    result = autonomy.run_goal(store, sid, gid, observed, max_steps=3)
    assert result['status'] == 'report_ready' and len(observed.turns) == 1
    assert all(goal_source_draft.REPHRASE_MARK in step['observation'] for step in result['steps'][-2:])
    variants = json.loads(observed.turns[0]['prompt'].split('\n', 1)[1])
    choices = goal_draft_explanation.choose(observed.turns[0]['raw'], [(row['A'], row['B']) for row in variants])
    if fallback:
        assert choices is None
    file = artifacts.directory(store, gid) / FILENAME
    written = strict_json(file.read_text(encoding='utf-8'))
    core, states, _ = inputs(ids)
    expected = choices or [row['A'] for row in variants]
    assert written == [{**row, '變更說明': text} for row, text in zip(core, expected, strict=True)]
    scores = grade('\n'.join(expected), core, states)
    assert all(row['passed'] for row in scores)
    archived = backup.create_backup(store.path, area / 'completed.paibackup')
    backup.restore_backup(archived['path'], area / 'completed')
    restored = Store(area / 'completed/assistant.sqlite3')
    artifacts.rebuild(restored, sid, gid)
    assert (artifacts.directory(restored, gid) / FILENAME).read_bytes() == file.read_bytes()
    save(area / 'result.json', {'rows': written, 'scores': scores, 'selected_by_model': choices is not None,
                               'inferences': observed.turns, 'status': result['status']})
    print(label, result['status'], choices is not None, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    parser.add_argument('name')
    args = parser.parse_args()
    root, frozen = local_folder(args.name), plan()
    if args.phase == 'prepare':
        root.mkdir()
        save(root / 'plan.json', frozen)
        with patch.multiple(measure_draft_explanation, SCOPES=SCOPES, REASONS=LINES):
            measure_draft_explanation.facts(root / 'fixture')
    else:
        if read(root / 'plan.json') != frozen:
            raise ValueError('固定的程式、題目或本機引擎選擇已有變更。')
        engine = LocalEngine(local_models.ROOT / 'data', active=True, recover_chat_budget=True, timeout=150)
        assert engine.selection == frozen['selection']
        deliver(root, 'native', engine)
        with patch.object(ReplayEngine, 'describe', return_value=None, create=True):
            deliver(root, 'unexpected-output', ReplayEngine('因盤點而變更。'), fallback=True)
        prose_probe(root, engine, read(root / 'fixture/fixture.json'))
        if plan() != frozen:
            raise ValueError('量測期間固定內容已變更。')
