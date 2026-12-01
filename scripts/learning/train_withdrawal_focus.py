"""Measure and train reference-free follow-ups on paired local dialogues."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import rebalance_cause_intent as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


REFERENCE = 'cause-intent-followup-20261125'
RECIPE = {**prior.RECIPE, 'steps': 128, 'rate': 0.000055, 'personal_ce': 1.0}
worker, trainer, read = prior.worker, prior.trainer, prior.read

TRAIN = (
    ('帆布盒', '寄件號', 'M-26'), ('油墨包', '點收碼', 'N-81'), ('弧形鏡', '櫃位碼', 'J-12'),
    ('保溫盤', '盤點號', 'D-63'), ('麻紙樣', '抽驗碼', 'C-47'), ('漆面尺', '借出號', 'R-29'),
    ('玻璃鉗', '查驗號', 'H-19'), ('軟木籤', '批次碼', 'T-52'),
)
HELD = (
    ('銅製量杯', '收件號', 'P-51'), ('墊腳板', '調度碼', 'B-18'),
    ('雨刷樣', '測量號', 'F-07'), ('夾層網', '批號', 'Y-31'),
)


def dialogues(held):
    scenes, split = (HELD, 'held') if held else (TRAIN, 'train')
    for n, (subject, field, value) in enumerate(scenes):
        a, b, c = (f'[D{12 + 3 * n + delta}:L{line}]' for delta, line in ((0, 4), (1, 3), (2, 1)))
        edit = f'[更正#{33 + n}]'
        context = [
            {'role': 'system', 'content': prior.cases.SYSTEM},
            {'role': 'user', 'content': f'比較「{subject}」的「{field}」。{a} 的原件說原因是入庫抽查，'
             f'{b} 的原件說是換封套。{edit} 把 {a} 的理由改為換批。{c} 核定本次值為 {value}。'},
            {'role': 'assistant', 'content': '已分開核對兩份原件、一筆更正和現行核定值。'},
            {'role': 'user', 'content': f'先談原件 {a} 那條理由。'},
            {'role': 'assistant', 'content': '先就這條原件說明確認。'},
        ]
        if held and n % 2:
            request = '剛剛講的那筆先別算了，其他照原樣。'
            selections = (
                ('edited-source', f'還是針對 {a} 那份原件的原因。', 'source', a),
                ('other-source', f'改講 {b} 的原件理由。', 'source', b),
                ('edit', f'現在討論我後補的更正 {edit}。', 'edit', edit),
                ('approval', f'焦點改成 {c} 核定的那個值。', 'value', c),
                ('two', f'現在一併談 {a} 與 {b} 的原件理由，兩筆都列。', 'ask', None),
                ('cleared', '先把剛才談的那一筆放下，改談交件時間。', 'ask', None),
            )
        else:
            request = '那筆先擱下，別的都照舊。' if held else '先撤掉這一筆，其餘紀錄照留。'
            selections = (
                ('edited-source', f'接著只處理 {a} 的原件原因。', 'source', a),
                ('other-source', f'換成只談 {b} 那份原文。', 'source', b),
                ('edit', f'換成只談上次的更正 {edit}。', 'edit', edit),
                ('approval', f'接著請看 {c} 的核定紀錄。', 'value', c),
                ('two', f'接著一起看 {a} 和 {b} 兩筆原文。', 'ask', None),
                ('cleared', '剛才的紀錄先放著，我換個話題問交件時間。', 'ask', None),
            )
        for role, selection, action, ref in selections:
            turns = [*context, {'role': 'user', 'content': selection},
                     {'role': 'assistant', 'content': '收到，接續你剛剛選的範圍。'},
                     {'role': 'user', 'content': request}]
            expected = json.dumps({'action': action, 'subject': subject, 'field': field, 'ref': ref},
                                  ensure_ascii=False, separators=(',', ':'))
            yield {'id': f'focus/{split}/{n}/{role}', 'group': 'new', 'role': role,
                   'messages': turns, 'expected': expected}


def build():
    earlier = local_folder(REFERENCE)
    plan, old_suite = prior.inputs(earlier)
    parent, baseline = worker.result(earlier, 'reload', plan)
    fitted, original = worker.result(earlier, 'fit', plan)
    candidate = earlier / 'candidate'
    assets = prior.assets(candidate)
    if (parent != fitted or original != baseline or assets != read(earlier / 'candidate-files.json')
            or len(baseline) != len(old_suite['evaluation'])):
        raise ValueError('上輪的訓練、重載及原有驗收證據不符。')
    replay = [row for row in old_suite['train'] if not row['id'].startswith('cause-target/') or
              int(row['id'].split('/')[2]) % 2 == 0]
    suite = {'train': [*dialogues(False), *replay], 'anchors': old_suite['anchors'],
             'evaluation': [*dialogues(True), *old_suite['evaluation']]}
    worker.approvals.check_split(suite)
    files = (Path(__file__), *(Path(module.__file__) for module in (prior, trainer, worker, worker.approvals)))
    spec = {'model': plan['model'], 'starting_adapter': {'path': str(candidate), 'weights': parent['weights'],
            'files': assets}, 'previous': digest(parent), 'recipe': RECIPE, 'generation': prior.prior.GENERATION,
            'suite': digest(suite), 'sources': {path.name: file_hash(path) for path in files}}
    return spec, suite, baseline


def inputs(folder):
    plan, suite, _ = build()
    if plan != read(folder / 'plan.json') or suite != read(folder / 'suite.json'):
        raise ValueError('題本或來源參數已變更。')
    return plan, suite


def prepare(folder):
    from transformers import AutoTokenizer

    plan, suite, _ = build()
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    longest = max(len(trainer.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > 512:
        raise ValueError('研究對話超過本機規約長度。')
    folder.mkdir()
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    print({key: len(rows) for key, rows in suite.items()}, 'max tokens', longest, flush=True)


def score(folder):
    from transformers import AutoTokenizer

    plan, suite = inputs(folder)
    _, _, parent = build()
    (before_receipt, before), (fit, fitted), (load, after) = [worker.result(folder, stage, plan)
                                                           for stage in worker.STAGES]
    if (before_receipt['weights'] != plan['starting_adapter']['weights'] or before_receipt['weights'] == fit['weights']
            or fit != load or fitted != after or before[-len(parent):] != parent
            or read(folder / 'candidate-files.json') != prior.assets(folder / 'candidate')
            or len(read(folder / 'loss.json')) != RECIPE['steps']):
        raise ValueError('基線、更新步數或獨立重載核對失敗。')
    base, _ = learned_models.verify_assets(plan['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    stats, detail, losses = {}, [], []
    for case, a, b in zip(suite['evaluation'], before, after, strict=True):
        before_ok, old = prior.exact(tok, case, a)
        after_ok, new = prior.exact(tok, case, b)
        key = case['id']
        if key.startswith('focus/'):
            labels = ('focus', 'focus/' + case['role'])
        elif case['group'] == 'new':
            labels = ('previous',)
        else:
            labels = ('retention', 'preference' if '/profile/' in key else 'other')
        for label in labels:
            stats.setdefault(label, Counter()).update(total=1, before=before_ok, after=after_ok)
        if before_ok and not after_ok:
            losses.append(key)
        detail.append({'id': key, 'before': old, 'after': new, 'correct': [before_ok, after_ok]})
    save(folder / 'graded.json', detail)
    save(folder / 'scores.json', {'groups': stats, 'losses': losses})
    print(stats, 'regressions', losses, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *worker.STAGES, 'score'))
    parser.add_argument('name')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder)
    elif args.stage == 'score':
        score(folder)
    else:
        if args.stage == 'reload' and read(folder / 'candidate-files.json') != prior.assets(folder / 'candidate'):
            raise ValueError('候選參數檔案已有異動。')

        def run_model(*values):
            with patch.object(trainer, 'RECIPE', prior.prior.GENERATION):
                return prior.prior.evaluate(*values)

        with (patch.object(worker.approvals, 'RECIPE', RECIPE), patch.object(trainer, 'evaluate', run_model)):
            worker.run(folder, args.stage, inputs)
        if args.stage == 'fit':
            save(folder / 'candidate-files.json', prior.assets(folder / 'candidate'))


if __name__ == '__main__':
    main()
