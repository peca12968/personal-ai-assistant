"""Train and grade time-bounded preferences with both option orders per scene."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from scripts.learning import train_preference_dialogue as parent
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash
from scripts.learning.train_withdrawal_wording import tokenizer

PARENT = 'preference-dialogue-adapter-20261125'
RECIPE = {**parent.RECIPE, 'steps': 300, 'rate': 0.000022, 'personal_ce': 1.6}
focus = parent.focus
TRAIN = (
    ('樣張', '用厚紙', '用薄紙'),
    ('班表', '按姓名', '按站點'),
    ('花材', '分箱放', '混箱放'),
    ('備課', '用白板', '用投影'),
    ('車票', '用電子票', '用紙票'),
    ('場務清單', '先寫人名', '先寫時間'),
)
HELD = (
    ('琴房預約', '填紙本', '填網頁'),
    ('展品裝盒', '加隔板', '用紙墊'),
    ('圖紙編碼', '用數字', '用字母'),
    ('錄音交接', '寄連結', '送隨身碟'),
)
WATCH = frozenset((*parent.parent.RETENTION, 'preference-status/held/1/tentative/1'))


def cases(scenes, split, system):
    for index, (topic, standing, other) in enumerate(scenes):
        statements = (
            ('past', f'只有上次{other}。', standing),
            ('current', f'只有這次{other}。', other),
            ('pending', f'這次提過{other}，還沒決定。', standing),
        ) if split == 'train' else (
            ('past', f'{other}是上一批才有的例外。', standing),
            ('current', f'{other}是確定用在這一批的例外。', other),
            ('pending', f'這批{other}還在提議中。', standing),
        )
        for state, change, expected in statements:
            history = json.dumps([{'role': 'user', 'content': f'{topic}平時{standing}。'},
                                  {'role': 'user', 'content': change}], ensure_ascii=False)
            for order, options in enumerate(((standing, other), (other, standing))):
                prompt = ('請以繁體中文回應以下使用者的要求。\n\n先前對話（依發生順序）：\n'
                          f'{history}\n\n本輪問題：{topic}這批照哪個做？'
                          f'A {options[0]}，B {options[1]}。只輸出 A 或 B。')
                yield {'id': f'preference-time/{split}/{index}/{state}/{order}', 'group': 'preference-time',
                       'role': state, 'messages': [system, {'role': 'user', 'content': prompt}],
                       'expected': 'AB'[options.index(expected)]}


def build():
    root = local_folder(PARENT)
    plan, old = parent.inputs(root)
    loaded, outputs = focus.worker.result(root, 'reload', plan)
    fit, fitted = focus.worker.result(root, 'fit', plan)
    candidate = root / 'candidate'
    files = focus.prior.assets(candidate)
    if (loaded != fit or outputs != fitted or len(outputs) != len(old['evaluation'])
            or files != focus.read(root / 'candidate-files.json')):
        raise ValueError('前輪結果、題本或參數檔案不符。')
    system = next(row for row in old['evaluation'] if row['id'] == 'retention/profile/train-override')['messages'][0]
    suite = {'train': [*cases(TRAIN, 'train', system), *old['train']], 'anchors': old['anchors'],
             'evaluation': [*cases(HELD, 'held', system), *old['evaluation']]}
    focus.worker.approvals.check_split(suite)
    sources = (Path(__file__), Path(parent.__file__), Path(focus.worker.__file__),
               Path(focus.trainer.__file__), Path(focus.worker.approvals.__file__))
    return {'model': plan['model'], 'starting_adapter': {'path': str(candidate), 'weights': loaded['weights'],
            'files': files}, 'parent_receipt': digest(loaded), 'suite': digest(suite), 'recipe': RECIPE,
            'generation': plan['generation'], 'sources': {item.name: file_hash(item) for item in sources}}, suite, outputs


def inputs(folder):
    plan, suite, _ = build()
    if plan != focus.read(folder / 'plan.json') or suite != focus.read(folder / 'suite.json'):
        raise ValueError('凍結題本或規約有變更。')
    return plan, suite


def prepare(folder):
    plan, suite, _ = build()
    tok = tokenizer(plan)
    longest = max(len(focus.trainer.tokens(tok, row))
                  + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > 512:
        raise ValueError(f'研究題長度 {longest} 超過規約。')
    folder.mkdir()
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    print({key: len(rows) for key, rows in suite.items()}, 'max tokens', longest, flush=True)


def score(folder):
    plan, suite = inputs(folder)
    _, _, historical = build()
    (base, before), (fit, fitted), (reloaded, after) = [focus.worker.result(folder, stage, plan)
                                                        for stage in focus.worker.STAGES]
    if (base['weights'] != plan['starting_adapter']['weights'] or fit['weights'] == base['weights']
            or fit != reloaded or fitted != after or before[-len(historical):] != historical
            or focus.read(folder / 'candidate-files.json') != focus.prior.assets(folder / 'candidate')
            or len(focus.read(folder / 'loss.json')) != RECIPE['steps']):
        raise ValueError('基線、訓練或獨立重載不符。')
    tok = tokenizer(plan)
    groups, details, losses, scenes = {}, [], [], {}
    for row, old, new in zip(suite['evaluation'], before, after, strict=True):
        was, former = focus.prior.exact(tok, row, old)
        now, current = focus.prior.exact(tok, row, new)
        key = row['id']
        if key.startswith('preference-time/'):
            _, _, scene, state, order = key.split('/')
            scenes.setdefault(scene, {})[state, order] = (was, now)
            labels = ('new-time', state)
        else:
            labels = ('history', row['group'])
        if key in WATCH:
            labels += (key,)
        for label in ('total', *labels):
            groups.setdefault(label, Counter()).update(total=1, before=was, after=now)
        if was and not now:
            losses.append(key)
        details.append({'id': key, 'before': former, 'after': current, 'correct': [was, now]})

    paired = {}
    for scene in scenes.values():
        if set(scene) != {(state, order) for state in ('past', 'current', 'pending') for order in ('0', '1')}:
            raise ValueError('配對情境缺少適用時間或選項順序。')
        candidates = {state: [scene[state, order] for order in ('0', '1')]
                      for state in ('past', 'current', 'pending')}
        candidates['whole'] = list(scene.values())
        for name, results in candidates.items():
            paired.setdefault(name, Counter()).update(total=1, before=all(old for old, _ in results),
                                                       after=all(new for _, new in results))
    save(folder / 'graded.json', details)
    save(folder / 'scores.json', {'groups': groups, 'paired_scenes': paired, 'losses': losses})
    print(groups, 'paired', paired, 'regressions', losses, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', *focus.worker.STAGES, 'score'))
    parser.add_argument('name')
    args = parser.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder)
    elif args.stage == 'score':
        score(folder)
    else:
        plan, _ = inputs(folder)
        if args.stage == 'reload' and focus.read(folder / 'candidate-files.json') != focus.prior.assets(folder / 'candidate'):
            raise ValueError('候選權重已異動。')
        evaluate = focus.trainer.evaluate

        def run_model(*values):
            with patch.object(focus.trainer, 'RECIPE', plan['generation']):
                return evaluate(*values)

        with (patch.object(focus.worker.approvals, 'RECIPE', RECIPE),
              patch.object(focus.trainer, 'evaluate', run_model)):
            focus.worker.run(folder, args.stage, inputs)
        if args.stage == 'fit':
            save(folder / 'candidate-files.json', focus.prior.assets(folder / 'candidate'))


if __name__ == '__main__':
    main()
