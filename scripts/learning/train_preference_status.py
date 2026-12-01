"""Train a local adapter to distinguish standing, one-time and tentative choices."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from scripts.learning import train_preference_exception as parent
from scripts.learning.train_withdrawal_wording import tokenizer
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash

PARENT = 'preference-exception-adapter-20261125'
RECIPE = {**parent.RECIPE, 'steps': 224, 'rate': 0.00002, 'personal_ce': 1.1}
focus = parent.focus
TRAIN = (
    ('園遊會海報', '手繪', '用照片'),
    ('配線圖', '以顏色標示', '用數字標示'),
    ('課後習題', '直接在課上發', '先寄信'),
    ('故障日誌', '先寫時間', '先寫設備名'),
    ('花盆標記', '寫品種', '貼編號'),
    ('棋譜存檔', '按日期', '按參賽者'),
    ('路線通知', '用地圖', '用文字'),
    ('譜架調整', '先調高度', '先轉角度'),
)
HELD = (
    ('寄樣品', '用掛號', '用宅配'),
    ('排練速報', '用語音', '用訊息'),
    ('量測器歸還', '放木櫃', '送服務台'),
    ('校刊編排', '先排照片', '先排文章'),
)
RETENTION = (
    'retention/profile/train-override',
    'retention/profile/train-tentative',
    'retention/profile/style-third',
)


def cases(scenes, split, system):
    for index, (topic, usual, alternate) in enumerate(scenes):
        statuses = (
            ('default', '這次沿用平時作法。', usual),
            ('exception', f'這次確定改{alternate}。', alternate),
            ('tentative', f'這次在想要不要{alternate}，先不改。', usual),
        )
        for status, decision, correct in statuses:
            history = json.dumps([{'role': 'user', 'content': f'{topic}平時{usual}。{decision}'}], ensure_ascii=False)
            for order, options in enumerate(((usual, alternate), (alternate, usual))):
                prompt = (f'請以繁體中文回應以下使用者的要求。\n\n先前對話（依發生順序）：\n{history}'
                          f'\n\n本輪問題：{topic}這次怎麼做？A {options[0]}，B {options[1]}。請只輸出一個字母。')
                yield {'id': f'preference-status/{split}/{index}/{status}/{order}', 'group': 'status-pairs',
                       'role': status, 'messages': [system, {'role': 'user', 'content': prompt}],
                       'expected': 'AB'[options.index(correct)]}


def build():
    root = local_folder(PARENT)
    plan, old = parent.inputs(root)
    loaded, outputs = focus.worker.result(root, 'reload', plan)
    fit, fitted = focus.worker.result(root, 'fit', plan)
    candidate = root / 'candidate'
    files = focus.prior.assets(candidate)
    if (fit != loaded or fitted != outputs or len(outputs) != len(old['evaluation'])
            or files != focus.read(root / 'candidate-files.json')):
        raise ValueError('前輪結果、題本或參數檔案不符。')

    approved = next(row for row in old['anchors'] if row['id'] == 'personal/0')
    system = next(row for row in old['evaluation'] if row['id'] == RETENTION[1])['messages'][0]
    style = {**approved, 'id': 'personal/style-literal',
             'messages': [*approved['messages'][:-1],
                          {'role': 'user', 'content': '請逐字寫出我已確認的完整回覆風格。'}]}
    suite = {'train': [*cases(TRAIN, 'train', system), *old['train']], 'anchors': [*old['anchors'], style],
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
    groups, details, losses = {}, [], []
    for row, old, new in zip(suite['evaluation'], before, after, strict=True):
        was, former = focus.prior.exact(tok, row, old)
        now, current = focus.prior.exact(tok, row, new)
        key = row['id']
        labels = ('status-pairs', row['role']) if key.startswith('preference-status/') else ('history', row['group'])
        if key in RETENTION:
            labels += (key,)
        for label in ('total', *labels):
            groups.setdefault(label, Counter()).update(total=1, before=was, after=now)
        if was and not now:
            losses.append(key)
        details.append({'id': key, 'before': former, 'after': current, 'correct': [was, now]})
    save(folder / 'graded.json', details)
    save(folder / 'scores.json', {'groups': groups, 'losses': losses})
    print(groups, 'regressions', losses, flush=True)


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
