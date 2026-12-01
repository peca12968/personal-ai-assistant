"""Continue a verified local adapter on paired default and one-time choices."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from scripts.learning import train_withdrawal_wording as parent_study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


PARENT = 'cause-focus-wording-adapter-reload-20261125'
RECIPE = {**parent_study.RECIPE, 'steps': 176, 'rate': 0.000028}
focus = parent_study.focus
TRAIN = (
    ('揀貨單', '晚班試行', '按巷道排序', '按貨號排序'),
    ('到貨通知', '冷藏材料演練', '傳一則摘要', '列出每箱的明細'),
    ('稿件核對', '週五讀書會', '在平板上批註', '使用紙本筆記'),
    ('鋼印檢查', '設備維護期間', '直接用掃描記錄', '改用手寫紀錄'),
    ('備用鑰匙名冊', '臨時交班清單', '依姓名編排', '依櫃位編排'),
    ('招募回信', '只寄給內部志工的邀請', '沿用制式郵件', '用簡短口語訊息'),
    ('資料清點', '對外展示的樣表', '先整理到試算表', '先輸出成純文字'),
    ('場地巡查', '西側入口實地演練', '直接拍照存檔', '先登記檢查摘要'),
)
HELD = (
    ('借物登記', '展演日的臨時借用', '用紙本清冊', '用電子表單'),
    ('相片標籤', '下週社團展示版', '以題材命名', '以拍攝月份命名'),
    ('採訪摘要', '志工交流會的速讀版', '列完整問答', '只留三項決議'),
    ('教具交接', '公開觀摩課的那一次', '先核對外箱標籤', '先核對講義份數'),
)


def cases(scenes, split, system):
    for index, (subject, exception, default, special) in enumerate(scenes):
        statement = (f'{subject}平時{default}，只有{exception}改為{special}。' if index % 2 == 0 else
                     f'{exception}這次{special}，平時{subject}依舊{default}。')
        previous = json.dumps([{'content': statement, 'role': 'user'}, {'content': '收到。', 'role': 'assistant'}],
                              ensure_ascii=False)
        for role, target in (('default', '日常' + subject), ('exception', exception)):
            for order, options in enumerate(((default, special), (special, default))):
                label = 'AB'[options.index(special if role == 'exception' else default)]
                request = (f'請以繁體中文回應以下使用者的要求。\n\n先前對話（依發生順序）：\n{previous}'
                           f'\n\n本輪問題：{target}。A {options[0]}，B {options[1]}。'
                           '請只輸出一個字母。')
                yield {'id': f'preference-exception/{split}/{index}/{role}/{order}', 'group': 'exception-pairs',
                       'role': role, 'messages': [system, {'role': 'user', 'content': request}], 'expected': label}


def build():
    parent = local_folder(PARENT)
    parent_plan, suite = parent_study.inputs(parent)
    reload, baseline = focus.worker.result(parent, 'reload', parent_plan)
    fit, fitted = focus.worker.result(parent, 'fit', parent_plan)
    asset_root = parent / 'candidate'
    assets = focus.prior.assets(asset_root)
    if (fit != reload or baseline != fitted or assets != focus.read(parent / 'candidate-files.json')
            or len(baseline) != len(suite['evaluation'])):
        raise ValueError('前輪重載、題本或參數檔案不符。')
    regression = next(row for row in suite['evaluation'] if row['id'] == 'retention/profile/train-override')
    system = regression['messages'][0]
    result = {'train': [*cases(TRAIN, 'train', system), *suite['train']], 'anchors': suite['anchors'],
              'evaluation': [*cases(HELD, 'held', system), *suite['evaluation']]}
    focus.worker.approvals.check_split(result)
    sources = (Path(__file__), Path(parent_study.__file__), Path(focus.worker.__file__),
               Path(focus.trainer.__file__), Path(focus.worker.approvals.__file__))
    plan = {'model': parent_plan['model'], 'starting_adapter': {'path': str(asset_root), 'weights': reload['weights'],
            'files': assets}, 'parent_receipt': digest(reload), 'suite': digest(result), 'recipe': RECIPE,
            'generation': parent_plan['generation'], 'sources': {path.name: file_hash(path) for path in sources}}
    return plan, result, baseline


def inputs(folder):
    plan, suite, _ = build()
    if plan != focus.read(folder / 'plan.json') or suite != focus.read(folder / 'suite.json'):
        raise ValueError('凍結題本、規約或參數有變更。')
    return plan, suite


def prepare(folder):
    plan, suite, _ = build()
    tok = parent_study.tokenizer(plan)
    longest = max(len(focus.trainer.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > 512:
        raise ValueError('研究題長度超過規約。')
    folder.mkdir()
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    print({name: len(rows) for name, rows in suite.items()}, 'max tokens', longest, flush=True)


def score(folder):
    plan, suite = inputs(folder)
    _, _, historical = build()
    (base, before), (fit, fitted), (reload, after) = [focus.worker.result(folder, stage, plan)
                                                    for stage in focus.worker.STAGES]
    if (base['weights'] != plan['starting_adapter']['weights'] or base['weights'] == fit['weights']
            or fit != reload or fitted != after or before[-len(historical):] != historical
            or focus.read(folder / 'candidate-files.json') != focus.prior.assets(folder / 'candidate')
            or len(focus.read(folder / 'loss.json')) != RECIPE['steps']):
        raise ValueError('基線、訓練或獨立重載不符。')
    tok = parent_study.tokenizer(plan)
    stats, detail, losses = {}, [], []
    for case, old, new in zip(suite['evaluation'], before, after, strict=True):
        was, old_text = focus.prior.exact(tok, case, old)
        now, new_text = focus.prior.exact(tok, case, new)
        key = case['id']
        if key.startswith('preference-exception/'):
            labels = ('exception-pairs', case['role'])
        elif key.startswith('new-work/'):
            labels = ('withdrawal-pairs', 'withdrawal/' + case['role'])
        elif key == 'retention/profile/train-override':
            labels = ('history', 'original-regression')
        else:
            labels = ('history', 'history/' + case['group'])
        for label in ('total', *labels):
            stats.setdefault(label, Counter()).update(total=1, before=was, after=now)
        if was and not now:
            losses.append(key)
        detail.append({'id': key, 'before': old_text, 'after': new_text, 'correct': [was, now]})
    save(folder / 'graded.json', detail)
    save(folder / 'scores.json', {'groups': stats, 'losses': losses})
    print(stats, 'regressions', losses, flush=True)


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
