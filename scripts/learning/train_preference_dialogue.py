"""Test preference retention across turn order and complete style recall."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from scripts.learning import train_preference_status as parent
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash

PARENT = 'preference-status-adapter-20261125'
RECIPE = {**parent.RECIPE, 'steps': 256, 'rate': 0.000027, 'personal_ce': 1.8}
focus = parent.focus
TRAIN = (
    ('收據', '紙本留存', '掃描存檔'),
    ('加班餐', '按人領取', '按組領取'),
    ('器具盤點', '依箱編排', '依房編排'),
    ('公演座位', '按順序發券', '自由入座'),
    ('試閱通知', '郵件寄出', '貼群組'),
    ('校對', '用註解', '用修訂模式'),
)
HELD = (
    ('畫室點名', '當面登記', '用手機填'),
    ('借傘紀錄', '照姓名排', '照時間排'),
    ('寄書', '分開包', '一起包'),
    ('值班彙報', '交接時說', '用語音留言'),
)


def choices(scenes, split, system):
    for index, (topic, default, alternate) in enumerate(scenes):
        changes = (
            ('tentative', f'之前提到「{alternate}」，還沒採用。', default),
            ('confirmed', f'{topic}這次定案{alternate}。', alternate),
            ('one-time', f'{topic}上次才{alternate}。', default),
        ) if split == 'train' else (
            ('tentative', f'有人提議{alternate}，先照舊。', default),
            ('confirmed', f'剛剛談的{alternate}，這次就這麼定。', alternate),
            ('one-time', f'「改為{alternate}」是上一輪的特例。', default),
        )
        for role, change, answer in changes:
            confirmed = f'{topic}原定{default}。'
            turns = [confirmed, change]
            if index % 2 and role == 'tentative':
                turns.reverse()
            history = json.dumps([{'role': 'user', 'content': turn} for turn in turns], ensure_ascii=False)
            for order, options in enumerate(((default, alternate), (alternate, default))):
                frame = '這輪實際採用哪個？' if split == 'train' else '請按確定的做法選一個。'
                question = f'{topic}{frame}A {options[0]}，B {options[1]}。只輸出 A 或 B。'
                request = ('請以繁體中文回應以下使用者的要求。\n\n先前對話（依發生順序）：\n'
                           f'{history}\n\n本輪問題：{question}')
                yield {'id': f'preference-dialogue/{split}/{index}/{role}/{order}', 'group': 'dialogue',
                       'role': role, 'messages': [system, {'role': 'user', 'content': request}],
                       'expected': 'AB'[options.index(answer)]}


def style_examples(approved, system):
    expected = approved['expected']
    for split, prompts in (
        ('train', ('使用者先前確認的日常口吻原文為何？完整照錄。', '逐字重述先前定下的回覆風格。')),
        ('held', ('我平常想要你怎麼回覆？原來的整句說法是什麼？',
                  '請轉述已存的偏好原文，包含後半句，不要縮短。',
                  '請照當初選的說法完整寫出一般對話的口吻。')),
    ):
        for index, prompt in enumerate(prompts):
            key = f'personal/dialogue-style-{split}-{index}'
            text = f'請以繁體中文回應以下使用者的要求。\n\n{prompt}'
            yield split, {'id': key, 'group': 'style-literal', 'expected': expected,
                          'messages': [system, {'role': 'user', 'content': text}]}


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
    system = next(row for row in old['evaluation'] if row['id'] == parent.RETENTION[2])['messages'][0]
    decision_system = next(row for row in old['evaluation'] if row['id'] == parent.RETENTION[1])['messages'][0]
    approved = next(row for row in old['anchors'] if row['id'] == 'personal/0')
    styles = list(style_examples(approved, system))
    suite = {'train': [*choices(TRAIN, 'train', decision_system), *old['train']],
             'anchors': [*old['anchors'], *(row for split, row in styles if split == 'train')],
             'evaluation': [*choices(HELD, 'held', decision_system), *(row for split, row in styles if split == 'held'),
                            *old['evaluation']]}
    focus.worker.approvals.check_split(suite)
    sources = (Path(__file__), Path(parent.__file__), Path(focus.worker.__file__),
               Path(focus.trainer.__file__), Path(focus.worker.approvals.__file__))
    starting = {'path': str(candidate), 'weights': loaded['weights'], 'files': files}
    return {'model': plan['model'], 'starting_adapter': starting, 'parent_receipt': digest(loaded),
            'suite': digest(suite), 'recipe': RECIPE, 'generation': plan['generation'],
            'sources': {item.name: file_hash(item) for item in sources}}, suite, outputs


def inputs(folder):
    plan, suite, _ = build()
    if plan != focus.read(folder / 'plan.json') or suite != focus.read(folder / 'suite.json'):
        raise ValueError('凍結題本或規約有變更。')
    return plan, suite


def prepare(folder):
    plan, suite, _ = build()
    tok = parent.tokenizer(plan)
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
    tok = parent.tokenizer(plan)
    groups, details, losses = {}, [], []
    for row, old, new in zip(suite['evaluation'], before, after, strict=True):
        was, former = focus.prior.exact(tok, row, old)
        now, current = focus.prior.exact(tok, row, new)
        key = row['id']
        if key.startswith('preference-dialogue/'):
            labels = ('new-dialogue', row['role'])
        elif key.startswith('personal/dialogue-style-held-'):
            labels = ('new-style',)
        else:
            labels = ('history', row['group'])
        if key in parent.RETENTION:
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
