"""Continue local LoRA with paired colloquial withdrawal and clarification cases."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import train_withdrawal_focus as focus
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


PARENT = 'cause-focus-reload-20261125'
HOLDOUT = 'cause-focus-new-work-verb-pairs-20261125'
RECIPE = {**focus.RECIPE, 'steps': 160, 'rate': 0.00004}
TRAIN = (
    ('器材借調', '登錄尾碼', 'J-08', '清冊尚待核對'),
    ('園區灌溉', '巡查批號', 'U-47', '閥門需要清潔'),
    ('課桌整修', '領用證號', 'Q-19', '螺絲已經備妥'),
    ('走道照明', '檢修序號', 'D-72', '燈罩已送修'),
    ('浮標存放', '取回單號', 'R-54', '繩索仍需盤點'),
    ('共享車架', '借用代碼', 'A-58', '腳架已完成試裝'),
    ('紙樣裝箱', '箱面標號', 'Y-31', '封條未送達'),
    ('校準工具', '器件識別號', 'H-63', '指針已完成校正'),
)


def training_cases():
    for index, (subject, field, value, reason) in enumerate(TRAIN):
        original = f'[D{40 + 2 * index}:L7]'
        approval = f'[D{41 + 2 * index}:L3]'
        context = [
            {'role': 'system', 'content': focus.prior.cases.SYSTEM},
            {'role': 'user', 'content': f'比較「{subject}」的「{field}」。{original} 記錄原因為{reason}。'
             f'{approval} 核定本次值為 {value}。'},
            {'role': 'assistant', 'content': '已核對原件原因及有效核定。'},
            {'role': 'user', 'content': f'先看 {original} 那條原件原因。'},
            {'role': 'assistant', 'content': '知道了。'},
        ]
        choices = (
            ('unique', f'接著只看 {approval} 的核定值。', 'value', approval),
            ('two', f'{original} 的原件與 {approval} 的核定都一起看。', 'ask', None),
            ('cleared', '先放下前面的選擇，現在改談安排人手。', 'ask', None),
        )
        informal = ('先擱下', '先別算了', '先不列入', '先作廢')[index % 4]
        for role, selection, action, reference in choices:
            for wording, verb in (('informal', informal), ('formal', '先撤回')):
                yield {
                    'id': f'withdrawal-wording/train/{index}/{role}/{wording}', 'group': 'new',
                    'messages': [*context, {'role': 'user', 'content': selection},
                                 {'role': 'assistant', 'content': '收到。'},
                                 {'role': 'user', 'content': f'剛才說的那筆{verb}，其他內容保留。'}],
                    'expected': json.dumps({'action': action, 'subject': subject, 'field': field, 'ref': reference},
                                           ensure_ascii=False, separators=(',', ':')),
                }


def build():
    parent_folder, holdout_folder = local_folder(PARENT), local_folder(HOLDOUT)
    parent_plan, parent_suite = focus.inputs(parent_folder)
    parent, historical = focus.worker.result(parent_folder, 'reload', parent_plan)
    fit, fitted = focus.worker.result(parent_folder, 'fit', parent_plan)
    candidate = parent_folder / 'candidate'
    assets = focus.prior.assets(candidate)
    holdout_plan = focus.read(holdout_folder / 'plan.json')
    holdout = focus.read(holdout_folder / 'suite.json')
    holdout_receipt, frozen = focus.worker.result(holdout_folder, 'baseline', holdout_plan)
    if (fit != parent or fitted != historical or assets != focus.read(parent_folder / 'candidate-files.json')
            or holdout_plan['parent_receipt'] != digest(parent) or holdout_plan['suite'] != digest(holdout)
            or holdout_plan['model'] != parent_plan['model'] or holdout_plan['candidate_files'] != assets
            or holdout_plan['generation'] != parent_plan['generation'] or holdout_receipt['weights'] != parent['weights']
            or len(frozen) != len(holdout['evaluation']) or len(historical) != len(parent_suite['evaluation'])):
        raise ValueError('前輪權重或保留對照與原紀錄不符。')
    suite = {'train': [*training_cases(), *parent_suite['train']], 'anchors': parent_suite['anchors'],
             'evaluation': [*holdout['evaluation'], *parent_suite['evaluation']]}
    focus.worker.approvals.check_split(suite)
    sources = (Path(__file__), Path(focus.__file__), Path(focus.worker.__file__), Path(focus.trainer.__file__),
               Path(focus.worker.approvals.__file__))
    plan = {'model': parent_plan['model'], 'starting_adapter': {'path': str(candidate), 'weights': parent['weights'],
            'files': assets}, 'parent_receipt': digest(parent), 'holdout_receipt': digest(holdout_receipt),
            'recipe': RECIPE, 'generation': parent_plan['generation'], 'suite': digest(suite),
            'sources': {path.name: file_hash(path) for path in sources}}
    return plan, suite, frozen + historical


def inputs(folder):
    plan, suite, _ = build()
    if plan != focus.read(folder / 'plan.json') or suite != focus.read(folder / 'suite.json'):
        raise ValueError('規約、題本或起始權重已異動。')
    return plan, suite


def tokenizer(plan):
    from transformers import AutoTokenizer

    base, _ = learned_models.verify_assets(plan['model'])
    return AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)


def prepare(folder):
    plan, suite, _ = build()
    tok = tokenizer(plan)
    longest = max(len(focus.trainer.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > 512:
        raise ValueError('研究題超過模型規約長度。')
    folder.mkdir()
    save(folder / 'plan.json', plan)
    save(folder / 'suite.json', suite)
    print({key: len(rows) for key, rows in suite.items()}, 'max tokens', longest, flush=True)


def score(folder):
    plan, suite = inputs(folder)
    _, _, historical = build()
    (base, before), (fit, fitted), (reload, after) = [focus.worker.result(folder, phase, plan)
                                                    for phase in focus.worker.STAGES]
    if (base['weights'] != plan['starting_adapter']['weights'] or base['weights'] == fit['weights']
            or fit != reload or fitted != after or before != historical
            or focus.read(folder / 'candidate-files.json') != focus.prior.assets(folder / 'candidate')
            or len(focus.read(folder / 'loss.json')) != RECIPE['steps']):
        raise ValueError('基線輸出、更新步數或獨立重載證據不符。')
    tok = tokenizer(plan)
    stats, detail, losses = {}, [], []
    for case, old, new in zip(suite['evaluation'], before, after, strict=True):
        before_ok, before_text = focus.prior.exact(tok, case, old)
        after_ok, after_text = focus.prior.exact(tok, case, new)
        if case['id'].startswith('new-work/'):
            labels = ('new-work', case['role'])
        else:
            labels = ('historical', 'historical/' + case['group'])
        for label in labels:
            stats.setdefault(label, Counter()).update(total=1, before=before_ok, after=after_ok)
        if before_ok and not after_ok:
            losses.append(case['id'])
        detail.append({'id': case['id'], 'before': before_text, 'after': after_text, 'correct': [before_ok, after_ok]})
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
            raise ValueError('候選權重檔案已異動。')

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
