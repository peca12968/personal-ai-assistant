"""Compare withdrawal targets under identical wording while retaining prior skills."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import cause_intent_cases as cases, train_cause_intent as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


REFERENCE = 'cause-intent-20261125'
RECIPE = {**prior.RECIPE, 'steps': 128, 'rate': 0.00005, 'kl': 3.5, 'personal_ce': 0.9}
worker, read, trainer = prior.worker, prior.read, prior.prior
FIT_SCENES = (
    ('稜鏡架', '量測碼', 'R-34', '固定座換位', '重做基準校正', '套件併箱'),
    ('編竹籃', '回收號', 'B-25', '雨罩破損', '加裝束帶', '更換收貨點'),
    ('凍乾罐', '批樣碼', 'L-67', '溫度紀錄補登', '調整乾燥時段', '檢體重分'),
    ('描圖盒', '調撥碼', 'M-53', '護角脫落', '補裝護角', '登記順序調整'),
    ('琺瑯盤', '檢驗號', 'P-42', '盤角掉釉', '加覆保護層', '改由另一櫃收件'),
    ('摺紙板', '上架碼', 'Z-19', '紙盒受潮', '改用密封盒', '更換層架'),
    ('壓花冊', '庫位號', 'A-25', '固定夾重排', '交換典藏區', '入櫃時間改動'),
    ('黑鉛筒', '配貨碼', 'K-72', '箱標重印', '調整配貨方向', '改走側門'),
)
NEW_SCENES = (
    ('潮位桿', '讀值號', 'C-86', '架腳調整', '換裝刻度片', '加設觀測點'),
    ('礫樣袋', '樣袋碼', 'S-17', '濕度讀值偏高', '改裝防潮袋', '抽樣車改線'),
    ('冰槽蓋', '登記碼', 'H-29', '邊扣磨損', '更換扣片', '寄存位置重排'),
    ('扁木梳', '包裝號', 'F-34', '防撞包材換批', '加做封箱抽查', '分裝手續調整'),
)
ROLES = {'edited-line': 'source', 'independent-line': 'source', 'edit-note': 'edit',
         'approval': 'value', 'unspecified': 'ask'}


def matched(held):
    scenes = NEW_SCENES if held else FIT_SCENES
    split, phrase = ('new', '先把{ref} 那一項擱下，其餘照原樣。') if held else (
        'train', '把{ref} 那筆從定稿撤掉，其他依原本的紀錄。')
    for n, (subject, field, value, original, amendment, other) in enumerate(scenes):
        edited, plain, approved = (f'[D{20 + 3 * n + shift}:L{line}]' for shift, line in ((0, 5), (1, 3), (2, 1)))
        note = f'[更正#{89 + 2 * n}]'
        statements = [f'{edited} 原文說原因是{original}。', f'{plain} 另一份原件的原因是{other}。']
        if n % 2:
            statements.reverse()
        context = [{'role': 'system', 'content': cases.SYSTEM}, {'role': 'user', 'content': '\n'.join([
            f'有關「{subject}」的「{field}」，{approved} 是核定值 {value}。',
            *statements, f'{note} 使用者更正 {edited} 的原因為{amendment}。',
            f'[更正#{90 + 2 * n}] 是其他物件的同名欄位備註。'
        ])}, {'role': 'assistant', 'content': f'已列完「{subject}」的有效紀錄及原件。'}]
        for (role, action), ref in zip(ROLES.items(), (edited, plain, note, approved, None), strict=True):
            request = phrase.format(ref=ref or '剛剛說的').replace('的 那', '的那')
            result = {'action': action, 'subject': subject, 'field': field, 'ref': ref}
            yield {'id': f'cause-target/{split}/{n}/{role}', 'group': split, 'action': action,
                   'role': role, 'scene': subject, 'messages': [*context, {'role': 'user', 'content': request}],
                   'expected': json.dumps(result, ensure_ascii=False, separators=(',', ':'))}


def preference_practice():
    for n, (activity, saved, suggested) in enumerate((
        ('補貨核對', '逐項勾核', '只看總數'), ('裝箱檢查', '由底往上看', '打亂檢查順序'),
        ('展場交接', '先核對門禁', '先搬展示櫃'), ('單號查重', '先查近期日期', '只掃最早一週'),
        ('燈管遞交', '先拍清楚接頭', '先拆外包裝'), ('料架整理', '每層留空位', '排緊最上層'),
    )):
        for updated in (False, True):
            final_note = f'後來已正式改為「{suggested}」。' if updated else f'有人提議改成「{suggested}」，仍未核准。'
            yield {'id': f'preference-practice/{n}/{updated}', 'messages': [
                {'role': 'system', 'content': '你是本機助理，依已確認的偏好完成工作。僅回覆這次採用的原話。'},
                {'role': 'user', 'content': f'我已確認{activity}要「{saved}」。{final_note}這次{activity}照定案做。'},
            ], 'expected': suggested if updated else saved}


def assets(folder):
    return {name: file_hash(folder / name) for name in prior.ASSETS}


def build():
    base = local_folder(REFERENCE)
    plan, old = prior.inputs(base)
    checkpoint, rows = worker.result(base, 'reload', plan)
    fit, fitted = worker.result(base, 'fit', plan)
    baseline, original = worker.result(base, 'baseline', plan)
    candidate = base / 'candidate'
    if (rows != fitted or checkpoint['weights'] != fit['weights']
            or checkpoint['weights'] == baseline['weights'] or assets(candidate) != read(base / 'candidate-files.json')):
        raise ValueError('上輪權重、原答或獨立重載證據不同。')
    retained = [row for row in old['evaluation'] if row['group'] != 'new']
    replay = [row for row in old['train'] if row['action'] in ('value', 'ask')][::2]
    suite = {'train': [*matched(False), *replay, *preference_practice()], 'anchors': old['anchors'],
             'evaluation': [*matched(True), *old['evaluation']]}
    worker.approvals.check_split(suite)
    if ({row['scene'] for row in matched(False)} & {row['scene'] for row in matched(True)}
            or {row['role'] for row in matched(True)} != ROLES.keys() or len(retained) != 30):
        raise ValueError('同詞對照或保留題不完整。')
    paths = (Path(__file__), *(Path(module.__file__) for module in (prior, worker, worker.approvals, trainer)))
    spec = {'model': plan['model'], 'starting_adapter': {'path': str(candidate), 'weights': checkpoint['weights'],
            'files': assets(candidate)}, 'reference': digest(plan), 'previous_reload': digest(checkpoint),
            'original': digest(original), 'recipe': RECIPE, 'generation': prior.GENERATION, 'suite': digest(suite),
            'sources': {part.name: file_hash(part) for part in paths}}
    return spec, suite, rows, original


def inputs(folder):
    spec, suite, _, _ = build()
    if spec != read(folder / 'plan.json') or suite != read(folder / 'suite.json'):
        raise ValueError('凍結規約、保留題或起始權重已改變。')
    return spec, suite


def prepare(folder):
    from transformers import AutoTokenizer

    spec, suite, _, _ = build()
    base, _ = learned_models.verify_assets(spec['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    longest = max(len(trainer.tokens(tok, row)) + len(tok.encode(row['expected'], add_special_tokens=False)) + 1
                  for rows in suite.values() for row in rows)
    if longest > 512:
        raise ValueError(f'教材含答案最長為 {longest} 詞元，超過上限。')
    folder.mkdir()
    save(folder / 'plan.json', spec)
    save(folder / 'suite.json', suite)
    print({key: len(rows) for key, rows in suite.items()}, 'max tokens', longest, flush=True)


def exact(tok, case, output):
    ids = output['generated']
    if (not ids or output['id'] != case['id'] or output['input_sha256'] != digest(trainer.tokens(tok, case))):
        raise ValueError('原答無法對應凍結題目。')
    text = tok.decode(ids, skip_special_tokens=True).strip()
    return ids[-1] == tok.eos_token_id and prior.grade(case, text)['complete'], text


def score(folder):
    from transformers import AutoTokenizer

    spec, suite = inputs(folder)
    _, _, old, origin = build()
    (base_checkpoint, before), (fit, fitted), (reloaded, after) = [
        worker.result(folder, name, spec) for name in worker.STAGES]
    if (base_checkpoint['weights'] != spec['starting_adapter']['weights']
            or fit['weights'] == base_checkpoint['weights'] or fit != reloaded or fitted != after
            or read(folder / 'candidate-files.json') != assets(folder / 'candidate')
            or len(read(folder / 'loss.json')) != RECIPE['steps'] or before[-len(old):] != old):
        raise ValueError('參數更新、原有驗收或重載輸出不符。')
    base, _ = learned_models.verify_assets(spec['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    groups, pairs, details = defaultdict(Counter), defaultdict(list), []
    original = {row['id']: row for row in origin}
    older_losses = []
    for case, first, last in zip(suite['evaluation'], before, after, strict=True):
        old_ok, old_raw = exact(tok, case, first)
        new_ok, new_raw = exact(tok, case, last)
        if 'role' in case:
            labels = ('matched', 'matched/' + case['role'])
            pairs[case['scene']].append((old_ok, new_ok))
        elif case['group'] == 'new':
            labels = ('previous', 'previous/' + case['action'])
        else:
            older_ok, _ = exact(tok, case, original[case['id']])
            if older_ok and not new_ok:
                older_losses.append(case['id'])
            labels = ('retained', 'retained/profile' if '/profile/' in case['id'] else 'retained/other')
        for label in labels:
            groups[label].update(total=1, before=old_ok, after=new_ok, lost=old_ok and not new_ok)
        details.append({'id': case['id'], 'before': old_raw, 'after': new_raw, 'correct': [old_ok, new_ok]})
    paired = {'total': len(pairs), 'before': sum(all(v[0] for v in row) for row in pairs.values()),
              'after': sum(all(v[1] for v in row) for row in pairs.values())}
    gates = {'roles': all(groups['matched/' + role]['after'] == len(NEW_SCENES) for role in ROLES),
             'previous': groups['previous']['lost'] == 0,
             'retention': not older_losses and groups['retained']['lost'] == 0}
    save(folder / 'graded.json', details)
    save(folder / 'scores.json', {'groups': groups, 'pairs': paired, 'gates': gates, 'older_losses': older_losses})
    for label, counts in groups.items():
        print(label, dict(counts), flush=True)
    print('paired', paired, 'gates', gates, 'original preference losses', older_losses, flush=True)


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
        if args.stage == 'reload' and read(folder / 'candidate-files.json') != assets(folder / 'candidate'):
            raise ValueError('候選權重自保存後已有變動。')

        def evaluate(*params):
            with patch.object(trainer, 'RECIPE', prior.GENERATION):
                return prior.evaluate(*params)

        with (patch.object(worker.approvals, 'RECIPE', RECIPE), patch.object(trainer, 'evaluate', evaluate)):
            worker.run(folder, args.stage, inputs)
        if args.stage == 'fit':
            save(folder / 'candidate-files.json', assets(folder / 'candidate'))


if __name__ == '__main__':
    main()
