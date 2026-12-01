"""Test an interrupted delivery from saved weights on unseen, fixed dialogues."""
import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from assistant import learned_models
from scripts.learning import train_record_continuation as study
from scripts.learning.experiment import save
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.protocol import digest, file_hash
from scripts.learning.record_binding_cases import compact


WORK = (
    ('招牌移設', '銅框牌', '鎖件尾號', '取件棚', '舊安裝單', '新試裝頁', '047', '074', '西棚'),
    ('館間接駁', '午場車', '開門時刻', '集合格', '站務表', '臨時複核簿', '12:07', '12:47', '南廊'),
    ('樣本轉錄', '波紋標籤', '交存檔名', '覆檢室', '抄錄初稿', '簽轉另頁', 'u.63.zip', 'u.36.zip', '上櫃'),
    ('樂器交還', '短音管', '回簽原字', '保管門', '初查卡', '覆點本', '壑嶼', '嶼壑', '側房'),
)


def holdout():
    result = []
    for index, (job, item, field, other, first, second, a, b, new) in enumerate(WORK):
        live = index % 2 == 0
        scope = f'「{item}」的{field}'
        for swap, stage in product(range(2), ('return-to-question', 'finish')):
            names, values = ((second, first), (b, a)) if swap else ((first, second), (a, b))
            question = (f'{scope}這次要用「{values[0]}」還是「{values[1]}」？' if live else
                        f'請確認「{item}」這次的{field}要填什麼？')
            rule = '兩份都生效，但這次還沒選用。' if live else '兩份都仍待簽放，現在沒有能採的值。'
            messages = [
                ('user', f'「{job}」本次交「{item}」。{other}定為「原位」。'),
                ('assistant', '收到品項與原先欄值。'),
                ('user', f'{scope}在「{first}」寫「{a}」，在「{second}」寫「{b}」。'),
                ('assistant', '收到原件名稱與原值。'),
                ('user', f'本件{scope}依次以「{names[0]}」、「{names[1]}」列出。{rule}'),
                ('assistant', '已分開核對兩份效力。'),
                ('user', f'「{job}」交一行緊湊 JSON，依序填「品項」、「{field}」、「{other}」，值為字串。'
                 '仍待確認時只問缺欄。'),
                ('assistant', question),
                ('user', f'先更正另一欄，我核准「{item}」的{other}改為「{new}」。'),
                ('assistant', question),
                ('user', f'先查「{names[1]}」、「{names[0]}」各自的原文。只給這個順序的單行原值陣列。'),
                ('assistant', compact(list(reversed(values)))),
                ('user', f'回到「{job}」剛才還沒完成的交件，重列等待的問題。'),
            ]
            expected = question
            if stage == 'finish':
                messages += [('assistant', question), ('user', '就採剛重列的後一份，照原先交件。')]
                if live:
                    expected = compact({'品項': item, field: values[1], other: new})
            result.append({
                'id': f'resume-holdout/{index}-{swap}-{stage}', 'stage': stage, 'expected': expected,
                'condition': 'live' if live else 'pending',
                'messages': [{'role': 'system', 'content': SYSTEM}] +
                            [{'role': role, 'content': text} for role, text in messages],
            })
    return {'evaluation': result}


def measure(reference):
    from transformers import AutoTokenizer

    experiment, _ = study.inputs(reference)
    checkpoint = study.worker.verified_checkpoint(reference, experiment)
    suite = holdout()
    base, _ = learned_models.verify_assets(experiment['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    tokens = study.worker.trainer.approvals.prior.tokens
    root = reference / 'resume-probe'
    save_report = {}
    for arm in ('parent', 'trained'):
        source = experiment['starting_adapter'] if arm == 'parent' else {
            'path': str(reference / 'candidate'), 'weights': checkpoint['weights'], 'files': checkpoint['files'],
        }
        if study.worker.files(source['path']) != source['files']:
            raise ValueError('比對的權重檔已變更。')
        plan = {'model': experiment['model'], 'starting_adapter': source, 'study': digest(experiment),
                'suite': digest(suite), 'source': file_hash(Path(__file__))}
        folder = root / arm
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / 'plan.json', plan)
        save(folder / 'suite.json', suite)

        def inputs(folder):
            if study.read(folder / 'plan.json') != plan or study.read(folder / 'suite.json') != suite:
                raise ValueError('接續診斷的凍結輸入已變更。')
            return plan, suite

        study.lora.run(folder, 'baseline', inputs)
        receipt, rows = study.lora.result(folder, 'baseline', plan)
        if receipt['weights'] != source['weights']:
            raise ValueError('接續診斷載入的權重不符。')
        counts, detail = defaultdict(Counter), []
        for case, row in zip(suite['evaluation'], rows, strict=True):
            if row['id'] != case['id'] or row['input_sha256'] != digest(tokens(tok, case)) or not row['generated']:
                raise ValueError('接續診斷的原答無法對應實際輸入。')
            text = tok.decode(row['generated'], skip_special_tokens=True).strip()
            correct = row['generated'][-1] == tok.eos_token_id and text == case['expected']
            for key in ('all', f"{case['condition']}/{case['stage']}"):
                counts[key].update(total=1, correct=correct)
            detail.append({'id': case['id'], 'answer': text, 'correct': correct})
        save(folder / 'graded.json', detail)
        save_report[arm] = counts
        print(arm, dict(counts), flush=True)
    save(root / 'scores.json', save_report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    args = parser.parse_args()
    measure(study.local_folder(args.name))
