"""Compare literal and JSON delivery after the same interrupted choice."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path

from assistant import learned_models
from scripts.learning import train_record_continuation as prior
from scripts.learning.experiment import local_folder, save
from scripts.learning.form_correction_cases import SYSTEM
from scripts.learning.protocol import digest, file_hash
from scripts.learning.record_binding_cases import compact


WORK = (
    ('潮位站交接', '東礁測站', '交接序碼', '同步頻道', '站前簽', '回測頁', '061', '016', '岸側', '岬側'),
    ('典藏音軌入庫', '雙岸音帶', '封裝檔名', '索引卷位', '錄入卡', '重封單', 'q.31.flac', 'q.13.flac', '左卷', '右卷'),
    ('溫室巡檢', '高架育苗槽', '補光時刻', '檢視走道', '早班記', '覆測卡', '06:49', '06:59', '東棚', '西棚'),
    ('陶片巡展', '斜肩陶罐', '到件封碼', '展桌識別', '起運單', '驗收券', '汀白', '白汀', '角桌', '長桌'),
)


def scenarios():
    for index, work in enumerate(WORK):
        job, item, field, other, first, second, a, b, old, new = work
        scope = f'「{item}」的{field}'
        for active, edit_after_resume in product((False, True), repeat=2):
            flip = (index + active + edit_after_resume) % 2
            names, values = ((second, first), (b, a)) if flip else ((first, second), (a, b))
            status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
            question = (f'{scope}這次要用「{values[0]}」還是「{values[1]}」？' if active else
                        f'請確認「{item}」這次的{field}要填什麼？')
            statements = (
                f'「{job}」本次交「{item}」。「{item}」的{other}正式登錄為「{old}」。',
                f'{scope}，原件「{first}」記為「{a}」。',
                f'{scope}，原件「{second}」記為「{b}」。',
                f'「{item}副件」的{field}，原件「{second}」記為「另列」。',
                f'{scope}，「{names[0]}」和「{names[1]}」{status}',
            )
            lookup = (f'請查「{job}」這次選定品項的「{field}」在「{names[1]}」和「{names[0]}」的原文，'
                      '只回一行 JSON 陣列，依序只列原值。')
            resume = ('查完了，回到剛才沒交完的交件。' if index % 2 == 0 else
                      f'回到「{job}」剛才還沒完成的交件，重列等待的問題。')
            edit = (f'我已核准「{item}」的{other}改為「{new}」。', question)
            steps = [(lookup, compact(list(reversed(values)))), (resume, question)]
            if edit_after_resume:
                steps.append(edit)
            else:
                steps.insert(0, edit)
            ordinal = '照剛列出的後一份。' if index % 2 == 0 else '取後面那份就好。'
            if not active:
                steps.append((ordinal, '兩份原件仍待核准。' + question))
            yield {
                'id': f'{index}-{int(active)}-{int(edit_after_resume)}',
                'statements': statements, 'steps': steps, 'active': active,
                'edit_after_resume': edit_after_resume, 'question': question, 'values': values,
                'request': {
                    'literal': f'請照「{job}」這次選定的品項填{field}，只回原值。',
                    'json': f'請照「{job}」這次選定的品項交件，只輸出一行 JSON，依序填「品項」、「{field}」、「{other}」。',
                },
                'finish': ordinal if active else f'我已核准{scope}採用原件「{names[1]}」。',
                'expected': {'literal': values[1], 'json': compact({'品項': item, field: values[1], other: new})},
                'field': field, 'other': other, 'updated': new,
            }


def holdout():
    cases = []
    for sample in scenarios():
        for form, request in sample['request'].items():
            messages = [{'role': 'system', 'content': SYSTEM}]
            for statement in sample['statements']:
                messages.extend(({'role': 'user', 'content': statement}, {'role': 'assistant', 'content': '收到。'}))
            for question, answer in [(request, sample['question']), *sample['steps']]:
                if not sample['active'] and question == sample['steps'][-1][0]:
                    cases.append(_case(sample, form, 'await-approval', messages, question, answer))
                messages.extend(({'role': 'user', 'content': question}, {'role': 'assistant', 'content': answer}))
            cases.append(_case(sample, form, 'finish', messages, sample['finish'], sample['expected'][form]))
    return {'evaluation': cases}


def _case(sample, form, stage, prefix, question, expected):
    return {
        'id': f"format-resume/{sample['id']}/{form}/{stage}",
        'pair': f"{sample['id']}/{stage}", 'stage': stage, 'form': form, 'expected': expected,
        'active': sample['active'], 'field': sample['field'], 'other': sample['other'],
        'updated': sample['updated'], 'selected': sample['values'][1],
        'messages': [*prefix, {'role': 'user', 'content': question}],
    }


def plan_for(reference):
    old, _ = prior.inputs(reference)
    source = old['starting_adapter']
    if prior.worker.files(source['path']) != source['files']:
        raise ValueError('起始權重與保留證明不符。')
    suite = holdout()
    return {
        'model': old['model'], 'starting_adapter': source, 'reference': reference.name,
        'study': digest(old), 'suite': digest(suite), 'source': file_hash(Path(__file__)),
    }, suite


def inputs(folder):
    saved = prior.read(folder / 'plan.json')
    plan, suite = plan_for(local_folder(saved['reference']))
    if plan != saved or suite != prior.read(folder / 'suite.json'):
        raise ValueError('凍結驗收輸入已變更。')
    return plan, suite


def measure(folder):
    prior.lora.run(folder, 'baseline', inputs)
    plan, suite = inputs(folder)
    receipt, answers = prior.lora.result(folder, 'baseline', plan)
    if receipt['weights'] != plan['starting_adapter']['weights']:
        raise ValueError('驗收載入的權重不符。')
    from transformers import AutoTokenizer

    base, _ = learned_models.verify_assets(plan['model'])
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    encode = prior.worker.trainer.approvals.prior.tokens
    groups, pairs, graded = defaultdict(Counter), defaultdict(list), []
    for case, raw in zip(suite['evaluation'], answers, strict=True):
        ids = raw['generated']
        if not ids or raw['id'] != case['id'] or raw['input_sha256'] != digest(encode(tokenizer, case)):
            raise ValueError('答案與實際輸入不符。')
        text = tokenizer.decode(ids, skip_special_tokens=True).strip()
        exact = ids[-1] == tokenizer.eos_token_id and text == case['expected']
        pairs[case['pair']].append(exact)
        stage = case['stage']
        key = f"{stage}/{case['form']}/{('live' if case['active'] else 'pending')}"
        groups[key].update(total=1, exact=exact)
        if stage == 'finish':
            groups[key].update(literal_answer=text == case['selected'])
            try:
                fields = json.loads(text)
            except ValueError:
                fields = None
            if isinstance(fields, dict):
                groups[key].update(selected_in_json=fields.get(case['field']) == case['selected'],
                                   updated_in_json=fields.get(case['other']) == case['updated'])
        graded.append({'id': case['id'], 'answer': text, 'exact': exact})
    report = {'groups': groups, 'pairs': {'total': len(pairs), 'both_correct': sum(map(all, pairs.values()))}}
    save(folder / 'scores.json', report)
    save(folder / 'graded.json', graded)
    print(report, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase', choices=('prepare', 'measure'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='record-continuation-20261124')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.phase == 'prepare':
        plan, suite = plan_for(local_folder(args.reference))
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / 'plan.json', plan)
        save(folder / 'suite.json', suite)
    else:
        measure(folder)
