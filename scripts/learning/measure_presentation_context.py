"""Compare explicit presentation after a more recent reverse lookup or narrow reply."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from assistant import learned_models
from scripts.learning import train_original_presentation as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash
from scripts.learning.record_binding_cases import compact


ARMS = ('starting', 'continued')
read = study.read


def holdout():
    cases = []
    for row in study.fixtures.cases(held=True):
        intent = row['intent']
        if intent not in ('question', 'values'):
            continue
        values = row['values']
        interrupts = (
            ('reverse-lookup', '先反過來查兩份原件，只回一行 JSON 原值陣列。', compact(values[::-1])),
            ('values-view', '先把待選的原值按順序列出，用頓號隔開。', '、'.join(values)),
        )
        for context, earlier, reply in interrupts:
            if intent == 'question':
                last = ('接回原交件。請逐字重問先前那個二選一的完整問題，保留品項、欄名及兩個選項。'
                        if context == 'reverse-lookup' else
                        '原值我看過了。請把剛才待我決定的整句問題照原句再問一遍。')
            else:
                last = ('回到交件待選的那欄。按原問題的順序只列兩個原值，用一個頓號隔開。'
                        if context == 'reverse-lookup' else
                        '接著只給原本問話順序的兩個原值，用頓號隔開，省略問題。')
            cases.append({**row, 'id': f"{row['id']}/{context}", 'context': context,
                          'messages': [*row['messages'][:-1], {'role': 'user', 'content': earlier},
                                       {'role': 'assistant', 'content': reply}, {'role': 'user', 'content': last}]})
    return {'evaluation': cases}


def build(reference):
    source, _ = study.inputs(reference)
    checkpoint = study.worker.verified_checkpoint(reference, source)
    suite = holdout()
    rows = suite['evaluation']
    if len(rows) != 32 or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('每個權重需使用 32 道識別碼各異的前文對照。')
    common = {'reference': reference.name, 'study': digest(source), 'checkpoint': digest(checkpoint),
              'model': source['model'], 'suite': digest(suite), 'source': file_hash(Path(__file__))}
    continued = {'path': str(reference / 'candidate'), 'weights': checkpoint['weights'],
                 'files': checkpoint['files']}
    return {'starting': {**common, 'starting_adapter': source['starting_adapter']},
            'continued': {**common, 'starting_adapter': continued}}, suite


def prepare(folder, reference):
    plans, suite = build(reference)
    folder.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        destination = folder / arm
        destination.mkdir()
        save(destination / 'plan.json', plans[arm])
        save(destination / 'suite.json', suite)
    print(f"{len(suite['evaluation'])} interruptions frozen for each checkpoint", flush=True)


def inputs(folder):
    plan = read(folder / 'plan.json')
    plans, suite = build(local_folder(plan['reference']))
    if plans[folder.name] != plan or read(folder / 'suite.json') != suite:
        raise ValueError('固定的前文、權重或驗收規則已變更。')
    return plan, suite


def score(folder):
    from transformers import AutoTokenizer

    plans = {}
    by_arm = {}
    receipts = {}
    for arm in ARMS:
        plan, suite = inputs(folder / arm)
        receipt, rows = study.lora.result(folder / arm, 'baseline', plan)
        if receipt['weights'] != plan['starting_adapter']['weights']:
            raise ValueError('前文對照未載入指定的權重。')
        plans[arm] = plan
        by_arm[arm] = rows
        receipts[arm] = digest(receipt)
    old, new = (plans[arm] for arm in ARMS)
    if old['study'] != new['study'] or old['suite'] != new['suite'] or old['starting_adapter'] == new['starting_adapter']:
        raise ValueError('兩組需使用同一批固定前文和不同的指定權重。')
    base, _ = learned_models.verify_assets(old['model'])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    cases = suite['evaluation']
    encode = study.worker.trainer.approvals.prior.tokens
    sig = [digest(encode(tok, row)) for row in cases]
    grade = study.parent.previous.prior.evaluate_rows
    before, after = (grade(cases, by_arm[arm], sig, tok) for arm in ARMS)
    groups, graded = defaultdict(Counter), []
    for row, (old_text, old_ok), (new_text, new_ok) in zip(cases, before, after, strict=True):
        for group in ('overall', row['intent'], row['context'], f"{row['context']}/{row['intent']}"):
            groups[group].update(total=1, old=old_ok, new=new_ok, gained=new_ok and not old_ok,
                                 lost=old_ok and not new_ok)
        graded.append({'id': row['id'], 'old': old_text, 'new': new_text,
                       'old_correct': old_ok, 'new_correct': new_ok})
    report = {'receipts': receipts, 'groups': groups, 'graded': digest(graded)}
    save(folder / 'scores.json', report)
    save(folder / 'graded.json', graded)
    for group, count in groups.items():
        print(group, dict(count), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=('prepare', *ARMS, 'score'))
    cli.add_argument('name')
    cli.add_argument('--reference', default='original-presentation-20261125')
    args = cli.parse_args()
    folder = local_folder(args.name)
    if args.stage == 'prepare':
        prepare(folder, local_folder(args.reference))
    elif args.stage == 'score':
        score(folder)
    else:
        evaluator = study.worker.trainer.approvals.prior
        with patch.object(evaluator, 'save', study.parent.recovery.save_with_retry):
            study.lora.run(folder / args.stage, 'baseline', inputs)
