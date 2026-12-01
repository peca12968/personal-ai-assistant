"""Continue a stopped retention evaluation from a verified output prefix."""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts.learning import train_record_retention_balance as study
from scripts.learning.experiment import save
from scripts.learning.protocol import digest, file_hash


OVERLAP = 8
evaluator = study.worker.trainer.approvals.prior


def interrupted_prefix(folder, plan, suite, attempt):
    phase = f'reload-{attempt}'
    receipt = folder / f'{phase}.json'
    expected = {'status': 'interrupted', 'plan_sha256': digest(plan),
                'error_type': 'Stopped', 'error': 'input_resumed'}
    if study.read(receipt) != expected:
        raise ValueError('只能接續因使用者恢復操作而中止的驗收。')
    answers = folder / f'{phase}-answers.json'
    rows = study.read(answers)
    if not 0 < len(rows) <= len(suite['evaluation']):
        raise ValueError('中止的驗收缺少可核對的答案前綴。')
    proof = {'source_attempt': attempt, 'study': expected['plan_sha256'],
             'checkpoint': digest(study.worker.verified_checkpoint(folder, plan)),
             'source_receipt': file_hash(receipt), 'source_answers': digest(rows),
             'completed': len(rows), 'recheck': min(OVERLAP, len(rows)),
             'runner': file_hash(Path(__file__))}
    return rows, proof


def verify_inputs(tokenizer, cases, rows):
    for case, row in zip(cases, rows, strict=True):
        if (row['id'] != case['id'] or row['input_sha256'] != digest(evaluator.tokens(tokenizer, case))
                or not row['generated'] or any(type(token) is not int or token < 0 for token in row['generated'])):
            raise ValueError('已保存的原答與凍結輸入不符。')


def join(prefix, tail, overlap):
    if len(tail) < overlap or tail[:overlap] != prefix[-overlap:]:
        raise ValueError('重新載入的交界回答與中止前不符。')
    return prefix + tail[overlap:]


def verify_recovery(folder, attempt):
    plan, suite = study.inputs(folder)
    phase = f'reload-{attempt}'
    proof = study.read(folder / f'{phase}-recovery.json')
    source_attempt = proof['source_attempt']
    if type(source_attempt) is not int or not 1 <= source_attempt < attempt:
        raise ValueError('接續規約所指的中止編號不符。')
    prefix, rebuilt = interrupted_prefix(folder, plan, suite, source_attempt)
    receipt, rows = study.lora.result(folder, phase, plan)
    tail = study.read(folder / f'{phase}-tail-answers.json')
    checkpoint = study.worker.verified_checkpoint(folder, plan)
    if (proof != rebuilt or receipt['checkpoint'] != proof['checkpoint']
            or receipt['weights'] != checkpoint['weights'] or len(rows) != len(suite['evaluation'])
            or rows != join(prefix, tail, proof['recheck'])):
        raise ValueError('完整驗收與保留的中止、重新載入和接續回答不符。')
    return {'preserved': len(prefix), 'overlap': proof['recheck'], 'new': len(rows) - len(prefix)}


def resume(folder, source_attempt, attempt):
    if source_attempt >= attempt:
        raise ValueError('新驗收編號需晚於中止的編號。')
    plan, suite = study.inputs(folder)
    prefix, proof = interrupted_prefix(folder, plan, suite, source_attempt)
    stage = f'reload-{attempt}'
    receipt = folder / f'{stage}-recovery.json'
    if not receipt.exists():
        save(receipt, proof)
    start = len(prefix) - proof['recheck']
    original = evaluator.evaluate

    def inputs(folder):
        plan, suite = study.inputs(folder)
        if study.read(receipt) != proof or interrupted_prefix(folder, plan, suite, source_attempt) != (prefix, proof):
            raise ValueError('凍結的中止紀錄或接續規約有變動。')
        return plan, suite

    def evaluate(model, tokenizer, suite, folder, phase, admitted):
        cases = suite['evaluation']
        verify_inputs(tokenizer, cases[:len(prefix)], prefix)
        tail_cases = cases[start:]
        partial = folder / f'{phase}-tail-answers.json'
        output = folder / f'{phase}-answers.json'
        try:
            fresh = original(model, tokenizer, {**suite, 'evaluation': tail_cases}, folder, phase + '-tail', admitted)
        except BaseException:
            if partial.is_file():
                fresh = study.read(partial)
                if len(fresh) >= proof['recheck']:
                    verify_inputs(tokenizer, tail_cases[:len(fresh)], fresh)
                    save(output, join(prefix, fresh, proof['recheck']))
            raise
        verify_inputs(tokenizer, tail_cases, fresh)
        rows = join(prefix, fresh, proof['recheck'])
        save(output, rows)
        return rows

    with patch.object(evaluator, 'evaluate', evaluate):
        study.worker.run(folder, 'reload', inputs, attempt=attempt)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name')
    cli.add_argument('--from-attempt', type=int, choices=range(1, 9), default=1)
    cli.add_argument('--attempt', type=int, choices=range(2, 10), default=2)
    cli.add_argument('--verify', action='store_true', help='verify an already completed recovery without starting CUDA')
    args = cli.parse_args()
    folder = study.local_folder(args.name)
    if not args.verify:
        resume(folder, args.from_attempt, args.attempt)
    print(verify_recovery(folder, args.attempt), flush=True)
