"""Resume a durable ordinal-study evaluation after input or a Windows sharing failure."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

from scripts.learning import resume_retention_evaluation as recovery, train_ordinal_intent as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


RETRY_DELAYS = (0.03, 0.08, 0.16, 0.32, 0.64)
REPORT_PATH = 'full-scores.json'


def save_with_retry(path, value):
    for delay in RETRY_DELAYS:
        try:
            save(path, value)
            break
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    else:
        save(path, value)
    if path.name.endswith('-tail-answers.json') and len(value) % 100 == 0:
        print(f'Saved {len(value)} answers in the resumed segment', flush=True)


def share_failure(receipt, output, plan):
    temporary = output.with_suffix(output.suffix + '.tmp')
    target = f'{str(temporary)!r} -> {str(output)!r}'
    message = receipt.get('error', '')
    return (receipt.get('status') == 'interrupted' and receipt.get('plan_sha256') == digest(plan)
            and receipt.get('error_type') == 'PermissionError'
            and isinstance(message, str)
            and message.startswith(('[WinError 5]', '[WinError 32]', '[WinError 33]'))
            and message.endswith(target))


def interrupted_prefix(folder, plan, suite, attempt):
    stage = f'reload-{attempt}'
    path = folder / f'{stage}.json'
    output = folder / f'{stage}-answers.json'
    receipt = study.read(path)
    if receipt.get('error_type') == 'Stopped':
        return recovery_prefix(folder, plan, suite, attempt)
    if not share_failure(receipt, output, plan):
        # Later recovery attempts persist each row in a separate tail file.
        tail = folder / f'{stage}-tail-answers.json'
        if not share_failure(receipt, tail, plan):
            raise ValueError('中止原因不符，需核對原先的驗收程序。')
    rows = study.read(output)
    if not 0 < len(rows) <= len(suite['evaluation']):
        raise ValueError('存檔中止的驗收缺少完整的已存答案。')
    proof = {
        'source_attempt': attempt, 'study': digest(plan),
        'checkpoint': digest(study.worker.verified_checkpoint(folder, plan)),
        'source_receipt': file_hash(path), 'source_answers': digest(rows),
        'completed': len(rows), 'recheck': min(recovery.OVERLAP, len(rows)),
        'runner': file_hash(Path(__file__)),
    }
    return rows, proof


recovery_prefix = recovery.interrupted_prefix


def run(folder, source_attempt, attempt, *, verify_only=False):
    if source_attempt < 2 or attempt <= source_attempt:
        raise ValueError('完整驗收的接續編號不符。')
    if not study.score(folder)['advance']:
        raise ValueError('候選未通過早期驗收。')
    with (patch.object(recovery, 'study', study),
          patch.object(recovery, 'interrupted_prefix', interrupted_prefix),
          patch.object(recovery.evaluator, 'save', save_with_retry)):
        if not verify_only:
            recovery.resume(folder, source_attempt, attempt)
        checked = recovery.verify_recovery(folder, attempt)
    original = study.lora.result

    def recovered_result(dest, phase, plan):
        return original(dest, f'reload-{attempt}' if phase == 'reload-2' else phase, plan)

    with patch.object(study.lora, 'result', recovered_result):
        report = study.score(folder, full=True)
    save(folder / 'full-recovery.json', {**checked, 'attempt': attempt, 'report': digest(report)})
    print('Verified recovered full report', checked, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('name')
    cli.add_argument('--from-attempt', type=int, choices=range(2, 9), default=2)
    cli.add_argument('--attempt', type=int, choices=range(3, 10), default=3)
    cli.add_argument('--verify-only', action='store_true')
    args = cli.parse_args()
    run(local_folder(args.name), args.from_attempt, args.attempt, verify_only=args.verify_only)
