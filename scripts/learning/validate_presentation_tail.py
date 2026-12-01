"""Run the retention tail after a ceiling-limited early presentation test."""
import argparse
from pathlib import Path
from unittest.mock import patch

from scripts.learning import measure_presentation_context as probe
from scripts.learning import train_original_presentation as study
from scripts.learning.experiment import local_folder, save
from scripts.learning.protocol import digest, file_hash


def admission(folder, probe_folder):
    plan, _ = study.inputs(folder)
    checkpoint = study.worker.verified_checkpoint(folder, plan)
    initial = study.score(folder)
    checks = initial['rules']
    ceiling = all(initial['groups'][f'fresh/{intent}']['old'] ==
                  initial['groups'][f'fresh/{intent}']['new'] ==
                  initial['groups'][f'fresh/{intent}']['total'] for intent in ('question', 'values'))
    unchanged = initial['groups']['overall']['lost'] == 0
    improvement = initial['groups']['overall']['gained'] > 0
    if (not ceiling or not unchanged or not improvement or checks['improves_explicit_presentation']
            or not all(value for key, value in checks.items() if key != 'improves_explicit_presentation')):
        raise ValueError('早期對照需證明明確格式起點滿分、逐題保持及其他題有改善。')

    report = probe.read(probe_folder / 'scores.json')
    if report['graded'] != digest(probe.read(probe_folder / 'graded.json')):
        raise ValueError('前文對照逐題結果已變更。')
    for arm in probe.ARMS:
        root = probe_folder / arm
        spec, suite = probe.inputs(root)
        receipt, raw = study.lora.result(root, 'baseline', spec)
        expected = plan['starting_adapter']['weights'] if arm == 'starting' else checkpoint['weights']
        if (spec['study'] != digest(plan) or spec['checkpoint'] != digest(checkpoint)
                or receipt['weights'] != expected or report['receipts'][arm] != digest(receipt)
                or [row['id'] for row in raw] != [row['id'] for row in suite['evaluation']]):
            raise ValueError('前文對照與本輪試驗的權重或輸入不符。')
    if report['groups']['overall']['lost']:
        raise ValueError('前文對照有已答對的題目退步。')

    return {'study': digest(plan), 'checkpoint': digest(checkpoint), 'early': digest(initial),
            'context': digest(report), 'policy': file_hash(Path(__file__))}


def run(folder, probe_folder):
    proof = admission(folder, probe_folder)
    save(folder / 'tail-admission.json', proof)

    def report_progress(path, value):
        study.parent.recovery.save_with_retry(path, value)
        if path.name == 'reload-2-answers.json' and len(value) % 100 == 0:
            print(f'Saved {len(value)} retention tail answers', flush=True)

    evaluator = study.worker.trainer.approvals.prior
    with patch.object(evaluator, 'save', report_progress):
        study.worker.run(folder, 'reload', lambda dest: study.inputs(dest, 'tail'), attempt=2)
    report = study.score(folder, full=True)
    if report['checkpoint'] != proof['checkpoint']:
        raise ValueError('完整驗收候選與准予補驗的權重不符。')
    save(folder / 'tail-report.json', {**proof, 'full': digest(report)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study')
    parser.add_argument('context')
    args = parser.parse_args()
    run(local_folder(args.study), local_folder(args.context))
