from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assistant.learning_batches import Stopped
from scripts.learning import resume_retention_evaluation as recovery
from scripts.learning.experiment import save
from scripts.learning.protocol import digest


class RetentionEvaluationResumeTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.root = Path(folder)
        self.plan = {'recipe': {}}
        self.checkpoint = {'weights': 'fixture-weights'}
        self.cases = [{'id': f'case-{i}', 'tokens': [i, 3]} for i in range(16)]
        self.rows = [{'id': case['id'], 'input_sha256': digest(case['tokens']), 'generated': [4, 5]}
                     for case in self.cases]
        self.prefix = self.rows[:12]
        self.suite = {'evaluation': self.cases}
        self.error = {'status': 'interrupted', 'plan_sha256': digest(self.plan),
                      'error_type': 'Stopped', 'error': 'input_resumed'}
        save(self.root / 'reload-1.json', self.error)
        save(self.root / 'reload-1-answers.json', self.prefix)
        self.enterContext(patch.object(recovery.study, 'inputs', return_value=(self.plan, self.suite)))
        self.enterContext(patch.object(recovery.study.worker, 'verified_checkpoint', return_value=self.checkpoint))
        self.enterContext(patch.object(recovery.evaluator, 'tokens', side_effect=lambda tok, case: case['tokens']))
        self.enterContext(patch.object(recovery.study.worker, 'run', side_effect=self._run_stage))

    def _run_stage(self, folder, kind, inputs, *, attempt):
        self.assertEqual(kind, 'reload')
        phase = f'reload-{attempt}'
        plan, suite = inputs(folder)
        try:
            result = recovery.evaluator.evaluate(None, None, suite, folder, phase, {})
        except Stopped:
            save(folder / f'{phase}.json', self.error)
            raise
        inputs(folder)
        save(folder / f'{phase}.json', {'status': 'complete', 'plan_sha256': digest(plan),
                                       'checkpoint': digest(self.checkpoint), 'weights': self.checkpoint['weights'],
                                       'answers_sha256': digest(result)})

    def test_completed_recovery_keeps_original_and_rejects_changed_resume_evidence(self):
        with patch.object(recovery.evaluator, 'evaluate', return_value=self.rows[4:]) as model:
            save(self.root / 'reload-2-tail-answers.json', self.rows[4:])
            recovery.resume(self.root, 1, 2)
        self.assertEqual(model.call_args.args[2]['evaluation'], self.cases[4:])
        self.assertEqual(recovery.verify_recovery(self.root, 2), {'preserved': 12, 'overlap': 8, 'new': 4})
        self.assertEqual(recovery.study.read(self.root / 'reload-1-answers.json'), self.prefix)
        save(self.root / 'reload-2-tail-answers.json', self.rows[4:-1])
        with self.assertRaisesRegex(ValueError, '接續回答不符'):
            recovery.verify_recovery(self.root, 2)

    def test_input_mismatch_stops_before_generation(self):
        save(self.root / 'reload-1-answers.json', [*self.prefix[:-1], self.rows[12]])
        with patch.object(recovery.evaluator, 'evaluate') as model:
            with self.assertRaisesRegex(ValueError, '凍結輸入不符'):
                recovery.resume(self.root, 1, 2)
        model.assert_not_called()
        self.assertFalse((self.root / 'reload-2-answers.json').exists())

    def test_second_interruption_keeps_only_verified_additional_answers(self):
        def stop_with_answers(model, tok, suite, folder, stage, admitted):
            self.assertEqual(suite['evaluation'], self.cases[4:])
            save(folder / f'{stage}-answers.json', self.rows[4:14])
            raise Stopped('input_resumed')

        with patch.object(recovery.evaluator, 'evaluate', side_effect=stop_with_answers):
            with self.assertRaises(Stopped):
                recovery.resume(self.root, 1, 2)
        before, proof = recovery.interrupted_prefix(self.root, self.plan, self.suite, 2)
        self.assertEqual(before, self.rows[:14])
        self.assertEqual(proof['completed'], 14)
        self.assertEqual(recovery.study.read(self.root / 'reload-1-answers.json'), self.prefix)

    def test_changed_boundary_is_never_used_in_combined_output(self):
        altered_tail = [{**self.rows[4], 'generated': [6]}, *self.rows[5:]]
        with patch.object(recovery.evaluator, 'evaluate', return_value=altered_tail):
            with self.assertRaisesRegex(ValueError, '交界回答'):
                recovery.resume(self.root, 1, 2)
        self.assertFalse((self.root / 'reload-2-answers.json').exists())
