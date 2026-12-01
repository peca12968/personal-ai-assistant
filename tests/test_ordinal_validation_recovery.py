from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.learning import resume_ordinal_validation as recovery
from scripts.learning.protocol import digest


class OrdinalValidationRecoveryTests(unittest.TestCase):
    def test_recovery_checks_the_exact_atomic_answer_replacement(self):
        output = Path('F:/Projects/example/reload-2-answers.json')
        temporary = output.with_suffix('.json.tmp')
        plan = {'gate': 'fixture'}
        receipt = {'status': 'interrupted', 'plan_sha256': digest(plan), 'error_type': 'PermissionError',
                   'error': f'[WinError 5] denied: {str(temporary)!r} -> {str(output)!r}'}
        self.assertTrue(recovery.share_failure(receipt, output, plan))
        self.assertFalse(recovery.share_failure(receipt, output.with_name('settings.json'), plan))
        self.assertFalse(recovery.share_failure({**receipt, 'plan_sha256': 'wrong'}, output, plan))
        self.assertFalse(recovery.share_failure({**receipt, 'error_type': 'RuntimeError'}, output, plan))

    def test_retry_is_bounded_and_rejects_unrelated_permission_errors(self):
        allowed = PermissionError('shared')
        allowed.winerror = 5
        denied = PermissionError('denied')
        denied.winerror = 1314
        with (patch.object(recovery, 'save', side_effect=[allowed, None]) as save,
              patch.object(recovery.time, 'sleep') as wait):
            recovery.save_with_retry(Path('answer.json'), [])
            self.assertEqual(save.call_count, 2)
            wait.assert_called_once_with(recovery.RETRY_DELAYS[0])
        with (patch.object(recovery, 'save', side_effect=allowed) as save,
              patch.object(recovery.time, 'sleep') as wait):
            with self.assertRaises(PermissionError):
                recovery.save_with_retry(Path('answer.json'), [])
            self.assertEqual(save.call_count, len(recovery.RETRY_DELAYS) + 1)
            self.assertEqual(wait.call_count, len(recovery.RETRY_DELAYS))
        with (patch.object(recovery, 'save', side_effect=denied) as save,
              patch.object(recovery.time, 'sleep') as wait):
            with self.assertRaises(PermissionError):
                recovery.save_with_retry(Path('answer.json'), [])
            save.assert_called_once()
            wait.assert_not_called()
