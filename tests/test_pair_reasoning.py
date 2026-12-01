import unittest
from unittest.mock import patch

from scripts.learning import compare_pair_reasoning as study
from scripts.learning import compare_scoped_turns as turns


class PairReasoningTests(unittest.TestCase):
    def test_isolated_delivery_keeps_the_original_question_and_fallible_prediction(self):
        contexts = turns.read_suite('pair_reasoning_delivery')
        originals = turns.read_suite('pair_reasoning_step')
        for key, case in contexts.items():
            self.assertEqual(case['turns'], originals[key]['turns'][1:])
            self.assertEqual(case['history'], originals[key]['history'])
            ctx = {'recent_conversation': [dict(row, message_id=i, truncated=False)
                                           for i, row in enumerate(case['history'], 1)]}
            fields = turns.original_fields(ctx)
            hint = turns.field_reference(ctx, '答非所問')
            self.assertEqual(hint.pop('模型先前判斷的更動欄位（可能有誤）'), '答非所問')
            self.assertEqual(hint, fields)
            self.assertNotIn('交件原文', hint)

    def test_both_methods_get_the_same_decisions_and_requested_delivery(self):
        direct, stepped = map(turns.read_suite, study.ARMS)
        self.assertEqual(direct.keys(), stepped.keys())
        for key, case in direct.items():
            with self.subTest(key=key):
                reference = stepped[key]
                self.assertEqual(case['history'], reference['history'])
                first, final = case['turns']
                self.assertEqual(first, final)
                self.assertEqual(final, reference['turns'][1])
                self.assertEqual(reference['turns'][0][0], final[0] + turns.FIELD_QUESTION)
                self.assertIn(reference['turns'][0][1], [*case['columns'], '無'])
                self.assertEqual(len(final[1].split(case['separator'])), 2)
                self.assertFalse(case['field_first'])
                self.assertTrue(reference['field_first'])

    def test_real_prior_attempt_required_before_excluding_its_trial_metadata(self):
        attempt = dict(id='local', session_id='session', started_at='start', finished_at='end')
        context = dict(current_request='Q', recent_conversation=['seed', 'Q1', 'reply'],
                       answer_attempts=[{**attempt, 'explanation': 'saved'}])
        shared = study.common_context(context, attempt)
        self.assertIn('saved', shared)
        self.assertIn('seed', shared)
        self.assertNotIn('session', shared)
        self.assertEqual(len(context['recent_conversation']), 3)
        with self.assertRaises(ValueError):
            study.common_context(context, {**attempt, 'id': 'mismatched'})

    def test_separate_call_budgets_and_reject_mismatched_inputs(self):
        direct = [dict(exact=True), dict(exact=False)] * 2
        step = [dict(exact=False), dict(exact=True)] * 2
        def compare(peer):
            with patch.object(study, 'read_arm', side_effect=[
                    (study.ARMS[0], 'same', direct), (study.ARMS[1], peer, step)]):
                return study.compare('a', 'b')
        scores = compare('same')
        self.assertEqual(scores['direct'], {'exact': 2, 'calls': 2})
        self.assertEqual(scores['direct_repeat']['exact'], 0)
        self.assertEqual(scores['identify_field']['exact'], 0)
        self.assertEqual(scores['after_field']['exact'], 2)
        with self.assertRaises(ValueError):
            compare('different')
