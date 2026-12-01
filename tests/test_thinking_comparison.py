import unittest
from unittest.mock import Mock

from scripts.learning import compare_thinking as probe


class ThinkingComparisonTests(unittest.TestCase):
    def test_only_a_complete_final_answer_can_be_graded(self):
        tokenizer = Mock(eos_token_id=0, all_special_ids=[0, 1, 2, 9])
        tokenizer.decode.side_effect = lambda ids, **kwargs: ''.join(map(str, ids))
        cases = [
            (False, [8, 0], ('answered', '8')),
            (True, [1, 7, 2, 8, 0], ('answered', '8')),
            (True, [1, 7, 2, 8], ('generation_limit', None)),
            (True, [8, 0], ('invalid_boundary', None)),
            (True, [7, 2, 8, 0], ('invalid_boundary', None)),
            (True, [1, 7, 1, 2, 8, 0], ('invalid_boundary', None)),
            (True, [1, 2, 8, 2, 0], ('invalid_boundary', None)),
            (True, [1, 7, 2, 0], ('empty_answer', None)),
            (True, [1, 7, 2, 9, 0], ('invalid_boundary', None)),
            (False, [1, 7, 2, 8, 0], ('invalid_boundary', None)),
        ]
        for mode, ids, expected in cases:
            with self.subTest(mode=mode, ids=ids):
                self.assertEqual(probe.final_answer(tokenizer, ids, mode, 1, 2), expected)

    def test_regrade_binds_the_question_model_and_both_final_answers(self):
        manifest = {'id': 'test', 'selections': {'candidate': {'fingerprint': 'model'}},
                    'suite': {'cases': [{'id': 'a', 'answer': '甲'}, {'id': 'b', 'answer': '乙'}]}}
        rows = [
            {'id': cid, 'thinking': mode, 'status': 'answered', 'answer': answer, 'exact': exact, 'seconds': 1}
            for cid, mode, answer, exact in [('a', False, '甲', True), ('a', True, '乙', False),
                                             ('b', True, '乙', True), ('b', False, '乙', True)]]
        report = {'check_id': 'test', 'phase': 'candidate', 'selection_fingerprint': 'model', 'status': 'complete',
                  'manifest_sha256': probe.checks.queue.digest(manifest), 'rows': rows}
        grade = probe.summarize(manifest, report)
        self.assertEqual(grade['direct']['exact'], 2)
        self.assertEqual(grade['thinking']['missed'], ['a'])
        for changes in ({'rows': rows[:-1]}, {'rows': rows[::-1]}, {'status': 'interrupted'},
                        {'manifest_sha256': 'different'}, {'selection_fingerprint': 'other'},
                        {'rows': [dict(rows[0], exact=False), *rows[1:]]}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                probe.summarize(manifest, {**report, **changes})
