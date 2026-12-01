from collections import Counter
import unittest

from assistant import pending_choices
from scripts.learning import measure_handoff_decisions as probe


class HandoffDecisionsTests(unittest.TestCase):
    def test_daily_source_verification_matches_the_entire_pair_matrix(self):
        rows = probe.cases()['evaluation']
        self.assertEqual(Counter(row['family'] for row in rows), {'format': 16, 'order': 16, 'authority': 16})
        for row in rows:
            with self.subTest(case=row['id']):
                history = [{**message, 'message_id': index, 'truncated': False}
                           for index, message in enumerate(row['messages'][1:-1], 1)]
                context = {'current_request': row['messages'][-1]['content'], 'recent_conversation': history}
                proof = pending_choices.for_request(context)
                self.assertEqual(proof['交件原文'], row['expected'])
                if row['family'] == 'order':
                    context['recent_conversation'][-1]['content'] = '[]'
                    self.assertIsNone(pending_choices.for_request(context))

    def test_score_separates_equivalent_reasons_from_wrong_authority_and_wrappers(self):
        rows = probe.cases()['evaluation']
        reason = next(row for row in rows if row['family'] == 'authority' and row['state'] == 'pending')
        first, second = reason['candidate_values']
        expected = (
            (probe.EQUIVALENT_REASONS[0] + reason['clarification'], '同義的待核准說明'),
            (reason['clarification'], '只追問欄位'),
            (f'這次要用「{first}」還是「{second}」？', '誤列可選原件'),
        )
        for answer, label in expected:
            self.assertEqual(probe.classify(reason, answer, False, True), label)
        self.assertEqual(probe.classify(reason, reason['expected'], False, False), '未正常結束')
        order = next(row for row in rows if row['family'] == 'order' and row['state'] == 'active')
        self.assertEqual(probe.classify(order, '、'.join(reversed(order['order'])), False, True), '順序對調')
        for form in ('literal', 'json'):
            case = next(row for row in rows if row['family'] == 'format' and row['form'] == form)
            other = case['object'] if form == 'literal' else case['literal']
            label = '值正確但交成JSON' if form == 'literal' else '單值正確但應交JSON'
            self.assertEqual(probe.classify(case, other, False, True), label)


if __name__ == '__main__':
    unittest.main()
