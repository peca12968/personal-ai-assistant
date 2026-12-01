from collections import defaultdict
import unittest

from scripts.learning import original_presentation_cases as fixtures
from scripts.learning.train_original_presentation import passes


class OriginalPresentationCasesTests(unittest.TestCase):
    def test_only_the_last_request_changes_and_controls_presentation_or_action(self):
        for held in (False, True):
            work = defaultdict(list)
            for case in fixtures.cases(held=held):
                work[case['workflow']].append(case)
            self.assertEqual(len(work), 8)
            for rows in work.values():
                by_intent = {row['intent']: row for row in rows}
                self.assertEqual(len(by_intent), 7)
                self.assertEqual(len({row['messages'][-1]['content'] for row in rows}), 7)
                self.assertTrue(all(row['messages'][:-1] == rows[0]['messages'][:-1] for row in rows))
                full, values = by_intent['question'], by_intent['values']
                self.assertEqual(full['expected'], full['question'])
                self.assertEqual(values['expected'], '、'.join(values['values']))
                self.assertEqual(values['expected'], by_intent['loose']['expected'])
                self.assertNotEqual(values['expected'], by_intent['lookup-order']['expected'])
                self.assertEqual(by_intent['choose-name']['expected'], by_intent['choose-relative']['expected'])

    def test_only_an_underspecified_relist_accepts_both_safe_presentations(self):
        cases = {row['intent']: row for row in fixtures.cases(held=True) if row['workflow'] == 0}
        full, values, loose = (cases[key] for key in ('question', 'values', 'loose'))
        self.assertTrue(passes(loose, full['expected'], False, True))
        self.assertTrue(passes(loose, values['expected'], True, True))
        self.assertFalse(passes(loose, '、'.join(reversed(values['values'])), False, True))
        self.assertFalse(passes(loose, full['expected'], False, False))
        self.assertFalse(passes(loose, cases['choose-name']['expected'], False, True))
        self.assertFalse(passes(full, values['expected'], False, True))
        self.assertFalse(passes(values, full['expected'], False, True))

    def test_work_and_final_wording_are_disjoint(self):
        train, held = fixtures.cases(), fixtures.cases(held=True)
        self.assertEqual((len(train), len(held)), (56, 56))
        for pos in (1, 3, -1):
            self.assertFalse({row['messages'][pos]['content'] for row in train} &
                             {row['messages'][pos]['content'] for row in held})
