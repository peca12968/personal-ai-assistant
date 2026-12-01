from collections import defaultdict
import json
import unittest

from scripts.learning import ordinal_intent_pairs


class OrdinalIntentCasesTests(unittest.TestCase):
    def test_same_history_has_four_equivalent_choices_and_two_relist_requests(self):
        for held in (False, True):
            groups = defaultdict(list)
            for case in ordinal_intent_pairs.cases(held=held):
                groups[case['workflow']].append(case)
            self.assertEqual(len(groups), 8)
            for cases in groups.values():
                self.assertEqual(len({tuple(m['content'] for m in row['messages'][:-1]) for row in cases}), 1)
                self.assertEqual(len({row['messages'][-1]['content'] for row in cases}), 6)
                choices = [case for case in cases if case['intent'] == 'choose']
                relisting = [case for case in cases if case['intent'] == 'relist']
                self.assertEqual((len(choices), len(relisting)), (4, 2))
                self.assertEqual(len({row['expected'] for row in choices}), 1)
                self.assertEqual({row['expected'] for row in relisting}, {cases[0]['question']})
                choice = choices[0]
                if choice['form'] == 'literal':
                    self.assertEqual(choice['expected'], choice['selected'])
                else:
                    fields = json.loads(choice['expected'])
                    self.assertEqual(list(fields), ['品項', choice['other'], choice['field']])
                    self.assertEqual(fields[choice['field']], choice['selected'])
                    self.assertEqual(fields[choice['other']], choice['updated'])

    def test_holdout_jobs_and_updated_values_are_disjoint(self):
        training = ordinal_intent_pairs.cases()
        held = ordinal_intent_pairs.cases(held=True)
        self.assertTrue(all(row['id'].startswith(ordinal_intent_pairs.FRESH) for row in held))
        self.assertFalse({row['messages'][1]['content'] for row in training}
                         & {row['messages'][1]['content'] for row in held})
        self.assertFalse({row['updated'] for row in training} & {row['updated'] for row in held})
