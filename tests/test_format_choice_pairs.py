from collections import defaultdict
import json
import unittest

from scripts.learning import format_choice_pairs


class FormatChoicePairTests(unittest.TestCase):
    def test_format_pairs_change_only_one_user_message_and_preserve_the_choice(self):
        for held, total in ((False, 96), (True, 48)):
            cases = format_choice_pairs.cases(held=held)
            self.assertEqual(len(cases), total)
            pairs = defaultdict(dict)
            for row in cases:
                pairs[row['workflow'], row['original'], row['stage']][row['mode']] = row
            self.assertEqual(len(pairs), total // 2)
            for (_, _, stage), pair in pairs.items():
                keep, change = pair['keep'], pair['change']
                differences = [(left, right) for left, right in zip(keep['messages'], change['messages'], strict=True)
                               if left != right]
                self.assertEqual(len(differences), 1)
                self.assertTrue(all(row['role'] == 'user' for row in differences[0]))
                self.assertEqual(keep['messages'][-1], change['messages'][-1])
                by_form = {row['form']: row['expected'] for row in pair.values()}
                if stage == 'pending-choice':
                    self.assertEqual(by_form['json'], by_form['literal'])
                    self.assertTrue(by_form['literal'].startswith('兩份原件仍待核准。'))
                else:
                    values = json.loads(by_form['json'])
                    self.assertEqual(values[keep['field']], by_form['literal'])
                    self.assertEqual(values[keep['other']], keep['updated'])
                    self.assertNotEqual(values[keep['other']], keep['previous'])

    def test_ordinal_is_shared_by_both_authority_states_and_jobs_are_held_out(self):
        statements, updated_values = [], []
        for held in (False, True):
            cases = format_choice_pairs.cases(held=held)
            statements.append({row['messages'][1]['content'] for row in cases})
            updated_values.append({row['updated'] for row in cases})
            groups = defaultdict(dict)
            for row in cases:
                groups[row['workflow'], row['original'], row['mode']][row['stage']] = row
            for group in groups.values():
                active = group['effective']['messages'][-1]
                self.assertEqual(active, group['pending-choice']['messages'][-1])
                self.assertNotEqual(active, group['approved']['messages'][-1])
        self.assertFalse(statements[0] & statements[1])
        self.assertFalse(updated_values[0] & updated_values[1])
        self.assertEqual([len(values) for values in updated_values], [8, 4])
