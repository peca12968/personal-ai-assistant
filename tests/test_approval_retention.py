from collections import defaultdict
import json
import unittest

from scripts.learning import approval_retention_cases as fixtures
from scripts.learning.train_approval_retention import gate_rules


class ApprovalRetentionTests(unittest.TestCase):
    def test_formats_change_only_the_selected_format_in_the_same_work(self):
        for held in (False, True):
            groups = defaultdict(dict)
            for row in fixtures.cases(held=held):
                groups[row['workflow']][row['delivery'], row['position']] = row
            self.assertEqual(len(groups), 8)
            for replies in groups.values():
                for position in ('separated', 'adjacent'):
                    whole, literal = (replies[form, position] for form in ('json', 'literal'))
                    first, second = whole['messages'], literal['messages']
                    self.assertEqual(first[-1], second[-1])
                    differences = [(a, b) for a, b in zip(first, second, strict=True) if a != b]
                    self.assertEqual(len(differences), 1)
                    self.assertIn('JSON', differences[0][0]['content'])
                    row = json.loads(whole['expected'])
                    self.assertEqual(len(row), 3)
                    self.assertEqual(next(iter(row)), '品項')
                    self.assertIn(literal['expected'], row.values())

    def test_timing_changes_only_move_or_restate_the_same_format(self):
        groups = defaultdict(dict)
        for row in fixtures.cases(held=True):
            if row['delivery'] in ('json', 'literal'):
                groups[row['workflow'], row['delivery']][row['position']] = row
        self.assertEqual(len(groups), 16)
        for modes in groups.values():
            original, adjacent, repeated = (modes[key] for key in ('separated', 'adjacent', 'repeated'))
            original_turns, recent_turns = original['messages'], adjacent['messages']
            self.assertEqual(original_turns[-1], recent_turns[-1])
            self.assertNotEqual(original_turns, recent_turns)
            self.assertCountEqual([tuple(m.items()) for m in original_turns],
                                  [tuple(m.items()) for m in recent_turns])
            self.assertEqual(repeated['messages'][:-1], original_turns[:-1])
            self.assertTrue(repeated['messages'][-1]['content'].startswith(original_turns[-1]['content']))
            self.assertEqual({row['expected'] for row in modes.values()}, {original['expected']})
        train, held = fixtures.cases(), fixtures.cases(held=True)
        self.assertFalse({row['messages'][1]['content'] for row in train} &
                         {row['messages'][1]['content'] for row in held})

    def test_gain_in_one_format_does_not_hide_a_loss_or_flat_result_in_the_other(self):
        groups = {
            'legacy': {'lost': 0}, 'fresh': {'lost': 0},
            'legacy/timing/original/json': {'gained': 1},
            'legacy/timing/original/literal': {'gained': 2},
            'fresh/json/separated': {'new': 8}, 'fresh/literal/separated': {'new': 8},
        }
        self.assertTrue(all(gate_rules(groups).values()))
        groups['legacy']['lost'] = 1
        groups['legacy/timing/original/literal']['gained'] = 0
        rules = gate_rules(groups)
        self.assertFalse(rules['retains_previous_correct'])
        self.assertFalse(rules['improves_separated_literal'])
        self.assertTrue(rules['improves_separated_json'])
