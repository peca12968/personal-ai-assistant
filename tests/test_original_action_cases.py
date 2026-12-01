import json
from collections import defaultdict
import unittest

from scripts.learning import original_action_cases as fixtures
from scripts.learning.train_original_actions import gate_rules


class OriginalActionCasesTests(unittest.TestCase):
    def test_only_the_last_turn_changes_with_the_action_and_requested_order(self):
        for held in (False, True):
            groups = defaultdict(list)
            for case in fixtures.cases(held=held):
                groups[case['workflow']].append(case)
            self.assertEqual(len(groups), 8)
            for rows in groups.values():
                by_variant = {row['variant']: row for row in rows}
                self.assertEqual(len(by_variant), 8)
                self.assertTrue(all(row['messages'][:-1] == rows[0]['messages'][:-1] for row in rows))
                self.assertEqual(len({row['messages'][-1]['content'] for row in rows}), 8)
                choose = [row for row in rows if row['intent'] == 'choose']
                relist = [row for row in rows if row['intent'] == 'relist']
                self.assertEqual((len(choose), len(relist)), (3, 2))
                self.assertEqual(len({row['expected'] for row in choose}), 1)
                self.assertEqual({row['expected'] for row in relist}, {rows[0]['question']})
                ledger, order = rows[0]['ledger'], rows[0]['names']
                values = [ledger[name] for name in order]
                self.assertEqual(json.loads(by_variant['forward']['expected']), values)
                self.assertEqual(json.loads(by_variant['reverse']['expected']), values[::-1])
                mapped = list(json.loads(by_variant['named-map']['expected']).items())
                expected_order = order[::-1] if rows[0]['workflow'] >= 4 else order
                self.assertEqual(mapped, [(name, ledger[name]) for name in expected_order])

    def test_work_source_text_and_final_requests_are_held_out(self):
        rows, holdout = fixtures.cases(), fixtures.cases(held=True)
        self.assertEqual((len(rows), len(holdout)), (64, 64))
        self.assertEqual(len({row['id'] for row in rows + holdout}), 128)
        for position in (1, 3, -1):
            self.assertFalse({row['messages'][position]['content'] for row in rows} &
                             {row['messages'][position]['content'] for row in holdout})


    def test_improving_total_cannot_hide_an_existing_correct_answer_lost(self):
        groups = {
            'legacy': {'lost': 0}, 'previous-losses': {'new': 25, 'total': 25},
            'prior/relist': {'new': 16},
            'fresh': {'old': 40, 'new': 63},
            'fresh/choose': {'old': 16, 'new': 24},
            'fresh/relist': {'old': 1, 'new': 15},
            'fresh/lookup': {'old': 23, 'new': 24},
        }
        self.assertTrue(all(gate_rules(groups).values()))
        groups['legacy']['lost'] = 1
        self.assertFalse(gate_rules(groups)['keeps_existing_correct'])
        groups['previous-losses']['new'] = 24
        self.assertFalse(gate_rules(groups)['repairs_previous_losses'])
        groups['fresh/lookup']['new'] = 22
        self.assertFalse(gate_rules(groups)['meets_fresh_lookup'])
