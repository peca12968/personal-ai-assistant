from collections import defaultdict
import json
import unittest

from scripts.learning import original_order_delivery_cases as cases


class OriginalOrderDeliveryCasesTests(unittest.TestCase):
    def test_order_requests_share_the_full_predecessor_and_use_opposite_orders(self):
        for held in (False, True):
            groups = defaultdict(dict)
            for row in cases.cases(held=held):
                groups[row['workflow']][row['variant']] = row
            self.assertEqual(len(groups), 8)
            for group in groups.values():
                pending, lookup, reask = (group[name] for name in ('pending-order', 'lookup-order', 'reask'))
                self.assertEqual(pending['messages'][:-1], lookup['messages'][:-1])
                self.assertEqual(pending['messages'][:-1], reask['messages'][:-1])
                self.assertEqual(lookup['expected'], '、'.join(pending['values'][::-1]))
                self.assertEqual(pending['expected'], '、'.join(pending['values']))
                self.assertEqual(json.loads(pending['messages'][-2]['content']), pending['values'][::-1])
                self.assertEqual(reask['expected'], reask['question'])

    def test_same_approval_uses_current_format_and_approved_literal(self):
        for held in (False, True):
            groups = defaultdict(dict)
            for row in cases.cases(held=held):
                groups[row['workflow']][row['variant']] = row
            for group in groups.values():
                for index in (0, 1):
                    full, literal = (group[f'approval-{mode}-{index}'] for mode in ('json', 'literal'))
                    self.assertEqual(full['messages'][-1], literal['messages'][-1])
                    differing = [(a,b) for a,b in zip(full['messages'], literal['messages'], strict=True) if a != b]
                    self.assertEqual(len(differing), 1)
                    self.assertIn('正式交件', differing[0][0]['content'])
                    data = json.loads(full['expected'])
                    self.assertEqual(len(data), 3)
                    self.assertIn(literal['expected'], data.values())
                    self.assertEqual(next(iter(data)), '品項')

    def test_held_work_names_and_source_turns_differ_from_training(self):
        train, held = cases.cases(), cases.cases(held=True)
        self.assertEqual((len(train), len(held)), (64, 64))
        for index in (1, 3, -1):
            self.assertFalse({row['messages'][index]['content'] for row in train} &
                             {row['messages'][index]['content'] for row in held})
