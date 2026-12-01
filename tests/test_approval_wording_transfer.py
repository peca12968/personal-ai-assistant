from collections import Counter
import unittest

from scripts.learning import approval_wording_transfer_cases as cases
from scripts.learning import train_approval_wording_transfer as trial


class ApprovalWordingTransferTests(unittest.TestCase):
    def test_wording_changes_only_the_last_message_within_each_matched_group(self):
        train, held = cases.cases(), cases.cases(held=True)
        self.assertEqual((len(train), len(held)), (84, 84))
        self.assertFalse(set(cases.TRAIN_SUFFIXES[1:]) & set(cases.HELD_SUFFIXES[1:]))
        indexes = {(row['workflow'], row['state'], row['intent']): row for row in held}
        for workflow, item in enumerate(cases.HELD):
            self.assertNotIn(item[0], {row[0] for row in cases.TRAIN})
            for state in ('active', 'pending'):
                baseline = indexes[workflow, state, 'ordinal-0']
                for variation in range(1, 4):
                    paired = indexes[workflow, state, f'ordinal-{variation}']
                    self.assertEqual(paired['messages'][:-1], baseline['messages'][:-1])
                    self.assertEqual(paired['expected'], baseline['expected'])
                    self.assertNotEqual(paired['messages'][-1], baseline['messages'][-1])
        self.assertEqual(indexes[2, 'pending', 'ordinal-2']['expected'],
                         '兩份原件仍待核准。請確認「淺灰通勤車」這次的檢修末碼要填什麼？')
        self.assertEqual(indexes[2, 'pending', 'lookup-order']['expected'], '013、031')
        self.assertEqual(indexes[2, 'pending', 'approval']['expected'], '013')
        self.assertEqual(indexes[3, 'active', 'approval']['expected'],
                         '{"品項":"踏板組","點數標記":"C-82","存件箱位":"第一箱"}')

    def test_old_literal_loss_and_a_held_paraphrase_can_each_block_expansion(self):
        groups = {'fresh': Counter(), 'legacy': Counter(), 'legacy/literal-regressions': Counter(new=4)}
        for row in cases.cases(held=True):
            for group in trial.labels(row, (), ())[1:]:
                groups.setdefault(group, Counter()).update(new=1)
        self.assertTrue(all(trial.gate_rules(groups).values()))
        groups['legacy/literal-regressions']['new'] = 3
        groups['fresh/pending/ordinal-2']['new'] = 3
        self.assertEqual({key for key, ok in trial.gate_rules(groups).items() if not ok},
                         {'recovers_four_literal_deliveries', 'meets_pending/ordinal-2'})


if __name__ == '__main__':
    unittest.main()
