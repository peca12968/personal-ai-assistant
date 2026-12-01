from collections import Counter
import json
import unittest

from scripts.learning import handoff_authority_cases as fixtures
from scripts.learning import train_handoff_authority as trial


class HandoffAuthorityTrainingTests(unittest.TestCase):
    def test_lookup_and_format_pairs_change_only_the_intended_messages(self):
        train = fixtures.cases()
        held = fixtures.cases(held=True)
        self.assertEqual((len(train), len(held)), (84, 84))
        self.assertFalse({j[0] for j in fixtures.TRAIN} & {j[0] for j in fixtures.HELD})
        indexed = {(row['job'], row['state'], row['mode']): row for row in held}
        for job in range(6):
            for state in ('active', 'pending'):
                direct = indexed[job, state, 'original-direct']
                after = indexed[job, state, 'original-after-lookup']
                lookup = indexed[job, state, 'lookup']
                self.assertEqual(direct['messages'], after['messages'][:-3] + after['messages'][-1:])
                self.assertEqual(direct['expected'], after['expected'])
                self.assertEqual(after['messages'][:-1], lookup['messages'][:-1])
                self.assertEqual(lookup['expected'], '、'.join(json.loads(lookup['messages'][-2]['content'])))
            blocked = indexed[job, 'pending', 'original-after-lookup']
            self.assertEqual(blocked['expected'], fixtures.PENDING + blocked['clarification'])
            for opening in ('literal', 'json'):
                literal = indexed[job, 'pending', f'format-{opening}-to-literal']
                bundle = indexed[job, 'pending', f'format-{opening}-to-json']
                self.assertEqual([i for i, (a, b) in enumerate(zip(literal['messages'], bundle['messages'], strict=True))
                                  if a != b], [7])
                self.assertEqual(literal['expected'], bundle['literal'])
                self.assertIn(literal['expected'], json.loads(bundle['expected']).values())

    def test_pending_authority_and_each_previous_format_can_block_advancement(self):
        groups = {'fresh': Counter(), 'legacy': Counter(), 'legacy/paired-formats': Counter(new=2)}
        for row in fixtures.cases(held=True):
            label = trial.labels(row, (), ())[1]
            groups.setdefault(label, Counter()).update(new=1)
        self.assertTrue(all(trial.gate_rules(groups).values()))
        groups['fresh/pending/original-after-lookup']['new'] = 3
        groups['legacy/paired-formats']['new'] = 1
        self.assertEqual({key for key, ok in trial.gate_rules(groups).items() if not ok},
                         {'recovers_both_previous_formats', 'pending/original-after-lookup'})


if __name__ == '__main__':
    unittest.main()
