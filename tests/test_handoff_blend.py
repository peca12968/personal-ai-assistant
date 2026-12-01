from importlib.util import find_spec
import unittest

from scripts.learning import measure_handoff_blend as trial


class HandoffBlendTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('torch'), 'requires the optional local ML runtime')
    def test_concatenation_preserves_both_effective_deltas_at_half_strength(self):
        import torch

        a, b = 'query.lora_A.weight', 'query.lora_B.weight'
        first = {a: torch.tensor([[1., 2., 3.], [4., -1., 2.]]), b: torch.tensor([[4., 7.], [6., 3.]])}
        second = {a: torch.tensor([[2., 4., -1.], [-3., 5., 4.]]), b: torch.tensor([[1., 9.], [2., 4.]])}
        mixed = trial.blend_tensors(first, second, rank=2)
        alpha = 4
        expected = (first[b] @ first[a] + second[b] @ second[a]) * (alpha / 2) / 2
        self.assertEqual((mixed[a].shape[0], mixed[b].shape[1]), (4, 4))
        torch.testing.assert_close(mixed[b] @ mixed[a] * (alpha / 4), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, '缺少對應矩陣'):
            trial.blend_tensors({a: first[a]}, {a: second[a]}, rank=2)
        with self.assertRaisesRegex(ValueError, '實際秩'):
            trial.blend_tensors(first, second, rank=3)

    def test_read_only_probe_changes_only_the_final_request(self):
        rows = [{'id': f'format-choice-holdout/approval-wording-transfer/{i}/pending/lookup-order',
                 'intent': 'lookup-order'} for i in range(12)]
        rows += [{'id': trial.study.fixtures.FRESH + str(i), 'state': 'pending', 'mode': 'read-short'}
                 for i in range(6)]
        for row in rows:
            row.update(expected='063、036', messages=[{'role': 'assistant', 'content': '["063","036"]'},
                                                     {'role': 'user', 'content': '按查閱順序重列。'}])
        changed = trial.readonly_cases(rows)
        for origin, probe in zip(rows, changed, strict=True):
            self.assertEqual(probe['parent_id'], origin['id'])
            self.assertEqual(probe['expected'], origin['expected'])
            self.assertEqual(probe['messages'][:-1], origin['messages'][:-1])
            self.assertEqual(probe['messages'][-1]['content'], trial.READ_ONLY + origin['messages'][-1]['content'])


if __name__ == '__main__':
    unittest.main()
