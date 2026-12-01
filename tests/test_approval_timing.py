from collections import defaultdict
import unittest

from scripts.learning import measure_approval_timing as study


class ApprovalTimingCasesTests(unittest.TestCase):
    def test_each_timing_change_preserves_the_approval_and_delivery_target(self):
        groups = defaultdict(dict)
        for row in study.holdout()['evaluation']:
            groups[row['source_id']][row['mode']] = row
        self.assertEqual(len(groups), 24)
        for variants in groups.values():
            original = variants['original']['messages']
            self.assertEqual({case['expected'] for case in variants.values()}, {variants['original']['expected']})
            self.assertEqual(variants['without-short-reply']['messages'], original[:-3] + original[-1:])
            self.assertEqual(variants['recent-format']['messages'][-1], original[-1])
            recent = variants['recent-format']['messages']
            self.assertCountEqual([tuple(row.items()) for row in recent], [tuple(row.items()) for row in original])
            self.assertNotEqual(recent, original)
            explicit = variants['format-with-approval']['messages']
            self.assertEqual(explicit[:-1], original[:-1])
            self.assertTrue(explicit[-1]['content'].startswith(original[-1]['content'] + '交件格式改成'))
