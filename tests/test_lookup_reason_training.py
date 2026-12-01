from collections import Counter
import unittest

from scripts.learning import lookup_reason_cases, train_lookup_reason as trial
from scripts.learning.approval_retention_cases import FRESH as PREVIOUS_FRESH


class LookupReasonTrainingTests(unittest.TestCase):
    def test_held_work_covers_both_formats_and_all_eight_state_intent_pairs(self):
        train, held = lookup_reason_cases.cases(), lookup_reason_cases.cases(held=True)
        self.assertEqual(len(train), 64)
        self.assertEqual(set(trial.MINIMUM), {f"{row['state']}/{row['intent']}" for row in held})
        self.assertEqual(Counter((row['state'], row['intent'], row['format']) for row in held),
                         {(state, intent, form): 4 for state, intent in (group.split('/') for group in trial.MINIMUM)
                          for form in ('literal', 'json')})
        self.assertFalse({row[0] for row in lookup_reason_cases.TRAIN} & {row[0] for row in lookup_reason_cases.HELD})
        by_key = {row['id'].removeprefix(lookup_reason_cases.FRESH): row['expected'] for row in held}
        self.assertEqual(by_key['0/active/original-order'], '047、074')
        self.assertEqual(by_key['0/pending/lookup-order'], '074、047')
        self.assertEqual(by_key['0/pending/ordinal'], '兩份原件仍待核准。請確認「疏格長框」這次的點件末碼要填什麼？')
        self.assertEqual(by_key['2/pending/approval'], '{"品項":"砂道錄音","轉存檔名":"p.13.flac","歸檔盤位":"前盤"}')

    def test_prior_fresh_labels_stay_out_of_new_totals_and_retention_can_block(self):
        old = {'id': PREVIOUS_FRESH + '0/json/separated', 'delivery': 'json',
               'position': 'separated', 'original_form': 'literal'}
        labels = trial.labels(old, (), set())
        self.assertIn('prior/fresh/json/separated', labels)
        self.assertIn('legacy/prior-suite', labels)
        self.assertFalse(any(label.startswith('fresh') for label in labels))
        groups = {f'fresh/{name}': Counter(new=8, gained=1) for name in trial.MINIMUM}
        groups.update({'fresh': Counter(), 'legacy': Counter(),
                       'legacy/original/active/original-order': Counter(gained=1),
                       'legacy/original/pending/ordinal': Counter(gained=1)})
        self.assertTrue(all(trial.gate_rules(groups).values()))
        groups['legacy']['lost'] = 1
        groups['fresh/pending/ordinal']['new'] = 5
        self.assertEqual({key for key, ok in trial.gate_rules(groups).items() if not ok},
                         {'retains_previous_correct', 'meets_pending/ordinal'})


if __name__ == '__main__':
    unittest.main()
