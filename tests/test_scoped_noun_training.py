import json
import unittest

from assistant import access_translation, local_models
from scripts.learning import scoped_noun_cases as cases, train_scoped_nouns as study


class ScopedNounTrainingTests(unittest.TestCase):
    def test_whole_scene_held_out_and_checks_shared_by_both_objects(self):
        suite = study.make_suite(local_models.select())
        study.check_split(suite)
        held = [row for row in suite['evaluation'] if row['id'].startswith('fresh/hiking/')]
        self.assertEqual(len(held), 4)
        checks = {json.loads(row['expected'])[access_translation.TERMS]['checks'] for row in held}
        self.assertEqual(len(checks), 1)
        self.assertEqual({row['kind'] for row in held}, {'locker', 'counter'})

    def test_wrong_object_and_missing_check_are_separate_failures(self):
        locker, _, counter, _ = cases.rows(cases.KNOWN[:1], 'known', local_models.select())
        key = access_translation.TERMS
        correct = 'the wristband number and retrieval time'
        wrong = study.grade_phrase(locker, cases.encoded(**{key: {'subject': 'the night deposit box', 'checks': correct}}))
        self.assertFalse(wrong['object'])
        self.assertTrue(wrong['first_check'] and wrong['second_check'])
        partial = study.grade_phrase(locker, cases.encoded(**{key: {'subject': 'the night lockers', 'checks': 'the wristband number'}}))
        self.assertTrue(partial['object'])
        self.assertFalse(partial['complete'])
        self.assertTrue(study.grade_phrase(counter, counter['expected'])['complete'])
