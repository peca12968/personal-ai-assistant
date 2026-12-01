import json
import unittest

from assistant import local_models
from scripts.learning import train_translation_actions as actions


class TranslationActionTrainingTests(unittest.TestCase):
    def test_pairs_change_one_requested_component_and_reference_answers_pass(self):
        selection = local_models.select()
        training = list(actions.fixtures.rows(actions.fixtures.TRAIN, 'train', selection))
        held = list(actions.fixtures.rows(actions.fixtures.HELD, 'fresh', selection))
        self.assertEqual((len(training), len(held)), (64, 72))
        self.assertTrue({r['term'] for r in training}.isdisjoint({r['term'] for r in held}))
        for item in training + held:
            with self.subTest(case=item['id']):
                self.assertTrue(actions.components(item, item['expected'])['complete'])
        same = {r['id']: r for r in held if r['scene'] == 'audio'}
        first = same['fresh/audio/0-0/extract']
        changed_action = same['fresh/audio/0-1/extract']
        changed_fact = same['fresh/audio/1-0/extract']
        self.assertEqual(first['definition'], changed_action['definition'])
        self.assertNotEqual(first['action_text'], changed_action['action_text'])
        self.assertEqual(first['action_text'], changed_fact['action_text'])
        self.assertNotEqual(first['definition'], changed_fact['definition'])

    def test_scores_separate_wrong_action_facts_and_direction(self):
        selection = local_models.select()
        held = {r['id']: r for r in actions.fixtures.rows(actions.fixtures.HELD, 'fresh', selection)}
        intended = held['fresh/audio/0-0/translate']
        wrong_action = actions.components(intended, held['fresh/audio/0-1/translate']['expected'])
        self.assertTrue(wrong_action['facts'])
        self.assertFalse(wrong_action['action'])
        wrong_fact = actions.components(intended, held['fresh/audio/1-0/translate']['expected'])
        self.assertFalse(wrong_fact['facts'])
        self.assertTrue(wrong_fact['action'])
        early_action = json.dumps({'translation': 'After opening the live listening preview, check speech clarity and microphone latency.'})
        reversed_order = actions.components(intended, early_action)
        self.assertTrue(reversed_order['facts'])
        self.assertTrue(reversed_order['action'])
        self.assertFalse(reversed_order['order'])
