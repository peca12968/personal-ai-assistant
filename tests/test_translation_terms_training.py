import json
import unittest

from assistant import local_models
from scripts.learning import train_translation_terms as study


class TranslationTermsTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = study.fixtures.make_suite(local_models.select())

    def test_scenes_are_split_and_reference_outputs_pass(self):
        suite = self.suite
        study.check_split(suite)
        self.assertEqual([len(suite[key]) for key in ('train', 'anchors', 'evaluation')], [60, 10, 80])
        for row in suite['train'] + suite['evaluation']:
            with self.subTest(row=row['id']):
                self.assertTrue(study.grade(row, row['expected']))
                self.assertEqual(row['messages'][-1]['content'], row['prompt'])
        held = [row for row in suite['evaluation'] if row['group'] == 'fresh']
        self.assertEqual(len({row['term'] for row in held}), 8)
        repeated = [*suite['train'][:-1], held[0]]
        with self.assertRaises(ValueError):
            study.check_split({**suite, 'train': repeated})

    def test_gate_rejects_wrong_scope_stale_detail_and_invalid_shape(self):
        rows = {row['id']: row for row in self.suite['evaluation']}
        correct = rows['fresh/atrium/corrected']
        text = json.loads(correct['expected'])['translation']
        self.assertFalse(study.grade(correct, json.dumps({'translation': text + ' Compare the speaker list.'})))
        self.assertFalse(study.grade(correct, json.dumps({'translation': text.replace('spare name tags', 'items')})))
        self.assertFalse(study.grade(correct, '{"translation":"old",' + correct['expected'][1:]))
        missing = rows['fresh/atrium/wrong_scope']
        self.assertTrue(study.grade(missing, '{"question":"請確認這一次複點包含什麼？"}'))
        self.assertFalse(study.grade(missing, '{"question":"請問覆核包含哪些項目？"}'))
        self.assertFalse(study.grade(missing, correct['expected']))
