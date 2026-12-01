import json
import unittest

from assistant import local_models
from scripts.learning import train_translation_access as study


class TranslationAccessTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selection = local_models.select()
        cls.held = {row['id']: row for row in study.evaluation_rows(cls.selection)}

    def test_same_target_source_distinguishes_all_three_phases(self):
        cases = [self.held[f'fresh/workbench/scoped/{state}/0'] for state in study.fixtures.PHASES]
        content = [json.loads(row['prompt'].partition('\n')[2]) for row in cases]
        self.assertEqual(len({row['指定原文'] for row in content}), 1)
        self.assertEqual(len({row['後續補充'][-1]['補充'] for row in content}), 3)
        for i, current in enumerate(cases):
            for j, alternative in enumerate(cases):
                with self.subTest(i=i, j=j):
                    self.assertEqual(study.grade(current, alternative['expected'])['complete'], i == j)
        wrong = self.held['fresh/workbench/scoped/apply/1']
        scores = study.grade(cases[0], wrong['expected'])
        self.assertTrue(scores['phase'])
        self.assertTrue(scores['facts'])
        self.assertFalse(scores['target'])
        self.assertFalse(scores['complete'])

    def test_unknown_phase_requires_question_about_same_place(self):
        waiting = self.held['fresh/workbench/missing']
        self.assertTrue(study.grade(waiting, waiting['expected'])['complete'])
        self.assertFalse(study.grade(waiting, '{"question":"請確認木工長桌要開放申請或開放使用？"}')['complete'])
        self.assertFalse(study.grade(waiting, self.held['fresh/workbench/scoped/use/0']['expected'])['complete'])
        for row in self.held.values():
            with self.subTest(row=row['id']):
                self.assertTrue(study.grade(row, row['expected'])['complete'])
