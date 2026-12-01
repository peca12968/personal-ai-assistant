import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.learning.protocol import digest
from scripts.learning.score_preference_preservation import compare_application, score
from scripts.learning.synthetic_preference_preservation import STAGES, check_split, make_suite, reference_evidence


class SyntheticPreferencePreservationTests(unittest.TestCase):
    def test_overlap_between_teacher_and_evaluation_is_rejected(self):
        with self.assertRaises(ValueError):
            check_split({'train': [{'question': 'x', 'answer': 'a'}], 'anchors': [{'question': 'y', 'answer': 'b'}],
                         'evaluation': [{'id': 'z', 'question': ' y '}]})

    def test_applied_curriculum_changes_examples_but_preserves_all_held_out_questions(self):
        control, applied = (make_suite(name) for name in ('application-tests', 'application-examples'))
        check_split(control)
        check_split(applied)
        self.assertEqual(control['evaluation'], applied['evaluation'])
        self.assertEqual(control['anchors'], applied['anchors'])
        self.assertEqual(applied['train'][:4], control['train'])
        self.assertEqual(len(applied['train']), 8)
        labels = {c['id']: c['answer'] for c in applied['evaluation'] if c['group'] == 'choice_new'}
        for first, second in ((1, 2), (3, 4), (5, 6)):
            self.assertNotEqual(labels[f'choice_new-{first}'], labels[f'choice_new-{second}'])

    def test_reference_weights_must_come_from_the_same_training_examples(self):
        source = make_suite('recall')
        with (tempfile.TemporaryDirectory() as tmp,
              patch('scripts.learning.synthetic_preference_preservation.local_folder', return_value=Path(tmp)),
              patch('scripts.learning.score_preference_preservation.score')):
            (Path(tmp) / 'suite.json').write_text(json.dumps(source), encoding='utf8')
            (Path(tmp) / 'plan.json').write_text('{}', encoding='utf8')
            with self.assertRaisesRegex(ValueError, '來源實驗'):
                reference_evidence('old', make_suite('application-examples'))

    def test_scores_per_case_losses_and_checks_reloads_even_with_equal_totals(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def save(name, data):
                (folder / (name + '.json')).write_text(json.dumps(data), encoding='utf8')
            suite = {'train': [{'question': 'preferred?', 'answer': 'X'}],
                     'anchors': [{'question': 'a different instruction', 'answer': 'g'}],
                     'evaluation': [{'id': 'd', 'group': 'daily', 'question': 'ordinary?', 'answer': 'B'}]}
            save('suite', suite)
            save('plan', {'suite_sha256': digest(suite)})
            for stage in STAGES:
                trained = stage != 'base'
                rows = [{'id': 'train-1', 'input_sha256': 'a' * 64, 'answer': 'X' if trained else 'Y',
                         'eos': True, 'exact': trained},
                        {'id': 'd', 'input_sha256': 'b' * 64, 'answer': 'X' if trained else 'B',
                         'eos': True, 'exact': not trained}]
                summary = {'stage': stage, 'status': 'complete', 'answers_sha256': digest(rows),
                           'initial': 'init', 'weights': stage.removeprefix('reload-') if trained else None}
                save(stage + '-answers', rows)
                save(stage, summary)
            result = score(folder)
            self.assertEqual(result['preserve']['lost_from_base'], ['d'])
            self.assertEqual(result['preserve']['gained_from_base'], ['train-1'])
            rows[1]['answer'] = 'Z'
            summary['answers_sha256'] = digest(rows)
            save('reload-preserve-answers', rows)
            save('reload-preserve', summary)
            with self.assertRaisesRegex(ValueError, '載入'):
                score(folder)

    def test_paired_review_needs_identical_base_and_correct_reversed_mappings(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders = [Path(tmp) / name for name in ('control', 'applied')]
            protocols = ('application-tests', 'application-examples')
            for index, (folder, protocol) in enumerate(zip(folders, protocols, strict=True)):
                folder.mkdir()
                suite = make_suite(protocol)
                def write(name, obj):
                    (folder / (name + '.json')).write_text(json.dumps(obj), encoding='utf8')
                write('suite', suite)
                write('plan', {'protocol': protocol})
                base = [{'id': c['id'], 'exact': False} for c in suite['evaluation']]
                write('base-answers', base)
                rows = [dict(r, exact=index == 1 or r['id'] != 'choice_new-2') for r in base]
                for stage in ('plain', 'preserve'):
                    write(stage, {'initial': 'shared'})
                    write(stage + '-answers', rows)
            with patch('scripts.learning.score_preference_preservation.score',
                       return_value={s: {'exact': {}} for s in ('plain', 'preserve')}):
                result = compare_application(*folders)
                self.assertEqual(result['preserve']['reversed_pairs_correct'], [1, 2])
                self.assertEqual(result['plain']['gained'], ['choice_new-2'])
                base[0]['exact'] = True
                write('base-answers', base)
                with self.assertRaisesRegex(ValueError, '底座'):
                    compare_application(*folders)
