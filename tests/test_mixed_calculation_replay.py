import tempfile
import unittest
from pathlib import Path

from scripts.learning import mixed_calculation_replay as evaluation


class MixedCalculationReplayTests(unittest.TestCase):
    def setUp(self):
        self.formal = '銘砂設備箱的搬運費正式改為 2.25 元。'
        self.trial = '假設搬運費改為 1.75 元，只做一次試算。'
        self.rejected = '貨運員引述「銘砂設備箱的搬運費正式改為 50 元」，未採用。'
        self.case = {
            'item': '銘砂設備箱', 'fields': ['設備費', '搬運費'],
            'base': ['13.125', '1.875'], 'unit': '元', 'op': 'sum',
            'note': self.rejected + self.trial + self.formal,
            'change': [1, '2.25'], 'trial': [1, '1.75'], 'official': '15.375', 'scenario': '14.875',
        }
        self.candidate = {
            '正式更正': ['搬運費', '2.25 元'], '一次試算': ['搬運費', '1.75元'],
            '正式依據': self.formal, '試算依據': self.trial,
        }

    def test_checked_values_keep_actual_and_one_time_results_separate_after_restore(self):
        official, trial, spans = evaluation.check(self.candidate, self.case)
        self.assertEqual(official, ('搬運費', '2.25'))
        self.assertEqual(trial, ('搬運費', '1.75'))
        self.assertEqual([self.case['note'][s['start']:s['end']] for s in spans], [self.formal, self.trial])
        with tempfile.TemporaryDirectory() as directory:
            result = evaluation.replay(self.case, official, trial, Path(directory) / 'replay')
        self.assertEqual((result['original'], result['official'], result['trial']), ('15', '123/8', '119/8'))
        self.assertEqual(result['after_trial'], result['official'])
        self.assertEqual(result['original_documents'][0], result['official_documents'][0])
        self.assertNotEqual(result['original_documents'][1], result['official_documents'][1])

    def test_evidence_rejects_swapped_scope_unapproved_quote_and_incorrect_units(self):
        invalid = (
            {'正式更正': ['搬運費', '1.75 元'], '正式依據': self.trial},
            {'正式更正': ['搬運費', '50 元'], '正式依據': self.rejected},
            {'正式更正': ['搬運費', '2.25 公斤']},
            {'正式更正': ['搬運費', '25 元']},
        )
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluation.check({**self.candidate, **changes}, self.case)

    def test_index_selection_rejects_invented_quotes_and_lines_with_two_values(self):
        indexed = {'正式更正': 3, '一次試算': 2}
        result = evaluation.expand_indexed(indexed, self.case)
        self.assertEqual(evaluation.check(result, self.case)[:2], (('搬運費', '2.25'), ('搬運費', '1.75')))
        with self.assertRaises(ValueError):
            evaluation.expand_indexed({**indexed, '一次試算': 10}, self.case)
        with self.assertRaises(ValueError):
            evaluation.check(evaluation.expand_indexed({**indexed, '正式更正': 1}, self.case), self.case)
        another = {**self.case, 'note': self.case['note'].replace('1.75 元，', '1.75 元或 1.55 元，')}
        with self.assertRaises(ValueError):
            evaluation.expand_indexed(indexed, another)

    def test_json_fence_requires_the_whole_response_to_be_a_single_object(self):
        fence = '\x60' * 3
        body = '{"正式更正":2,"一次試算":1}'
        self.assertEqual(evaluation.parse_response(f'{fence}json\n{body}\n{fence}'),
                         ({'正式更正': 2, '一次試算': 1}, True))
        with self.assertRaises(ValueError):
            evaluation.parse_response(f'旁註\n{fence}json\n{body}\n{fence}')
        with self.assertRaises(ValueError):
            evaluation.parse_response(f'{fence}json\n{{"正式更正":1,"正式更正":2}}\n{fence}')
