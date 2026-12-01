import json
import unittest

from assistant import local_models
from scripts.learning import train_translation_preference as study


class TranslationPreferenceTests(unittest.TestCase):
    def test_held_choices_switch_positions_and_require_both_answers(self):
        cases = list(study.fixtures.presentations(study.fixtures.HELD, 'recognition'))
        self.assertEqual(len(cases), 56)
        training = {row.chinese for row in study.fixtures.training()}
        self.assertTrue(all(row['chinese'] not in training for row in cases))
        for first, second in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(first['choices'], list(reversed(second['choices'])))
            self.assertEqual((first['expected'], second['expected']), ('甲', '乙'))
            self.assertEqual(first['chinese'], second['chinese'])
        guesses = [{'id':r['id'],'answer':'甲','log_probabilities':{'甲':-1.0,'乙':-2.0}} for r in cases]
        summary = study.recognition_report(cases,guesses)
        self.assertEqual(summary['all'], {'cases':28,'correct_both':0,'correct_presentations':28})

    def test_one_sided_choices_and_cycles_keep_default_then_consistent_choice_can_rescue(self):
        first={'甲':-1.0,'乙':-2.0}
        reverse={'甲':-2.0,'乙':-1.0}
        self.assertEqual(study.paired_winner(first,reverse),0)
        self.assertEqual(study.paired_winner(reverse,first),1)
        self.assertIsNone(study.paired_winner(first,first))
        self.assertIsNone(study.paired_winner({'甲':-1.0,'乙':-1.01},reverse))
        self.assertEqual(study.select_index(3,[(0,1,0),(0,2,1),(1,2,0)],0),0)
        rows=list(study.parent.fixtures.rows(study.parent.fixtures.HELD,'fresh',local_models.select()))
        case = next(row for row in rows if row['id']=='fresh/audio/0-0/translate')
        faithful=json.loads(case['expected'])['translation']
        pool={'id':case['id'],'case':case,'daily_available':True,
              'options':[{'text':'Open the live listening preview now.'},{'text':faithful}]}
        ballot={'id':case['id'],'ballots':[{'a':0,'b':1,'orders':[{'log_probabilities':reverse},
                                                               {'log_probabilities':first}]}]}
        output=study.delivery_report([pool],[ballot])
        self.assertEqual((output['default'],output['selected'],output['rescued'],output['lost']),(0,1,1,0))
