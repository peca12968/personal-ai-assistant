import unittest
from unittest.mock import patch

from assistant import conversation_reference
from scripts.learning.compare_scoped_turns import original_fields, read_suite, reference_condition


def context(history, question):
    return {'current_request':question, 'recent_conversation':[
        dict(row, message_id=i, truncated=False) for i,row in enumerate(history,1)]}


class PairInputsTests(unittest.TestCase):
    def test_original_fields_keep_source_order_and_ignore_expected_answer(self):
        scene = read_suite('pair_input_comparison')['replacement-in-reverse']
        q,_ = scene['turns'][0]
        ctx = context(scene['history'], q)
        with reference_condition(False, fields_only=True):
            observed = conversation_reference.for_request(ctx)
        self.assertEqual(observed, {'來源訊息':1,'原先欄值':{'校對':'沐秋','裝訂':'葉朗'}})
        self.assertEqual(list(observed['原先欄值']), ['校對','裝訂'])
        self.assertNotIn('方岑', str(observed))
        with reference_condition(True):
            self.assertIsNone(conversation_reference.for_request(ctx))
        self.assertEqual(conversation_reference.for_request(ctx)['交件原文'], '葉朗、方岑')
        ctx['recent_conversation'][0]['truncated'] = True
        self.assertIsNone(original_fields(ctx))
        ctx = context([*scene['history'], *scene['history']], q)
        self.assertIsNone(original_fields(ctx))

    def test_vacancy_survives_multiple_inquiries_until_user_confirms(self):
        scene = read_suite('pair_contact_transfer')['no-volunteer-yet']
        history = list(scene['history'])
        for q,expected in scene['turns']:
            ctx = context(history,q)
            ref = conversation_reference.for_request(ctx)
            self.assertEqual(ref['交件原文'],expected)
            self.assertEqual(ref['撤回訊息'],3)
            history.extend([dict(role='user',content=q),dict(role='assistant',content='景川、子雲')])
        self.assertEqual(ref['待覆訊息'],[5,7])
        view = conversation_reference.describe_pair({**ctx,'本輪接續':ref})
        self.assertIn(scene['turns'][1][0],view)
        self.assertNotIn('景川、子雲',view)

    def test_conflict_missing_scope_or_decision_breaks_chain(self):
        scene = read_suite('pair_input_comparison')['contacted-only']
        q,_ = scene['turns'][0]
        for bad in (q.replace('燈光','控音'), q.replace('還沒收到答覆','他已經答應了'),
                    q.replace('還沒收到答覆','還沒收到答覆，但我已經改派小朱')):
            self.assertIsNone(conversation_reference.for_request(context(scene['history'],bad)))
        history = [*scene['history'],dict(role='user',content='燈光確定是「子雲」。照剛才的兩欄再給我一次。'),
                   dict(role='assistant',content='好。')]
        self.assertIsNone(conversation_reference.for_request(context(history,q)))
        history[-2] = dict(role='user', content=q)
        ctx = context(history,q)
        ctx['recent_conversation'][-2]['truncated'] = True
        self.assertIsNone(conversation_reference.for_request(ctx))

    def test_comparison_rejects_duplicate_inputs_without_opening_any_store(self):
        from scripts.learning import compare_pair_inputs
        with patch.object(compare_pair_inputs.turns,'verify') as regrade:
            with self.assertRaises(ValueError):
                compare_pair_inputs.compare(['a','a','b'])
            regrade.assert_not_called()

    def test_comparison_checks_the_actual_model_and_nonexperimental_context(self):
        from scripts.learning import compare_pair_inputs as study
        reports = [dict(without_reference=(i==0), fields_only=(i==1), suite_name='pair_input_comparison',
                        suite_sha256='suite', selection='weights', entry_point='daily_chat', sources={'engine':'rev'},
                        rows=[{'message_id':1}]) for i in range(3)]
        inputs = [{'current_request':'Q'}, {'current_request':'Q','本輪接續':{'原先欄值':{'一':'青','二':'白'}}},
                  {'current_request':'Q','本輪接續':{'交件原文':'青、白'}}]
        def run():
            with patch.object(study.turns, 'verify', return_value={'total':1}), \
                    patch.object(study.turns,'read_suite',return_value={'s':{'columns':['一','二'],'turns':[['Q','青、白']]}}), \
                    patch.object(study.turns.checks.models.local_models,'read_json', side_effect=reports), \
                    patch.object(study,'Store') as store:
                store.return_value.answer_context.side_effect = [dict(c) for c in inputs]
                return study.compare(['a','b','c'])
        self.assertEqual(set(run()), {'original','fields','completed'})
        inputs[1]['recent_conversation'] = ['不同的前文']
        with self.assertRaises(ValueError):
            run()
        del inputs[1]['recent_conversation']
        reports[2]['selection'] = 'different'
        with self.assertRaises(ValueError):
            run()
