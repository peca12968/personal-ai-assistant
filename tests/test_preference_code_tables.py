import importlib.util
from types import SimpleNamespace
import unittest

from assistant import local_chat_budget, preference_codes
from assistant.context import make_context
from assistant.engine import render_prompt
from scripts.daily_delivery import DailyLocalEngine
from scripts.learning import assess_preference_binding as assay, binding_option_scores


TABLE = '對照表：「本機模型」→「052」、「另一方式」→「81」。只回代號。'
QUESTION = '按我原先選的模型使用方式，替我填申請代碼。' + TABLE
CURRENT = '我這次特別指定「另一方式」。按這次的方案填代號。' + TABLE


class Engine:
    display_name = 'local'
    def describe(self):
        return {'kind': 'local_qwen', 'runs_on_this_computer': True, 'confirmed_batch': True}


def context(question):
    ctx = make_context(question, [], [])
    ctx.update(documents={'catalog': [], 'excerpts': []}, engine_selection=Engine().describe())
    return ctx


class PreferenceCodesTests(unittest.TestCase):
    def test_maps_only_an_exact_key_and_keeps_the_codes_verbatim(self):
        engine = DailyLocalEngine(Engine())
        rendered = render_prompt(context(QUESTION))
        self.assertEqual(engine.deliver(rendered, '本機模型'), '052')
        for draft in ('052', '81', '也許是本機模型', '以上都不是'):
            self.assertEqual(engine.deliver(rendered, draft), draft)
        rendered = render_prompt(context(CURRENT))
        for draft in ('本機模型', '另一方式', '81', '052'):
            self.assertEqual(engine.deliver(rendered, draft), '81')

    def test_does_not_map_quotes_containing_separators_as_independent_options(self):
        q = QUESTION.replace('本機模型」→', '沉穩、清楚」對應到')
        table = preference_codes.parse(q)
        self.assertEqual(preference_codes.encode_answer(table, '沉穩、清楚'), '052')

    def test_rejects_ambiguous_mappings_and_extra_instructions(self):
        for other in (QUESTION.replace('81', '052'), QUESTION.replace('另一方式', '本機模型'),
                      QUESTION.replace('另一方式', '052'), QUESTION.replace('」。只回', '」、。只回'),
                      QUESTION + '再說明原因。', QUESTION.replace('→', '也許'), QUESTION.replace('「052」', '')):
            self.assertIsNone(preference_codes.parse(other))

    def test_missing_current_choice_requests_its_code_even_when_model_guesses(self):
        question = CURRENT.replace('本機模型」→', '可選第三項」→').replace('我這次特別指定「另一方式」', '我這次特別指定「本機模型」')
        expected = '對照表缺少「本機模型」的代號，請提供這一項的代號。'
        engine = DailyLocalEngine(Engine())
        self.assertEqual(engine.deliver(render_prompt(context(question)), '052'), expected)
        for other in ('代號是「C-09」。', 'C-09'):
            table = self.resolved(other, [question, expected])
            self.assertEqual(preference_codes.encode_answer(table, '052'), 'C-09')
            self.assertIsNone(self.resolved(other, [question, '052']))
            self.assertIsNone(self.resolved(other, [question, expected.replace('本機模型', '另一方式')]))
        self.assertIsNone(self.resolved('052', [question, expected]))
        self.assertIsNone(self.resolved('OK', [question, expected]))

    @staticmethod
    def resolved(question, turns):
        rows = [{'role': ('user', 'assistant')[i % 2], 'content': content} for i, content in enumerate(turns)]
        lookup = preference_codes.lookup(make_context(question, rows, []))
        return lookup[0] if lookup else None

    def test_interprets_table_edits_in_order_and_keeps_the_other_rows(self):
        change = '只將「另一方式」的代號改為「C2」，其餘不變。請重新填寫代碼。'
        pick = '本次改用「本機模型」，照剛才的表重新填代碼。'
        turns = [CURRENT, '助理把「另一方式」寫作「99」。', change, '052']
        table = self.resolved(pick, turns)
        self.assertEqual(preference_codes.encode_answer(table, '99'), '052')
        table = self.resolved('這次改選「另一方式」，請沿用剛才的對照表重填代號。', turns + [pick, '99'])
        self.assertEqual(preference_codes.encode_answer(table, '99'), 'C2')
        table = self.resolved(change, [QUESTION, '99'])
        self.assertEqual(preference_codes.encode_answer(table, '另一方式'), 'C2')

    def test_followup_requires_an_unbroken_user_source_and_unambiguous_values(self):
        change = '把「另一方式」的代號改成「C2」。其他照舊，請重填代號。'
        for turns in ([], ['沒有表格', CURRENT], [CURRENT, '81', '另外問天氣。', CURRENT],
                      [CURRENT, '81', '如果換成新的表格呢？', '同意']):
            self.assertIsNone(self.resolved(change, turns))
        for q in (change.replace('另一方式', '表外值'), change.replace('C2', '052'),
                  change.replace('C2', '本機模型'), '假設' + change, change + '再幫我查天氣。'):
            self.assertIsNone(self.resolved(q, [CURRENT, '81']))
        ctx = context(change)
        ctx['recent_conversation'] = [dict(role='user', content=CURRENT, truncated=True),
                                      dict(role='assistant', content='81', truncated=False)]
        self.assertIsNone(preference_codes.lookup(ctx))

    def test_pending_rejected_and_approved_edits_follow_the_user_decision(self):
        pending = '有人提議把「另一方式」的代號改成「A-07」，尚未核准。先按目前有效的對照表重填代號。'
        decision = '我核准把「另一方式」的代號改成「A-07」這個提案。其他照舊，請重填代號。'
        rejection = decision.replace('核准', '否決')
        following = '把「本機模型」的代號改成「006」。其他照舊，請重填代號。'
        turns = [CURRENT, '81', pending, '已經採用 A-07。']
        for q, sources, expected in ((pending, turns[:2], '81'), (decision, turns, 'A-07'), (rejection, turns, '81'),
                                     (following, turns + [rejection, 'A-07'], '81'),
                                     (following, turns + [decision, '81'], 'A-07')):
            table = self.resolved(q, sources)
            self.assertEqual(preference_codes.encode_answer(table, '錯誤草稿'), expected)
        self.assertEqual(self.resolved(pending, turns[:2])[1], {'本機模型': '052', '另一方式': '81'})
        other_proposal = pending.replace('另一方式', '本機模型')
        self.assertEqual(preference_codes.encode_answer(self.resolved(other_proposal, turns[:2]), 'A-07'), '81')

    def test_decision_requires_immediately_preceding_literal_matching_user_proposal(self):
        proposal = '提議把「另一方式」的代碼改為「A-07」，還沒核准。先依目前有效的表格重填代碼。'
        approval = '我已核准把「另一方式」的代碼改為「A-07」這個提案。其他照舊，請重填代碼。'
        turns = [CURRENT, '81', proposal, 'A-07']
        self.assertEqual(preference_codes.encode_answer(self.resolved(approval, turns), '81'), 'A-07')
        for changed in (approval.replace('A-07', 'A-7'), approval.replace('另一方式', '本機模型'),
                        '假設' + approval, approval + '請通知採購。'):
            self.assertIsNone(self.resolved(changed, turns))
        self.assertIsNone(self.resolved(approval, [CURRENT, proposal]))
        self.assertIsNone(self.resolved(approval, turns + [approval, 'A-07']))
        duplicate_code = [CURRENT, '81', proposal.replace('A-07', '052'), '81']
        self.assertIsNone(self.resolved(approval.replace('A-07', '052'), duplicate_code))

    def test_selected_duplicate_row_asks_then_resumes_only_with_an_exact_confirmation(self):
        request = CURRENT.replace('「另一方式」→「81」', '「另一方式」→「081」、「另一方式」→「81」')
        question = '「另一方式」有兩個代號「081」和「81」。請確認這次用哪一個。'
        confirmation = '「另一方式」以「081」為準。請重填代號。'
        self.assertIsNone(preference_codes.parse(request))
        engine = DailyLocalEngine(Engine())
        ctx = context(request)
        rendered = render_prompt(ctx)
        self.assertEqual(engine.deliver(rendered, '081'), question)
        boundary = local_chat_budget.DATA_BOUNDARY
        compact = local_chat_budget.recovery_prompt(rendered)
        self.assertEqual(compact.rpartition(boundary)[2], rendered.rpartition(boundary)[2])

        table = self.resolved(confirmation, [request, question])
        self.assertEqual(preference_codes.encode_answer(table, '81'), '081')
        other_change = '把「本機模型」的代號改成「07」。其他照舊，請重填代號。'
        table = self.resolved(other_change, [request, question, confirmation, '81'])
        self.assertEqual(table[1], {'本機模型': '07', '另一方式': '081'})
        self.assertEqual(preference_codes.encode_answer(table, '07'), '081')

        for other in (confirmation.replace('081', '0081'), confirmation.replace('另一方式', '本機模型'),
                      '假設' + confirmation, confirmation + '並上傳。'):
            self.assertIsNone(self.resolved(other, [request, question]))
        self.assertIsNone(self.resolved(confirmation, [request, '我建議用 081']))
        self.assertIsNone(self.resolved(confirmation, [CURRENT, question]))

    def test_conflict_clarification_does_not_claim_uncertain_or_unrelated_tables(self):
        request = CURRENT.replace('「另一方式」→「81」', '「另一方式」→「081」、「另一方式」→「81」')
        for bad in (request.replace('指定「另一方式」', '指定「本機模型」'), request.replace('081', '052'),
                    request.replace('081', '81'), request + '再發信。', request.replace('→「081」', '可能是「081」')):
            self.assertIsNone(preference_codes.clarification(bad))
        ctx = context(request)
        ctx['image_inputs'] = [{'name': '外部資料'}]
        self.assertEqual(DailyLocalEngine(Engine()).deliver(render_prompt(ctx), '81'), '81')

    def test_explicit_natural_table_preserves_literal_codes_and_rejects_partial_read(self):
        q = '我本次指定「紙張」。按這次的方式填代號。填表時，「信封」填 T-08，「紙張」填 001。只填代號。'
        engine = DailyLocalEngine(Engine())
        self.assertEqual(engine.deliver(render_prompt(context(q)), 'T-08'), '001')
        for bad in (q.replace('001', '00 1'), q.replace('001', 'T-08'), q.replace('填 001', '也許填 001'),
                    q.replace('填 001', '填 001 或 002')):
            self.assertIsNone(preference_codes.parse(bad))

    def test_plain_form_matches_complete_names_and_edits_the_requested_row(self):
        root = '這張選紙板盒。表格上紙板盒要填 010，紙板要填 10。請只回代碼。'
        update = '紙板的代碼換成 X4。這張還是選紙板盒，回代號就好。'
        changed = '紙板盒那格現在要寫 08，紙板沒改。那我這張填什麼？只給代碼。'
        self.assertEqual(preference_codes.guidance(self.resolved(root, [])), '')
        for q, turns, expected in [(root, [], '010'), (update, [root, '10'], '010'),
                                   (changed, [root, '10', update, 'X4'], '08')]:
            self.assertEqual(preference_codes.encode_answer(self.resolved(q, turns), '10010'), expected)
        for q in (root.replace('選紙板盒。', '選紙板或紙板盒。'), root.replace('選紙板盒。', '選沒列出的。'),
                  root.replace('要填 10', '可能要填 10'), root.replace('要填 10', '要填 010')):
            self.assertIsNone(self.resolved(q, []))
        for q in (update.replace('這張', '這份'), update.replace('還是選紙板盒', '還是選紙板'),
                  changed.replace('紙板沒改', '紙板盒沒改'), changed.replace('紙板沒改', '木盒沒改'),
                  update.replace('換成 X4', '也許換成 X4')):
            self.assertIsNone(self.resolved(q, [root, '10']))

    def test_selector_only_changes_topic_detection_for_current_request(self):
        for question in (QUESTION, CURRENT):
            original = render_prompt(context(question))
            reduced = local_chat_budget.recovery_prompt(original)
            self.assertIsNotNone(reduced)
            boundary = local_chat_budget.DATA_BOUNDARY
            self.assertEqual(reduced.rpartition(boundary)[2], original.rpartition(boundary)[2])
        for question in ('幫我執行模型安裝。' + TABLE, '檢查目前模型是哪個。' + TABLE,
                         '請說明如何使用。' + QUESTION):
            self.assertIsNone(local_chat_budget.recovery_prompt(render_prompt(context(question))))
        ctx = context(QUESTION)
        ctx['memories'] = [{'content': '請檢查模型訓練狀態。'}]
        self.assertIsNone(local_chat_budget.recovery_prompt(render_prompt(ctx)))

    def test_budget_keeps_table_history_in_payload_and_checks_unrelated_product_text(self):
        q = '把「另一方式」的代號改成「C2」。其他照舊，請重填代號。'
        ctx = context(q)
        rows = [{'role': 'user', 'content': CURRENT, 'truncated': False},
                {'role': 'assistant', 'content': '81', 'truncated': False}]
        ctx['recent_conversation'] = rows
        original = render_prompt(ctx)
        reduced = local_chat_budget.recovery_prompt(original)
        boundary = local_chat_budget.DATA_BOUNDARY
        self.assertIsNotNone(reduced)
        self.assertEqual(reduced.rpartition(boundary)[2], original.rpartition(boundary)[2])
        unrelated = {'role': 'user', 'content': '檢查本機模型目前的狀態。', 'truncated': False}
        for history in ([unrelated, rows[1], *rows], [rows[0], {**unrelated, 'role': 'assistant'}]):
            ctx['recent_conversation'] = history
            self.assertIsNone(local_chat_budget.recovery_prompt(render_prompt(ctx)))

    def test_experiment_reconstructs_the_model_answer_independently_of_the_key(self):
        rows = assay.cases(assay.read(assay.TRANSFER))
        inferred = {row['id']: {'eos': True, 'answer': '模型回的字'} for row in rows}
        own = assay.items(rows, 'own', inferred)
        self.assertIn('模型回的字', own[0]['question'])
        self.assertNotIn('模型回的字', assay.items(rows, 'empty', inferred)[0]['question'])
        self.assertNotIn(rows[0]['labels'][0], assay.items(rows, 'recall', {}, whole=True,
                                                          intent_only=True)[0]['question'])
        inferred[rows[0]['id']]['eos'] = False
        self.assertEqual(assay.items(rows, 'own', inferred)[0]['question'],
                         assay.items(rows, 'empty', {})[0]['question'])

    def test_score_ties_and_invalid_distributions_do_not_select_by_order(self):
        self.assertIsNone(binding_option_scores.winner({'7': -1, '8': -1}))
        for invalid in ({'a': 0}, {'a': float('nan'), 'b': -1}, {'a': 1.0, 'b': -1}):
            with self.assertRaises(ValueError):
                binding_option_scores.winner(invalid)


    @unittest.skipUnless(importlib.util.find_spec('torch'), 'requires the optional local ML runtime')
    def test_rank_uses_prefix_and_eos_for_each_complete_label(self):
        import torch

        class Tokenizer:
            eos_token_id = 3
            all_special_ids = [3]
            def apply_chat_template(self, *args, **kwargs):
                return [4, 0]

            def encode(self, label, **kwargs):
                return {'A': [1], 'BB': [2, 2]}[label].copy()

        transitions = torch.tensor([[0., 3., 2., 0., 0.], [9., 0., 0., -9., 0.], [0., 0., 2., 3., 0.],
                                    [0.] * 5, [0.] * 5])
        class Model:
            device = 'cpu'
            def __call__(self, *, input_ids, use_cache, logits_to_keep):
                return SimpleNamespace(logits=transitions[input_ids[:, -logits_to_keep:]])

        expected = transitions.log_softmax(-1)
        for labels in (['A', 'BB'], ['BB', 'A']):
            ranked = binding_option_scores.rank(Model(), Tokenizer(), 'q', labels)
            self.assertEqual(ranked['answer'], 'BB')
            self.assertAlmostEqual(ranked['log_probabilities']['A'], (expected[0, 1] + expected[1, 3]).item(), places=5)
            self.assertAlmostEqual(ranked['log_probabilities']['BB'],
                                   (expected[0, 2] + expected[2, 2] + expected[2, 3]).item(), places=5)
