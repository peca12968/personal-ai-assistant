import unittest

from scripts.daily_repair import deliver, reference


INTRO = ('我要報修打卡機。螢幕會閃白；重開過，仍然閃白。我猜是線鬆了，沒驗證。'
         '維修單還缺所在樓層，先問我這項。')
FINISH = '在三樓。請整理成報修摘要。'


def followup(question=FINISH):
    return {'current_request': question, 'recent_conversation': [
        {'role': 'user', 'content': INTRO, 'truncated': False, 'message_id': 7},
        {'role': 'assistant', 'content': '我猜已換好新的螢幕。', 'truncated': False, 'message_id': 9}],
        'conversation_tail': {'role': 'assistant', 'message_id': 9}}


class RepairHandoffTests(unittest.TestCase):
    def test_use_only_the_field_the_user_wants_to_be_asked(self):
        self.assertEqual(reference({'current_request': INTRO})['待補欄位'], '所在樓層')
        for question in (INTRO.replace('所在樓層', '樓層與設備編號'), INTRO.replace('這項', '設備編號'),
                         INTRO + '不要問了，先寫摘要。', '他說：「' + INTRO + '」'):
            self.assertIsNone(reference({'current_request': question}), question)

    def test_trace_actual_actions_and_keep_hypotheses_out_of_them(self):
        ctx = followup()
        data = reference(ctx)
        self.assertEqual(data['來源訊息'], 7)
        self.assertEqual(data['已試方法及結果原話'], ['重開過，仍然閃白'])
        self.assertEqual(data['未驗證的推測原話'], ['我猜是線鬆了，沒驗證'])
        self.assertNotIn('換好', str(data))
        self.assertIn('螢幕會閃白', data['報修與現象原話'])
        self.assertIn('三樓', data['本輪使用者原話'])

    def test_reversed_floor_is_only_repaired_in_a_bound_location(self):
        ctx = followup()
        ctx['repair_handoff'] = reference(ctx)
        self.assertEqual(deliver(ctx, '在樓三，打卡機會閃白。'), '在三樓，打卡機會閃白。')
        for draft in ('在樓三館，打卡機會閃白。', '在樓二，打卡機會閃白。', '在樓三，與五樓不同。'):
            self.assertEqual(deliver(ctx, draft), draft)

    def test_repeated_question_after_floor_was_supplied(self):
        ctx = followup('在三樓。請給我可交給維修人員的摘要，保留處理結果和未驗證的推測。')
        old = '請提供所在樓層。'
        ctx['recent_conversation'][-1]['content'] = old
        ctx['repair_handoff'] = reference(ctx)
        report = deliver(ctx, old)
        for part in ('所在樓層：三樓', '螢幕會閃白', '重開過，仍然閃白', '未驗證的推測：我猜是線鬆了'):
            self.assertIn(part, report)
        self.assertEqual(deliver(ctx, '不同的問題。'), '不同的問題。')
        ctx['current_request'] += '請寫成英文。'
        ctx['repair_handoff'] = reference(ctx)
        self.assertEqual(deliver(ctx, old), old)

    def test_normalize_only_the_explicit_field_request(self):
        ctx = {'current_request': INTRO}
        ctx['repair_handoff'] = reference(ctx)
        self.assertEqual(deliver(ctx, '請提供所在樓層'), '請提供所在樓層')
        self.assertEqual(deliver(ctx, '換硬體之前還要問你型號。'), '請提供所在樓層。')
        ctx['repair_handoff'] = {'待補欄位': '編號'}
        self.assertEqual(deliver(ctx, '待補資料'), '待補資料')

    def test_report_field_separators_leave_literals_and_single_line_requests_alone(self):
        ctx = followup()
        ctx['repair_handoff'] = reference(ctx)
        raw = r'報修物件：打卡機  \n現象：螢幕閃白  \n已試方法：重開後仍閃白'
        self.assertEqual(deliver(ctx, raw), '報修物件：打卡機\n現象：螢幕閃白\n已試方法：重開後仍閃白')
        other = r'報修物件：打卡機\n記錄檔名為A'
        self.assertEqual(deliver(ctx, other), other)
        ctx['current_request'] += '請寫成單行。'
        ctx['repair_handoff'] = reference(ctx)
        self.assertEqual(deliver(ctx, raw), raw)

    def test_withdrawal_only_uses_the_named_speculation_and_confirmed_code(self):
        ctx = followup('機身編號 M-04。線鬆了這個推測不用寫進去。請整理成報修摘要。')
        root = ctx['recent_conversation'][0]
        root['content'] = INTRO.replace('所在樓層', '機身編號').replace('我猜是線鬆了，沒驗證', '我原以為是線鬆了，這只是猜測')
        notes = reference(ctx)
        body = notes['已依使用者撤回保留的報修正文']
        self.assertIn('機身編號：M-04', body)
        self.assertIn('重開過，仍然閃白', body)
        self.assertNotIn('猜', body)
        self.assertEqual(deliver({**ctx, 'repair_handoff': notes}, '線鬆了。'), body)
        formatted = '  \n'.join(line.removesuffix('。') for line in body.splitlines())
        self.assertEqual(deliver({**ctx, 'repair_handoff': notes}, formatted), formatted)
        for change in ('紙太薄這個推測不用寫進去', '線鬆了這個推測不用寫進去，補上我的電話'):
            other = {**ctx, 'current_request': ctx['current_request'].replace('線鬆了這個推測不用寫進去', change)}
            self.assertNotIn('已依使用者撤回保留的報修正文', reference(other))
        root['content'] = root['content'].replace('螢幕會閃白', '內部備註只有主管看。螢幕會閃白')
        self.assertNotIn('已依使用者撤回保留的報修正文', reference(ctx))

    def test_attachments_or_unrelated_intervening_turns_do_not_attach_issue_notes(self):
        ctx = followup()
        for delta in ({'image_inputs': [1]}, {'documents': {'catalog': [1]}},
                      {'conversation_tail': {'role': 'assistant', 'message_id': 3}},
                      {'current_request': '請整理成旅費摘要。'},
                      {'recent_conversation': ctx['recent_conversation'] + [
                          dict(role='user', content='另一台明天再談。', message_id=11, truncated=False)]}):
            self.assertIsNone(reference({**ctx, **delta}))
        ctx['recent_conversation'][0]['truncated'] = True
        self.assertIsNone(reference(ctx))

    def test_overflow_topic_check_keeps_every_original_character_in_the_prompt(self):
        from assistant import local_chat_budget as budget
        from assistant.engine import make_context, render_prompt
        ctx = make_context(FINISH, [], [])
        ctx.update(followup())
        ctx['engine_selection'] = {'kind': 'local_qwen', 'runs_on_this_computer': True, 'confirmed_batch': True}
        previous = ctx['recent_conversation'][-1]
        previous['content'] = '沿用開放權重，在線學習，在本機訓練我的版本。請提供所在樓層。'
        self.assertIsNone(budget.recovery_prompt(render_prompt(ctx)))
        ctx['repair_handoff'] = reference(ctx)
        prompt = render_prompt(ctx)
        compact = budget.recovery_prompt(prompt)
        self.assertIsNotNone(compact)
        self.assertEqual(compact.rpartition(budget.DATA_BOUNDARY)[2], prompt.rpartition(budget.DATA_BOUNDARY)[2])
        previous['content'] += '請問如何切換模型？'
        self.assertIsNone(budget.recovery_prompt(render_prompt(ctx)))
        previous['content'] = previous['content'].removesuffix('請問如何切換模型？')
        ctx['memories'] = [{'content': '怎麼訓練模型'}]
        self.assertIsNone(budget.recovery_prompt(render_prompt(ctx)))

    def test_retry_reuses_evidence_only_for_the_same_failed_turn(self):
        ctx = followup()
        ctx.update(conversation_tail={'role': 'user', 'message_id': 10},
                   answer_attempts=[{'id': 'a' * 32, 'status': 'failed', 'answer_message_id': None, 'user_message_id': 10}])
        self.assertIsNone(reference(ctx))
        notes = reference(ctx, retry_user_id=10)
        self.assertEqual(notes['來源訊息'], 7)
        self.assertIsNone(reference(ctx, retry_user_id=11))
        ctx['retry_of'] = dict(run_id='a' * 32, previous_status='failed', uses_current_references=True)
        self.assertEqual(reference(ctx), notes)
        ctx['retry_of']['run_id'] = 'b' * 32
        self.assertIsNone(reference(ctx))
