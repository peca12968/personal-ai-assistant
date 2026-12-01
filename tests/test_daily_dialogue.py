from pathlib import Path
import tempfile
import unittest

from scripts import daily_dialogue as dialogue


class DailyDialogueTests(unittest.TestCase):
    def setUp(self):
        self.previous = [dict(role='user', content='展區有白廳和青廳。', truncated=False)]

    def context(self, q):
        return dict(current_request=q, recent_conversation=self.previous)

    def test_notice_reference_separates_instructions_from_supplied_copy(self):
        for q, source, audience in [
            ('請幫我把「週六 10:30 領取，11：45 結束。」整理成給報名者的通知。',
             '週六 10:30 領取，11：45 結束。', '報名者'),
            ('長話短說。後天校車改走北門，幫我寫成一則可以直接傳給家長的通知。',
             '後天校車改走北門', '家長'),
            ('請整理成給值班同仁的簡短公告：週五櫃台暫停，週六是否恢復仍待確認。',
             '週五櫃台暫停，週六是否恢復仍待確認。', '值班同仁')]:
            with self.subTest(question=q):
                ref = dialogue.notice_reference(self.context(q))
                self.assertEqual((ref['本輪通知原文'], ref['收件對象']), (source, audience))
        for q in ('請翻譯「幫我寫一則給家長的通知：明天改走北門。」',
                  '現在就把明天改走北門的通知傳給家長。', '請寫一則給家長的通知。',
                  '明天改走北門，內部原因不要對外，請寫一則給家長的通知。',
                  '請寫一則給家長的通知：請幫我查附件上的地點。'):
            self.assertIsNone(dialogue.notice_reference(self.context(q)), q)
        q = '請寫一則給同事的通知：明天改走北門。'
        for fields in ({'documents': {'excerpts': [1]}}, {'image_inputs': [1]}):
            self.assertIsNone(dialogue.notice_reference({**self.context(q), **fields}))

    def test_daily_notice_preview_uses_the_current_recipient_and_source(self):
        from assistant.store import Store
        from scripts.daily_expenses import DailyAssistant

        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / 'chat.sqlite3')
            sid = store.new_session()
            store.add_message(sid, 'user', '昨天社團的通知是給家長的。')
            q = '明天排練改到柳廳，請寫成給團員的通知。'
            context = DailyAssistant(store, None).prepare_context(sid, q)
            self.assertEqual(context['current_request'], q)
            self.assertEqual(context['notice_source']['本輪通知原文'], '明天排練改到柳廳')
            self.assertEqual(context['notice_source']['收件對象'], '團員')
            other = DailyAssistant(store, None, default_chat=True).prepare_context(sid, q)
            self.assertNotIn('notice_source', other)

    def test_resume_notice_after_a_matching_location_question(self):
        initial = '請寫一份後天報到的通知給志工。我尚未提供報到地點，請先問我地點，等我回覆再寫。'
        history = [dict(message_id=2, role='user', content=initial, truncated=False),
                   dict(message_id=3, role='assistant', content='請問報到地點在哪裡？', truncated=False)]
        q = '在北棟服務臺報到。現在可以寫給志工了。'
        ctx = dict(current_request=q, recent_conversation=history, conversation_tail={'message_id': 3, 'role': 'assistant'})
        ref = dialogue.notice_reference(ctx)
        self.assertEqual(ref['已提供的通知內容'], '後天在北棟服務臺報到')
        self.assertEqual(ref['日期來源訊息'], 2)
        saved = {**ctx, 'notice_source': ref}
        self.assertEqual(dialogue.restore_notice_day(saved, '在北棟服務臺報到。'), '後天在北棟服務臺報到。')
        for draft in ('明天在北棟服務臺報到', '在南棟服務臺報到', '在北棟服務臺報到，請於八點到。'):
            self.assertEqual(dialogue.restore_notice_day(saved, draft), draft)
        tampered = {**saved, 'notice_source': {**ref, '原訂日期': '今天'}}
        self.assertEqual(dialogue.restore_notice_day(tampered, '在北棟服務臺報到'), '在北棟服務臺報到')
        for change in (dict(current_request=q.replace('志工', '家長')), dict(current_request=q.replace('報到', '取書')),
                       dict(current_request=q.replace('北棟服務臺', '北門或東門')),
                       dict(current_request=q.replace('北棟服務臺', '早上八點')),
                       dict(conversation_tail={'message_id': 5, 'role': 'assistant'}),
                       dict(recent_conversation=[dict(history[0], truncated=True), history[1]]),
                       dict(recent_conversation=[history[0], dict(history[1], content='請問取書地點在哪裡？')])):
            self.assertIsNone(dialogue.notice_reference({**ctx, **change}), change)

    def test_revision_repeats_only_the_current_user_statements(self):
        q = '更正，紅色已售完；藍色剛到貨。金額上限照舊。哪個選項適用？只回名稱。'
        self.assertEqual(dialogue.revision_focus(self.context(q))['本輪使用者更新'],
                         ['更正，紅色已售完；藍色剛到貨', '金額上限照舊'])
        for ctx in (self.context('請翻譯：' + q), self.context('「' + q + '」'),
                    dict(current_request=q, recent_conversation=[]),
                    dict(self.context(q), documents={'catalog':[1]})):
            self.assertIsNone(dialogue.revision_focus(ctx))

    def test_named_topic_recovers_user_facts_and_subsequent_corrections(self):
        q = '回到剛才借書的事。改由妹妹辦理，她沒有帶證。'
        history = []
        for question in ('借書需要學生證。','更新，訪客也能用臨時證。','換個話題。今天天氣如何？'):
            history.append(dict(role='user', message_id=len(history)+1, truncated=False, content=question))
            history.append(dict(role='assistant', message_id=len(history)+1, truncated=False, content='猜測：不必帶證。'))
        ctx = dict(current_request=q, recent_conversation=history, conversation_tail=dict(message_id=6))
        focus = dialogue.resumed_topic(ctx)
        self.assertEqual(focus['話題'], '借書')
        self.assertEqual(focus['先前使用者原話'], [dict(訊息=r['message_id'], 原文=r['content']) for r in history[:4:2]])
        self.assertEqual(focus['本輪接續'], '改由妹妹辦理，她沒有帶證。')
        for change in (dict(current_request='請翻譯「'+q+'」'), dict(conversation_tail=dict(message_id=8)),
                       dict(documents={'catalog':[1]}), dict(current_request=q.replace('借書','旅遊'))):
            self.assertIsNone(dialogue.resumed_topic({**ctx, **change}))
        history[0]['truncated'] = True
        self.assertIsNone(dialogue.resumed_topic(ctx))
        history[0]['truncated'] = False
        history[4]['content'] += '今天要借書嗎？'
        self.assertIsNone(dialogue.resumed_topic(ctx))

    def test_short_names_need_a_user_source_and_a_standalone_conclusion(self):
        q = '請選一處。只回展區名稱。'
        ctx = self.context(q)
        self.assertEqual(dialogue.short_label(ctx,'青廳。'), '青廳')
        self.assertEqual(dialogue.short_label(ctx,q+'\n\n青廳！'), '青廳')
        self.assertEqual(dialogue.short_label(ctx,'白廳已關閉。因此，現在應選青廳。'), '青廳')
        self.assertEqual(dialogue.short_label(self.context('換個話題。'+q),q+'\n青廳。'), '青廳')
        for answer in ('如果今天沒有休館。因此，應選青廳。', '所以，應選白廳或青廳。', '若能訂票就選青廳。','西廳。','白廳或青廳。','青廳。還要核對現場。'):
            self.assertIsNone(dialogue.short_label(ctx,answer))
        self.assertIsNone(dialogue.short_label(self.context('請先解釋。只回展區名稱。'),'青廳。'))
        self.assertIsNone(dialogue.short_label(dict(ctx,recent_conversation=[dict(self.previous[0],truncated=True)]),'青廳。'))

    def test_feasibility_sources_preserve_explicit_capability_and_pending_status(self):
        fact = '東梯能載這個機台，但今天是否開放還未查到'
        ctx = self.context(fact+'。能否運送？')
        focus = dialogue.feasibility_evidence(ctx)
        self.assertNotIn('通行能力的原話', focus)
        self.assertIn('未開放', focus['情況核對'])
        supported = self.context('坡道可讓這個機台直接通過。能否運送？')
        self.assertEqual(dialogue.feasibility_evidence(supported)['通行能力的原話'], ['坡道可讓這個機台直接通過'])
        self.assertEqual(focus['尚未核實的原話'], [fact])
        for q in ('請翻譯：'+ctx['current_request'], '先前有人說過能通過。現在幾點？',
                  '假設通道能讓車通過。能否運送？', '這台設備不一定能載貨。能否運送？',
                  '這台設備不能載貨。能否運送？'):
            self.assertIsNone(dialogue.feasibility_evidence(self.context(q)))
        self.assertIsNone(dialogue.feasibility_evidence(dict(ctx,documents={'catalog':[1]})))
        self.assertIsNone(dialogue.feasibility_evidence(self.context('能否通過？')))

    def test_only_a_complete_requested_choice_can_be_shortened(self):
        ctx = self.context('現在能決定嗎？只回答「通過」、「拒絕」或「待補件」。')
        self.assertEqual(dialogue.short_label(ctx, '待補件。'), '待補件')
        for draft in ('待查。', '原則上通過。', '通過或拒絕。'):
            self.assertIsNone(dialogue.short_label(ctx,draft))

    def test_choice_format_preserves_the_model_decision(self):
        ctx=self.context('兩人同意了嗎？只回「同意」或「不同意」。')
        self.assertEqual(dialogue.short_label(ctx,'不同意。'), '不同意')
        self.assertIsNone(dialogue.short_label(ctx,'尚未確認是否同意。'))
        self.assertIsNone(dialogue.short_label(ctx,'反對。'))

    def test_label_format_before_evidence_preserves_even_a_wrong_model_label(self):
        q = ('請依證據判斷：已完成回完成，未完成回未完成，不清楚回待查。'
             '只回一個標籤。原文：快遞還沒有查詢結果。')
        for raw, label in [('完成。', '完成'), ('未完成！', '未完成'), ('待查.', '待查')]:
            self.assertEqual(dialogue.short_label(self.context(q), raw), label)
        # Formatting must never solve the question or select a different label.
        for raw in ('快遞。', '待查。還需要查詢。', '可能未完成。', '完成？'):
            self.assertIsNone(dialogue.short_label(self.context(q), raw))

    def test_label_instruction_in_a_quote_or_evidence_is_not_a_format_request(self):
        for q in ('請分析這段原文：只回一個標籤。',
                  '完成、未完成、待查是文字資料。原文：只回一個標籤。',
                  '請分析「待查。只回一個標籤。」',
                  '說明這段對話：待查。只回一個標籤。',
                  '待查是標籤。只回一個標籤並解釋原因。',
                  '待查是標籤。只回一個標籤。再說明原因。',
                  '待查是標籤。不要只回一個標籤。'):
            self.assertIsNone(dialogue.short_label(self.context(q), '待查。'))

    def test_a_whole_message_literal_request_only_removes_unrequested_punctuation(self):
        for q in ('請只回覆「完成」但不附標點。', '只輸出「完成」。', '請只回「完成」'):
            self.assertEqual(dialogue.short_label(self.context(q), '完成。'), '完成')
            self.assertIsNone(dialogue.short_label(self.context(q), '未完成。'))
            self.assertIsNone(dialogue.short_label(self.context(q), '完成。請再檢查。'))
        for q in ('請只回覆「完成。」', '請解釋「只輸出完成」是什麼意思。',
                  '若資料齊全，只輸出「完成」。', '只輸出「完成」，並說明原因。'):
            self.assertIsNone(dialogue.short_label(self.context(q), '完成。'))
