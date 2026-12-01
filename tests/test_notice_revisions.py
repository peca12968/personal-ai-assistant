from pathlib import Path
import tempfile
import unittest

from assistant import backup, response_delivery
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from scripts.daily_expenses import DailyAssistant

from scripts.daily_dialogue import notice_reference, revised_notice_delivery


SOURCE = '請寫一則給站長的通知。對外可用：「週四領件改到梅廳。」內部備註：「備用點是松門。」'
EDIT = '收件人改為住戶，日期改到週日，其他照舊。新版請稱呼收件人。'


def context(question, messages=()):
    rows = [dict(message_id=index, role=role, content=text, truncated=False)
            for index, (role, text) in enumerate(messages, 1)]
    tail = {key: rows[-1][key] for key in ('message_id', 'role')} if rows else None
    return dict(current_request=question, recent_conversation=rows, conversation_tail=tail)


class NoticeRevisionTests(unittest.TestCase):
    def test_requested_greeting_must_address_the_recipient(self):
        from scripts.learning.compare_notice_rewrites import assess

        case = dict(required=['選手', '報到'], forbidden=[], audience='選手', require_salutation=True)
        review = assess(case, '明天選手到北門報到')
        self.assertTrue(review['matches_terms'])
        self.assertFalse(review['meets_requirements'])
        self.assertTrue(assess(case, '選手您好，明天到北門報到。')['meets_requirements'])

    def test_chat_saves_raw_draft_separately_and_restores_latest_revision(self):
        class WrongDraft:
            display_name = 'synthetic'

            def describe(self):
                return {'parameter_version': 'fixture'}

            def answer(self, prompt, cancel=None):
                return '站長您好，去松門。'

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            engine = DailyLocalEngine(WrongDraft())
            store = Store(folder / 'chat.sqlite3')
            sid = store.new_session()
            app = DailyAssistant(store, engine)
            self.assertEqual(app.ask(sid, SOURCE)['content'], '站長您好，週四領件改到梅廳。')
            revised = app.ask(sid, EDIT)
            self.assertEqual(revised['content'], '住戶您好，週日領件改到梅廳。')
            path = backup.create_backup(store.path)['path']
            backup.restore_backup(path, folder / 'restored')
            restored = Store(folder / 'restored' / 'assistant.sqlite3')
            self.assertEqual(response_delivery.read(restored, revised['id'])['raw_answer'], '站長您好，去松門。')
            reply = DailyAssistant(restored, engine).ask(sid, '日期改為明天，其他照舊。請給我新版通知。')
            self.assertEqual(reply['content'], '住戶您好，明天領件改到梅廳。')

    def test_public_copy_wins_over_wrong_draft_and_internal_note(self):
        first = context(SOURCE)
        next_turn = context(EDIT, [('user', SOURCE), ('assistant', '站長您好，週四領件改到松門。')])
        for ctx, audience, day in [(first, '站長', '週四'), (next_turn, '住戶', '週日')]:
            reference = notice_reference(ctx)
            self.assertEqual(reference['新版收件人'], audience)
            body = day + '領件改到梅廳。'
            self.assertEqual(reference['新版對外正文'], body)
            self.assertNotIn('松門', str(reference))
            ctx['notice_source'] = reference
            self.assertEqual(revised_notice_delivery(ctx, '去松門。'), audience + '您好，' + body)
            draft = '各位' + audience + '好！' + body
            self.assertEqual(revised_notice_delivery(ctx, draft), draft)
            heading = '給' + audience + '的通知\n' + body
            expected = heading if ctx is first else audience + '您好，' + body
            self.assertEqual(revised_notice_delivery(ctx, heading), expected)
            ctx['notice_source'] = {**reference, '新版對外正文': '偽造'}
            self.assertEqual(revised_notice_delivery(ctx, draft), draft)

    def test_contiguous_changes_keep_latest_audience_and_date(self):
        messages = [('user', SOURCE), ('assistant', '週四領件改到梅廳。'),
                    ('user', EDIT), ('assistant', '住戶您好，週日領件改到梅廳。')]
        ctx = context('日期改為下週三，其他照舊。請給我新版通知。', messages)
        ref = notice_reference(ctx)
        self.assertEqual((ref['新版收件人'], ref['新版對外正文'], ref['通知原文來源訊息']),
                         ('住戶', '下週三領件改到梅廳。', 1))
        for addition in ([('user', '另一件事明天再說。'), ('assistant', '好。')],
                         [('user', '改給學生。'), ('assistant', '是指哪一則通知？')]):
            self.assertIsNone(notice_reference(context(EDIT, messages + addition)))
        for change in ({'documents': {'catalog': [1]}}, {'image_inputs': [1]},
                       {'conversation_tail': {'role': 'assistant', 'message_id': 2}}):
            self.assertIsNone(notice_reference({**ctx, **change}))
        ctx['recent_conversation'][0]['truncated'] = True
        self.assertIsNone(notice_reference(ctx))

    def test_conflicting_or_ambiguous_edits_do_not_make_up_a_revision(self):
        history = [('user', SOURCE), ('assistant', '好的。')]
        for question in (EDIT + '請另加聯絡人。', EDIT.replace('收件人。', '會員。'),
                         EDIT.replace('住戶', '志工或住戶'), EDIT.replace('其他照舊', '日期改成週六')):
            self.assertIsNone(notice_reference(context(question, history)), question)
        for body in ('週四領件，週六還件。', '隔天領件。', '週四、五可以領件。'):
            self.assertIsNone(notice_reference(context(EDIT, [('user', SOURCE.replace('週四領件改到梅廳。', body)),
                                                             history[1]])))

    def test_replace_existing_salutation_without_changing_a_named_actor(self):
        source = SOURCE.replace('週四領件改到梅廳。', '各位站長您好，週四到梅廳向站長領件。')
        ctx = context(EDIT, [('user', source), ('assistant', '收到。')])
        ref = notice_reference(ctx)
        self.assertEqual(ref['新版對外正文'], '週日到梅廳向站長領件。')
        self.assertEqual(revised_notice_delivery({**ctx, 'notice_source': ref}, '站長您好。'),
                         '住戶您好，週日到梅廳向站長領件。')

    def test_named_event_changes_only_its_own_date_in_either_order(self):
        for body, expected in [('週四在松廳報到，週五在泉館登記。', '週四在松廳報到，後天在泉館登記。'),
                               ('週五在泉館登記；週四在松廳報到。', '後天在泉館登記；週四在松廳報到。')]:
            def revise(text, question):
                source = '請寫一則給志工的通知：' + text
                return notice_reference(context(question, [('user', source), ('assistant', '志工您好，' + text)]))
            q = '改寄給會員；把登記移到後天，報到維持原訂。請給我完整通知。'
            ref = revise(body, q)
            self.assertEqual((ref['新版收件人'], ref['新版對外正文']), ('會員', expected))
            self.assertIsNone(revise(body.replace('報到', '登記'), q))
            self.assertIsNone(revise(body.replace('在泉館登記', '在泉館取消登記'), q))
            self.assertIsNone(revise(body, q.replace('報到維持原訂', '費用維持原訂')))
