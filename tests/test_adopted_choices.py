import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from assistant import pending_choices as choices
from assistant import response_delivery
from assistant.backup import create_backup, restore_backup
from assistant.engine import Assistant
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from tests.test_pending_choices import LocalDescription


class AdoptedChoiceTests(unittest.TestCase):
    proposal = '封面的色名候選依序是「雨、青」和「雨青」，我還沒決定。'
    question = '請填封面的色名，只寫原文。'

    def context(self, decision, display='收到。', question=None):
        messages = [('user', self.proposal), ('assistant', display), ('user', decision), ('assistant', '了解。')]
        return {'current_request': question or self.question, 'recent_conversation': [
            {'message_id': i, 'role': role, 'content': text, 'truncated': False}
            for i, (role, text) in enumerate(messages, 1)]}

    def test_reference_tracks_the_display_without_changing_literal_characters(self):
        ctx = self.context('第二個正式採用。', '第一個是「雨青」，第二個是「雨、青」。')
        ctx['decision_sources'] = choices.for_request(ctx)
        self.assertEqual(ctx['decision_sources']['交件原文'], '雨、青')
        for row in ctx['recent_conversation'][:3]:
            self.assertIn(row['content'], choices.describe(ctx))
        ctx['decision_sources']['交件原文'] = '雨青'
        self.assertIsNone(choices.describe(ctx))

    def test_unresolved_reference_uses_requested_fallback_or_asks_about_actual_options(self):
        ctx = self.context('剛才那個正式採用。')
        self.assertEqual(choices.for_request(ctx)['交件原文'], '你指的是「雨、青」還是「雨青」？')
        ctx['current_request'] += '若無法分辨，只寫「需確認」。'
        self.assertEqual(choices.for_request(ctx)['交件原文'], '需確認')

    def test_unsupported_decisions_or_conflicting_sources_do_not_supply_a_value(self):
        for ctx in (self.context('第二個也許可以。'), self.context('第二個不採用。'), self.context('第三個正式採用。'),
                    self.context('第二個正式採用。', '第一個是「雨青」，第二個是「月白」。'),
                    self.context('第二個正式採用。', '我推薦其他的顏色。'),
                    self.context('第二個正式採用。', question='請填封底的色名，只寫原文。'),
                    self.context('剛才那個正式採用。', question='封面不要照定案送印。只填色名。'),
                    self.context('剛才那個正式採用。', question=self.question + '若無法分辨，只寫「 」。')):
            with self.subTest(ctx=ctx):
                self.assertIsNone(choices.for_request(ctx))
        for i, change in [(0, {'role': 'assistant'}), (0, {'truncated': True}), (1, {'message_id': 0}),
                          (2, {'role':'assistant'}), (3, {'content':'但是另一個才是正確的。'})]:
            ctx = self.context('第一個正式採用。')
            ctx['recent_conversation'][i].update(change)
            self.assertIsNone(choices.for_request(ctx))

    def test_short_reply_resumes_the_field_in_the_order_actually_asked(self):
        old = self.context('剛才那個正式採用。')
        history = [*old['recent_conversation'],
                   {'role':'user','message_id':5,'truncated':False,'content':old['current_request']},
                   {'role':'assistant','message_id':6,'truncated':False,'content':'你是指「雨青」還是「雨、青」？'}]
        ctx = {'recent_conversation':history, 'current_request':'就第二個。'}
        self.assertEqual(choices.for_request(ctx)['交件原文'], '雨、青')
        for change in ('收到。', '你是指「雨青」還是「藏青」？', '題外話：你是指「雨青」還是「雨、青」？'):
            with self.subTest(change=change):
                history[-1]['content'] = change
                self.assertIsNone(choices.for_request(ctx))

    def test_saved_clarification_replays_sources_and_preserves_the_model_guess(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root / 'original' / 'assistant.sqlite3')
            raw = LocalDescription()
            raw.display_name = '測試用本機模型'
            engine = DailyLocalEngine(raw)
            for decision, clarify in [('剛才那個正式採用。', True), ('第二個正式採用。', False)]:
                sid = store.new_session()
                for row in self.context(decision)['recent_conversation']:
                    store.add_message(sid, row['role'], row['content'])
                a = Assistant(store, engine)
                question = self.question + '若無法分辨，只寫「待確認」。'
                pure = Assistant(store, engine, allow_local_calculation=False, allow_local_evidence=False)
                self.assertNotIn('decision_sources', pure.prepare_context(sid, question))
                result = a.ask(sid, question)
                receipt = response_delivery.read(store, result['id'])
                if not clarify:
                    self.assertIsNone(receipt)
                    self.assertEqual(result['content'], '青，灰')
                    continue
                self.assertEqual(result['content'], '待確認')
                self.assertEqual((receipt['raw_answer'], receipt['method']), ('青，灰', choices.CLARIFICATION_METHOD))
                copy_dir = restore_backup(create_backup(store.path)['path'], root / 'restored')['data_dir']
                copy = Store(Path(copy_dir) / 'assistant.sqlite3')
                self.assertEqual(response_delivery.read(copy, result['id']), receipt)
                with copy.connect() as db:
                    db.execute("UPDATE messages SET content='改選其他項。' WHERE session_id=? AND content=?", (sid, decision))
                with self.assertRaisesRegex(ValueError, '釐清'):
                    response_delivery.read(copy, result['id'])
