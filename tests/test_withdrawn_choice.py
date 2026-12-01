from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from assistant import pending_choices, response_delivery
from assistant.backup import create_backup, restore_backup
from assistant.engine import Assistant
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from tests.test_pending_choices import LocalDescription


ORIGINAL = '「青冊」的留存編號正式登錄成「A-01」。'
WITHDRAWAL = '我已撤回「青冊」的留存編號。有人提議「青冊」的留存編號改成「A01」，尚未核准。'
REQUEST = '請填「青冊」的留存編號。如果尚未確認，只問這一項。'
CLARIFICATION = '請確認「青冊」這次的留存編號要填什麼？'


class WithdrawnChoiceTests(unittest.TestCase):
    def history(self):
        return [{'role': role, 'message_id': index, 'content': text, 'truncated': False}
                for index, (role, text) in enumerate(
                    [('user', ORIGINAL), ('assistant', '好。'), ('user', WITHDRAWAL),
                     ('assistant', '先用 A01。')], start=1)]

    def test_question_requires_full_scope_and_an_unresolved_proposal(self):
        rows = self.history()
        context = {'current_request': REQUEST, 'recent_conversation': rows}
        self.assertEqual(pending_choices.for_request(context)['交件原文'], CLARIFICATION)
        for request in ('請填「青冊」的留存編號。', '請填「青冊」的留存編號。只寫原值。'):
            self.assertEqual(pending_choices.for_request({**context, 'current_request': request})['交件原文'],
                             CLARIFICATION)
        same_value = [*rows[:2], {**rows[2], 'content': WITHDRAWAL.replace('「A01」', '「A-01」')}, rows[3]]
        self.assertEqual(pending_choices.for_request({**context, 'recent_conversation': same_value})['交件原文'], CLARIFICATION)
        for update in (WITHDRAWAL.replace('尚未核准', '已經核准'),
                       WITHDRAWAL.replace('「青冊」', '「青冊附本」'),
                       WITHDRAWAL.replace('留存編號改成', '領取編號改成'),
                       WITHDRAWAL + '我另選「試算件」。', '引述：' + WITHDRAWAL):
            changed = [*rows[:2], {**rows[2], 'content': update}, rows[3]]
            self.assertIsNone(pending_choices.for_request({**context, 'recent_conversation': changed}))
        self.assertIsNone(pending_choices.for_request({**context, 'image_inputs': [1]}))
        self.assertIsNone(pending_choices.for_request({**context, 'documents': {'catalog': [1]}}))
        self.assertIsNone(pending_choices.for_request({**context, 'current_request': REQUEST + '還要上傳。'}))
        self.assertIsNone(pending_choices.for_request({**context, 'recent_conversation': [
            *rows[:3], {**rows[3], 'truncated': True},
        ]}))

    def test_separate_withdrawal_and_proposal_require_uninterrupted_user_sources(self):
        withdrawal, proposal = WITHDRAWAL.split('。', 1)
        rows = self.history()
        rows[2]['content'] = withdrawal + '。'
        ctx = {'current_request': REQUEST, 'recent_conversation': rows}
        root = pending_choices.for_request(ctx)
        self.assertEqual(root['採用來源'], [1, 3])
        self.assertEqual(root['交件原文'], CLARIFICATION)
        rows = [*rows, {'role': 'user', 'message_id': 5, 'content': proposal, 'truncated': False},
                {'role': 'assistant', 'message_id': 6, 'content': '先用 A01。', 'truncated': False}]
        ctx['recent_conversation'] = rows
        source = pending_choices.for_request(ctx)
        self.assertEqual(source['採用來源'], [1, 3, 5])
        self.assertEqual(source['根據撤回訊息'], 3)
        self.assertEqual(source['另述的提案訊息'], 5)
        self.assertEqual(source['交件原文'], CLARIFICATION)
        self.assertIn('使用者的待核准提案 #5', pending_choices.describe({**ctx, 'decision_sources': source}))
        assistant_only = [*rows[:2], {**rows[2], 'role': 'assistant'}, *rows[3:]]
        self.assertEqual(pending_choices.for_request({**ctx, 'recent_conversation': assistant_only})['交件原文'],
                         'A-01')
        for index, changed in [(4, {'truncated': True}),
                               (4, {'content': proposal.replace('尚未核准', '已正式核准')}),
                               (4, {'content': proposal.replace('留存編號', '存放時間')})]:
            altered = [{**row, **changed} if i == index else row for i, row in enumerate(rows)]
            self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': altered}))

    def test_restored_ask_revalidates_original_and_withdrawal_independent_of_model_guess(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root / 'original' / 'assistant.sqlite3')
            sid = store.new_session()
            for row in self.history():
                store.add_message(sid, row['role'], row['content'])
            raw = LocalDescription()
            raw.display_name = '測試用本機模型'
            engine = DailyLocalEngine(raw)
            pure = Assistant(store, engine, allow_local_calculation=False, allow_local_evidence=False)
            self.assertNotIn('decision_sources', pure.prepare_context(sid, REQUEST))
            answer = Assistant(store, engine).ask(sid, REQUEST)
            self.assertEqual(answer['content'], CLARIFICATION)
            receipt = response_delivery.read(store, answer['id'])
            self.assertEqual(receipt['raw_answer'], '青，灰')
            self.assertEqual(receipt['method'], pending_choices.CLARIFICATION_METHOD)
            copied = restore_backup(create_backup(store.path)['path'], root / 'restored')
            copy = Store(Path(copied['data_dir']) / 'assistant.sqlite3')
            saved = copy.answer_context(answer['id'])
            self.assertIn(WITHDRAWAL, pending_choices.describe(saved))
            self.assertEqual(response_delivery.read(copy, answer['id']), receipt)
            with copy.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (WITHDRAWAL.replace('尚未核准', '正式生效'), sid, WITHDRAWAL))
            with self.assertRaisesRegex(ValueError, '釐清'):
                response_delivery.read(copy, answer['id'])


    def test_confirmed_value_uses_exact_item_and_user_source_after_other_edit(self):
        original = '「青冊」的留存編號原定為「007」。「青冊附件」的留存編號原定為「007」。'
        updated = '我已核准「青冊附件」的留存編號改為「070」。'
        question = '請填「青冊」的留存編號。只回原值。'
        history = [{'message_id': 1, 'role': 'user', 'content': original, 'truncated': False},
                   {'message_id': 2, 'role': 'assistant', 'content': '兩冊都是 070。', 'truncated': False},
                   {'message_id': 3, 'role': 'user', 'content': updated, 'truncated': False}]
        context = {'current_request': question, 'recent_conversation': history}
        retained = pending_choices.for_request(context)
        self.assertEqual((retained['有效訊息'], retained['交件原文']), (1, '007'))
        changed = pending_choices.for_request({**context, 'current_request': question.replace('「青冊」', '「青冊附件」')})
        self.assertEqual((changed['有效訊息'], changed['交件原文']), (3, '070'))
        for text in (updated.replace('核准', '提議'), updated.replace('留存編號', '存放地'),
                     updated.replace('青冊附件', '青冊備品'), updated + '另有一案。'):
            altered = [*history[:2], {**history[2], 'content': text}]
            self.assertIsNone(pending_choices.for_request({**context, 'recent_conversation': altered}))
        self.assertIsNone(pending_choices.for_request({**context, 'documents': {'catalog': [1]}}))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root/'original/assistant.sqlite3')
            sid = store.new_session()
            for row in history:
                store.add_message(sid, row['role'], row['content'])
            raw = LocalDescription()
            raw.display_name = '測試用本機模型'
            assistant = Assistant(store, DailyLocalEngine(raw))
            first = assistant.ask(sid, question)
            self.assertEqual(first['content'], '007')
            receipt = response_delivery.read(store, first['id'])
            self.assertEqual(receipt['method'], pending_choices.CONFIRMED_METHOD)
            self.assertEqual(receipt['raw_answer'], '青，灰')
            archive = create_backup(store.path)['path']
            copied = restore_backup(archive, root/'restored')
            copy = Store(Path(copied['data_dir'])/'assistant.sqlite3')
            self.assertEqual(response_delivery.read(copy, first['id']), receipt)
            self.assertIn('有效的使用者原句 #1', pending_choices.describe(copy.answer_context(first['id'])))
            with copy.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (original.replace('007', '008', 1), sid, original))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(copy, first['id'])


    def test_explicitly_unsettled_value_does_not_require_an_old_value(self):
        unresolved = '我本次尚未確認「青冊」的留存編號。'
        proposal = '有人提議「青冊」的留存編號改成「A01」，尚未核准。'
        history = [{'message_id': 2, 'role': 'user', 'content': unresolved, 'truncated': False},
                   {'message_id': 3, 'role': 'assistant', 'content': '已填。', 'truncated': False}]
        ctx = {'current_request': REQUEST, 'recent_conversation': history}
        self.assertEqual(pending_choices.for_request(ctx)['採用來源'], [2])
        history.append({'message_id': 4, 'role': 'user', 'content': proposal, 'truncated': False})
        choice = pending_choices.for_request(ctx)
        self.assertEqual(choice['採用來源'], [2, 4])
        self.assertEqual(pending_choices.for_request({**ctx, 'current_request': '請填「青冊」的留存編號。'}), choice)
        self.assertEqual(choice['交件原文'], CLARIFICATION)
        self.assertIn('使用者尚未定案 #2', pending_choices.describe({**ctx, 'decision_sources': choice}))
        for declaration in ('在草稿中有人寫：' + unresolved,
                            unresolved.replace('青冊', '青冊附件'), unresolved.replace('本次', '上次')):
            rows = [{**history[0], 'content': declaration}, *history[1:]]
            self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': rows}))
        for text in (proposal.replace('青冊', '別冊'), proposal.replace('尚未核准', '已核准'),
                     proposal + '現在改用正式值。'):
            rows = [*history[:2], {**history[2], 'content': text}]
            self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': rows}))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root/'original/assistant.sqlite3')
            sid = store.new_session()
            for row in history:
                store.add_message(sid,row['role'],row['content'])
            raw = LocalDescription()
            raw.display_name = '測試用本機模型'
            answer = Assistant(store, DailyLocalEngine(raw)).ask(sid, REQUEST)
            self.assertEqual(answer['content'], CLARIFICATION)
            original = response_delivery.read(store, answer['id'])
            restored = restore_backup(create_backup(store.path)['path'], root/'restored')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            self.assertEqual(response_delivery.read(copy, answer['id']), original)
            with copy.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (unresolved.replace('尚未確認', '已確認'), sid, unresolved))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(copy, answer['id'])

    def test_pending_replacement_keeps_the_confirmed_value_in_scope(self):
        proposal = '有人提議「青冊」的留存編號改成「A01」，尚未核准。'
        rows = self.history()
        rows[2]['content'] = proposal
        ctx = {'current_request': '請填「青冊」的留存編號。只寫原值。', 'recent_conversation': rows}
        source = pending_choices.for_request(ctx)
        self.assertEqual(source['採用來源'], [1, 3])
        self.assertEqual(source['有效原句'], ORIGINAL)
        self.assertEqual(source['交件原文'], 'A-01')
        self.assertIn('使用者的待核准提案 #3', pending_choices.describe({**ctx, 'decision_sources': source}))
        other = {**rows[0], 'message_id': 5, 'content': ORIGINAL.replace('青冊', '青冊附本')}
        for text in (other['content'], proposal.replace('青冊', '青冊附本')):
            interleaved = [*rows, {**other, 'content': text}]
            self.assertEqual(pending_choices.for_request({**ctx, 'recent_conversation': interleaved}), source)
        for text in ('我又改了一些資料。', '我已撤回「青冊」的留存編號。'):
            interleaved = [*rows, {**other, 'content': text}]
            self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': interleaved}))
        for text in (proposal.replace('青冊', '青冊附件'), proposal.replace('尚未核准', '早已核准'),
                     proposal + '原先紀錄取消。'):
            self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': [
                *rows[:2], {**rows[2], 'content': text}, rows[3],
            ]}))
        for title in ('舊稿中寫的是', '有人猜'):
            older = {**rows[0], 'content': title + ORIGINAL}
            self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': [older, *rows[1:]]}))

    def test_conflicting_formal_records_bind_the_immediate_choice_after_restore(self):
        conflict = '「青冊」的留存編號有兩份都還有效的記載，分別是「A-01」與「A01」，目前沒有指定採哪份。'
        prompt = '「青冊」的留存編號這次要用「A-01」還是「A01」？'
        request = '請填「青冊」的留存編號。'
        selected = '就選「A01」。'
        named = '我確認「青冊」的留存編號採用「A01」。只寫原值。'
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root/'initial/assistant.sqlite3')
            sid = store.new_session()
            store.add_message(sid, 'user', conflict)
            store.add_message(sid, 'assistant', '我先填 A-01。')
            store.add_message(sid, 'user', '「青冊附本」的留存編號正式登錄成「A01」。')
            raw = LocalDescription()
            raw.display_name = '測試用本機模型'
            engine = DailyLocalEngine(raw)
            assistant = Assistant(store, engine)
            question = assistant.ask(sid, request)
            self.assertEqual(question['content'], prompt)
            self.assertEqual(response_delivery.read(store, question['id'])['method'],
                             pending_choices.CLARIFICATION_METHOD)
            archive = create_backup(store.path)['path']
            copy = Store(Path(restore_backup(archive, root/'continuing')['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, engine)
            ctx = resumed.prepare_context(sid, selected)
            self.assertEqual(ctx['decision_sources']['採用來源'], [1, question['id'] - 1, question['id']])
            for user_text in ('就選「A-10」。', named.replace('青冊', '青冊附本'), '能不能先用「A01」？'):
                self.assertNotIn('decision_sources', resumed.prepare_context(sid, user_text))
            for changed in ('另一問題的回覆', prompt.replace('A-01', 'A-10')):
                tail = ctx['recent_conversation'][-1]
                self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': [
                    *ctx['recent_conversation'][:-1], {**tail, 'content': changed},
                ]}))
            self.assertEqual(resumed.prepare_context(sid, named)['decision_sources']['交件原文'], 'A01')
            final = resumed.ask(sid, selected)
            self.assertEqual(final['content'], 'A01')
            self.assertEqual(response_delivery.read(copy, final['id'])['method'], pending_choices.CONFIRMED_METHOD)
            self.assertIn(selected, pending_choices.describe(copy.answer_context(final['id'])))
            completed = create_backup(copy.path)['path']
            reread = Store(Path(restore_backup(completed, root/'reread')['data_dir'])/'assistant.sqlite3')
            follow = Assistant(reread, engine)
            self.assertNotIn('decision_sources', follow.prepare_context(sid, request.replace('青冊', '青冊附本')))
            first_repeat = follow.ask(sid, request)
            self.assertEqual(first_repeat['content'], 'A01')
            proposal = '有人提議「青冊」的留存編號改成「A10」，尚未核准。'
            reread.add_message(sid, 'user', proposal)
            second_repeat = follow.ask(sid, request)
            self.assertEqual(second_repeat['content'], 'A01')
            saved = reread.answer_context(second_repeat['id'])
            self.assertEqual(saved['decision_sources']['有效原句'], selected)
            self.assertIn(proposal, pending_choices.describe(saved))
            self.assertEqual(response_delivery.read(reread, second_repeat['id'])['method'],
                             pending_choices.CONFIRMED_METHOD)
            for interruption in ('我可能另改了這份。', '我已核准「青冊」的留存編號改為「A10」。'):
                rows = [*saved['recent_conversation'], {'message_id': second_repeat['id'] + 1, 'role': 'user',
                        'content': interruption, 'truncated': False}]
                self.assertIsNone(pending_choices.for_request({**saved, 'recent_conversation': rows}))
            reread.add_message(sid, 'user', '我已撤回「青冊」的留存編號。')
            reopened = follow.ask(sid, request)
            self.assertEqual(reopened['content'], CLARIFICATION)
            self.assertEqual(response_delivery.read(reread, reopened['id'])['method'],
                             pending_choices.CLARIFICATION_METHOD)
            with reread.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (selected.replace('A01', 'A-01'), sid, selected))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(reread, second_repeat['id'])
            with copy.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (conflict.replace('A-01', 'A-10'), sid, conflict))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(copy, final['id'])

    def test_job_selection_survives_another_item_approval_and_respects_reselection(self):
        request = '請照「印刷工單」這次選定的品項填留存編號，只回原值。'
        selection = '「印刷工單」這次交「青冊」。'
        other = '我已核准「青冊附本」的留存編號改為「009」。'
        proposal = '有人提議「青冊」的留存編號改成「090」，尚未核准。'

        def context(*texts):
            rows = [{'message_id': i, 'role': 'user', 'content': text, 'truncated': False}
                    for i, text in enumerate(texts, 1)]
            return {'current_request': request, 'recent_conversation': rows}

        initial = selection + '「青冊」的留存編號正式登錄成「007」。「青冊附本」的留存編號正式登錄成「070」。'
        original = context(initial, proposal, other)
        selected = pending_choices.for_request(original)
        self.assertEqual(selected['交件原文'], '007')
        self.assertEqual(selected['有效原句'], '「青冊」的留存編號正式登錄成「007」。')
        self.assertIn(selection, pending_choices.describe({**original, 'decision_sources': selected}))
        reopened = pending_choices.for_request(context(initial, proposal, other, '我已撤回「青冊」的留存編號。'))
        self.assertEqual(reopened['交件原文'], CLARIFICATION)
        no_record = pending_choices.for_request(context(selection, proposal, other))
        self.assertEqual(no_record['交件原文'], CLARIFICATION)
        reselection = pending_choices.for_request(context(initial, other, '「印刷工單」本次改選「青冊附本」。'))
        self.assertEqual(reselection['交件原文'], '009')
        self.assertEqual(reselection['工作選擇訊息'], 3)
        for extra in ('「印刷工單副本」這次交「青冊附本」。', '可能已經換了青冊的值。'):
            self.assertIsNone(pending_choices.for_request(context(initial, other, extra)))
        self.assertIsNone(pending_choices.for_request({
            **original, 'recent_conversation': [
                {**original['recent_conversation'][0], 'truncated': True}, *original['recent_conversation'][1:]],
        }))

    def test_implicit_job_conflict_accepts_only_an_offered_value_after_restore(self):
        request = '按「圖冊送印」選定的品項填留存編號，只回原值。'
        selection = '「圖冊送印」這次交「青冊」。'
        conflict = '「青冊」的留存編號有兩筆仍有效的紀錄，分別是「A-01」和「A01」，尚未指定採用哪一筆。'
        clarification = '「青冊」的留存編號這次要用「A-01」還是「A01」？'
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root/'original'/'assistant.sqlite3')
            sid = store.new_session()
            store.add_message(sid, 'user', selection + conflict)
            store.add_message(sid, 'user', '我已核准「青冊附本」的留存編號改為「A10」。')
            raw = LocalDescription()
            raw.display_name = '測試用本機模型'
            engine = DailyLocalEngine(raw)
            chat = Assistant(store, engine)
            question = chat.ask(sid, request)
            self.assertEqual(question['content'], clarification)
            self.assertIn(selection, pending_choices.describe(store.answer_context(question['id'])))
            self.assertEqual(response_delivery.read(store, question['id'])['method'],
                             pending_choices.CLARIFICATION_METHOD)

            saved = create_backup(store.path)['path']
            recovered = Store(Path(restore_backup(saved, root/'copy')['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(recovered, engine)
            self.assertNotIn('decision_sources', resumed.prepare_context(sid, '就選「A10」。'))
            delivered = resumed.ask(sid, '就選「A01」。')
            self.assertEqual(delivered['content'], 'A01')
            self.assertEqual(response_delivery.read(recovered, delivered['id'])['method'],
                             pending_choices.CONFIRMED_METHOD)
            self.assertIn(selection, pending_choices.describe(recovered.answer_context(delivered['id'])))
            with recovered.connect() as db:
                db.execute("UPDATE messages SET content=? WHERE session_id=? AND content=?",
                           (selection.replace('青冊', '青冊附本') + conflict, sid, selection + conflict))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(recovered, delivered['id'])
