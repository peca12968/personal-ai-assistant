from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from assistant import answer_runs, batch_choice_read
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.store import Store
from scripts.daily_delivery import WebChatEngine
from scripts.daily_expenses import DailyAssistant
from scripts.learning.runtime import LOCAL_LOOKUP, web_model_task


class BatchChoiceReadTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.model = Mock()
        self.chat = DailyAssistant(self.store, WebChatEngine(self.model))

    def record(self, text, sid=None):
        return self.store.add_message(sid or self.sid, 'user', text)

    def read(self, batch, field='入庫標籤', *, historical=False):
        scope = '結案時' if historical else '本批'
        with web_model_task(LOCAL_LOOKUP):
            reply = self.chat.ask(self.sid, f'查閱「{batch}」{scope}的「{field}」，只交原文。')
        self.model.answer.assert_not_called()
        receipt = self.store.answer_context(reply['id'])[batch_choice_read.FIELD]
        return reply, receipt['plan']

    def test_closed_exception_and_later_default_are_independent_and_replay_after_corrections(self):
        self.record('入庫標籤平常用「褐色」。')
        self.record('溫控模式平常用「低耗能」。')
        exception = self.record('「象牙批」這批的「入庫標籤」確定改用「白金」，只限這批。')
        closed = self.record('「象牙批」已結案。')
        self.record('入庫標籤平常改用「焦糖」。')
        self.record('「鉛灰批」已開批。')
        proposal = self.record('「鉛灰批」這批的「入庫標籤」考慮改用「青灰」，尚未決定。')
        historical, old_proof = self.read('象牙批', historical=True)
        current, proof = self.read('鉛灰批')
        control, _ = self.read('象牙批', '溫控模式', historical=True)
        self.assertEqual((historical['content'], current['content'], control['content']), ('白金', '焦糖', '低耗能'))
        self.assertEqual((old_proof['sources']['closed']['id'], old_proof['sources']['decision']['id']), (closed, exception))
        self.assertEqual(proof['sources']['proposal']['id'], proposal)
        self.assertEqual(proof['sources']['default']['value'], '焦糖')
        self.record('「象牙批」這批的「入庫標籤」正式改用「藍色」。')
        self.record('入庫標籤平常改用「竹灰」。')
        self.assertEqual(self.read('象牙批', historical=True)[0]['content'], '白金')
        self.assertEqual(self.read('鉛灰批')[0]['content'], '竹灰')
        self.record('「入庫標籤」的預設已撤回。')
        self.assertEqual(self.read('鉛灰批')[1]['status'], 'missing_default')
        self.assertEqual(self.read('象牙批', historical=True)[0]['content'], '白金')
        archive = create_backup(self.store.path, self.root / 'timeline.paibackup')['path']
        restore_backup(archive, self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        self.assertEqual(restored.answer_context(current['id']), self.store.answer_context(current['id']))
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?',
                       ('「象牙批」這批的「入庫標籤」確定改用「失效」。', exception))
        with self.assertRaisesRegex(ValueError, '批次決定與保存時的來源不符'):
            validate_database(restored.path)

    def test_missing_withdrawn_and_reopened_batches_do_not_borrow_each_others_decisions(self):
        self.record('入庫標籤平常用「褐色」。')
        foreign = self.store.new_session()
        self.record('「新葉批」已開批。', sid=foreign)
        self.record('「新葉批」這批的「入庫標籤」確定改用「粉綠」。', sid=foreign)
        self.assertEqual(self.read('新葉批')[1]['status'], 'unknown_batch')
        self.record('「新葉批」這批的「入庫標籤」確定改用「白紗」。')
        self.assertEqual(self.read('新葉批')[0]['content'], '白紗')
        self.record('「新葉批」這批的「入庫標籤」撤回本批例外。')
        self.assertEqual(self.read('新葉批')[1]['status'], 'withdrawn')
        self.record('「新葉批」這批的「入庫標籤」恢復預設。')
        self.assertEqual(self.read('新葉批')[0]['content'], '褐色')
        self.record('「新葉批」已結案。')
        self.assertEqual(self.read('新葉批')[1]['status'], 'closed')
        self.record('「新葉批」已開批。')
        self.assertEqual(self.read('新葉批', historical=True)[1]['status'], 'ambiguous')
        self.assertEqual(self.read('新葉批')[1]['status'], 'ambiguous')
        self.assertTrue(validate_database(self.store.path))

    def test_mixed_and_quoted_requests_do_not_take_the_local_route(self):
        question = '查閱「象牙批」結案時的「入庫標籤」，只交原文。'
        self.assertTrue(batch_choice_read.request(question))
        for other in ('請解釋這句話「' + question + '」', question + '再寫公告。',
                      '假如我要查閱「象牙批」結案時的「入庫標籤」，只交原文。',
                      '現在象牙批用哪個入庫標籤還要寫公告？', '如果現在象牙批用哪個入庫標籤？',
                      '這批用的入庫標籤是什麼？再寫公告。'):
            self.assertFalse(batch_choice_read.lookup(other))
        self.assertIsNone(batch_choice_read.reply('不是象牙批。'))

    def test_spoken_questions_resolve_the_exact_batch_and_time_and_replay(self):
        original = self.record('館藏狀態標籤平常用「可查閱」。')
        self.record('「展覽12批」已開批。')
        self.record('「展覽12批」已結案。')
        revised = self.record('館藏狀態標籤平常改用「需登記」。')
        self.record('「展覽13批」已開批。')
        self.record('「展覽13批」這批的「接待方式」確定改用「現場排隊」。')
        self.record('「展覽13補批」這批的「館藏狀態標籤」確定改用「暫借」。')
        with web_model_task(LOCAL_LOOKUP):
            historical = self.chat.ask(self.sid, '請問展覽12批結案時採用的館藏狀態標籤是什麼？')
            current = self.chat.ask(self.sid, '目前「展覽13批」用哪個館藏狀態標籤呢')
        self.assertEqual(historical['content'], '「展覽12批」結案時沿用預設「可查閱」。')
        self.assertEqual(current['content'], '「展覽13批」本批沿用預設「需登記」。')
        self.assertEqual(self.read('展覽13批', '館藏狀態標籤')[0]['content'], '需登記')
        for result, source in ((historical, original), (current, revised)):
            plan = self.store.answer_context(result['id'])[batch_choice_read.FIELD]['plan']
            self.assertEqual(plan['schema'], batch_choice_read.SPOKEN_SCHEMA)
            self.assertEqual(plan['sources']['default']['id'], source)
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root / 'spoken.paibackup')['path']
        restore_backup(archive, self.root / 'restored-spoken')
        restored = Store(self.root / 'restored-spoken' / 'assistant.sqlite3')
        for result in (historical, current):
            self.assertEqual(restored.answer_context(result['id']), self.store.answer_context(result['id']))

    def test_incomplete_questions_ask_one_item_and_named_replies_resume_the_right_slot(self):
        self.record('器材櫃號平常用「R-12」。')
        self.record('「港珠批」已開批。')
        self.record('「青渠批」這批的「器材櫃號」確定改用「R-36」。')
        self.record('「青渠批」已結案。')
        with web_model_task(LOCAL_LOOKUP):
            batch = self.chat.ask(self.sid, '目前這批用哪個器材櫃號？')
            self.assertEqual(batch['content'], '你要查哪一批目前的「器材櫃號」？請回覆完整批名。')
            with self.store.connect() as db:
                self.assertIsNone(batch_choice_read.resolve(db, self.sid, '結案時。'))
            when = self.chat.ask(self.sid, '青渠批用的器材櫃號是什麼？')
            self.assertEqual(when['content'], '你要查「青渠批」現在還是結案時的「器材櫃號」？可以回覆「現在」或「結案時」。')
            with self.assertRaisesRegex(ValueError, '待確認問題已變更'):
                self.chat.read_batch(self.sid, '港珠批。', parent=batch['id'])
            first = self.chat.ask(self.sid, f'接續批次查閱 #{batch["id"]}，批名是「港珠批」。')
            second = self.chat.ask(self.sid, f'接續批次查閱 #{when["id"]}，查結案當時。')
        self.assertEqual(first['content'], '「港珠批」本批沿用預設「R-12」。')
        self.assertEqual(second['content'], '「青渠批」結案時採用「R-36」。')
        for answer, parent in ((first, batch), (second, when)):
            plan = self.store.answer_context(answer['id'])[batch_choice_read.FIELD]['plan']
            self.assertEqual((plan['parent'], plan['field']), (parent['id'], '器材櫃號'))
        other = self.store.new_session()
        with self.store.connect() as db, self.assertRaisesRegex(ValueError, '待確認問題已變更'):
            batch_choice_read.resolve(db, other, f'接續批次查閱 #{batch["id"]}，批名是「港珠批」。')
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root / 'followup.paibackup')['path']
        restore_backup(archive, self.root / 'restored-followup')
        restored = Store(self.root / 'restored-followup' / 'assistant.sqlite3')
        for result in (batch, when, first, second):
            self.assertEqual(restored.answer_context(result['id']), self.store.answer_context(result['id']))

    def test_closing_value_and_current_default_use_separate_sources(self):
        field, batch = '巡視回報語氣', '北埠批'
        first = self.record(f'{field}平常用「平敘」。')
        adopted = self.record(f'「{batch}」這批的「{field}」正式改用「簡報」。')
        completed = self.record(f'「{batch}」已結案。')
        same_value = self.record(f'{field}平常改用「簡報」。')
        self.record(f'「{batch}」這批的「{field}」正式改用「誤用」。')
        prompt = f'查閱「{batch}」結案時的「{field}」與目前長期預設，只回一行 JSON。缺值填 null。'

        def check(text, expected):
            with web_model_task(LOCAL_LOOKUP):
                answer = self.chat.ask(self.sid, text)
            self.assertEqual(answer['content'], expected)
            return answer, self.store.answer_context(answer['id'])[batch_choice_read.FIELD]['plan']

        original, proposal = check(prompt, '{"結案":"簡報","長期":"簡報"}')
        self.assertEqual(proposal['history']['sources']['closed']['id'], completed)
        self.assertEqual(proposal['history']['sources']['decision']['id'], adopted)
        self.assertEqual(proposal['default']['id'], same_value)
        self.assertNotEqual(proposal['default']['id'], first)
        self.record(f'「{batch}」結案 #{completed + 1} 的「{field}」沒有採用值。')
        _, unchanged = check(prompt, '{"結案":"簡報","長期":"簡報"}')
        self.assertEqual(unchanged['history']['sources'], proposal['history']['sources'])
        absent = self.record(f'「{batch}」結案 #{completed} 的「{field}」沒有採用值。')
        self.record(f'「{field}」的預設已撤回。')
        withdrawn, final = check(prompt, '{"結案":null,"長期":null}')
        self.assertEqual(final['closing_record']['id'], absent)
        self.assertIsNone(final['default']['value'])
        self.record(f'{field}平常改用「新版」。')
        _, current = check(prompt, '{"結案":null,"長期":"新版"}')
        self.assertEqual(current['closing_record']['id'], absent)
        overruled = self.record(f'「{batch}」結案 #{completed} 的「{field}」實際採用「實際歸檔版」。')
        _, corrected = check(prompt, '{"結案":"實際歸檔版","長期":"新版"}')
        self.assertEqual(corrected['closing_record']['id'], overruled)
        self.assertEqual(corrected['history']['sources']['closed']['id'], completed)
        self.model.answer.assert_not_called()

        backup = create_backup(self.store.path, self.root/'paired-history.paibackup')['path']
        restore_backup(backup, self.root/'paired-restore')
        restored = Store(self.root/'paired-restore'/'assistant.sqlite3')
        for saved in (original, withdrawn):
            self.assertEqual(restored.answer_context(saved['id']), self.store.answer_context(saved['id']))
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?',
                       (f'「{batch}」結案 #{completed} 的「{field}」實際採用「框九」。', absent))
        with self.assertRaisesRegex(ValueError, '批次決定與保存時的來源不符'):
            validate_database(restored.path)

    def test_paired_history_requires_a_verified_close_and_rejects_late_default_changes(self):
        field, batch = '標本標籤', '南木批'
        prompt = f'查閱「{batch}」結案時的「{field}」與目前長期預設，只回一行 JSON。缺值填 null。'
        self.record(f'「{batch}」已開批。')
        with web_model_task(LOCAL_LOOKUP):
            not_closed = self.chat.ask(self.sid, prompt)
        self.assertIn('找不到「南木批」的結案紀錄', not_closed['content'])
        former = self.record(f'「{batch}」已結案。')
        reopened = self.record(f'「{batch}」已開批。')
        self.record(f'「{batch}」這批的「{field}」正式改用「欄十」。')
        recent = self.record(f'「{batch}」已結案。')
        self.record(f'{field}平常用「長期碼」。')
        finish = answer_runs.finish

        def update_default(*args, **kwargs):
            self.record(f'{field}平常改用「長期碼」。')
            return finish(*args, **kwargs)

        with web_model_task(LOCAL_LOOKUP):
            asked = self.chat.ask(self.sid, prompt)
            self.assertIn(f'結案 #{former}', asked['content'])
            self.assertIn(f'結案 #{recent}', asked['content'])
            self.assertNotIn(f'開批 #{reopened}', asked['content'])
            with self.assertRaisesRegex(ValueError, '不在該次追問核對'):
                self.chat.ask(self.sid, f'接續批次查閱 #{asked["id"]}，開批 #{reopened}。')
            followup = f'接續批次查閱 #{asked["id"]}，結案 #{former}。'
            with patch.object(answer_runs, 'finish', side_effect=update_default):
                with self.assertRaisesRegex(ValueError, '批次決定與保存時的來源不符'):
                    self.chat.ask(self.sid, followup)
            issued = self.chat.ask(self.sid, followup)
        self.assertEqual(issued['content'], '{"結案":null,"長期":"長期碼"}')
        proof = self.store.answer_context(issued['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(proof['selection']['source']['id'], former)
        self.assertEqual(proof['parent'], asked['id'])
        self.model.answer.assert_not_called()
        validate_database(self.store.path)

    def test_replacing_an_unknown_batch_preserves_the_original_literal_format(self):
        self.record('入庫標籤平常用「褐色」。')
        self.record('「鉛灰批」已開批。')
        original, _ = self.read('符號批')
        self.assertIn('請確認批次名稱', original['content'])
        with web_model_task(LOCAL_LOOKUP):
            followup = self.chat.ask(self.sid, '「鉛灰批」。')
        self.assertEqual(followup['content'], '褐色')
        plan = self.store.answer_context(followup['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(plan['parent'], original['id'])
        self.assertTrue(plan['literal'])
        self.assertTrue(validate_database(self.store.path))

    def test_missing_batch_and_time_can_be_supplied_in_either_order(self):
        self.record('器材櫃號平常用「L-05」。')
        self.record('「雲井批」已結案。')
        current = self.record('器材櫃號平常改用「L-08」。')
        self.record('「泉井批」已開批。')
        prompt = '這批採用的器材櫃號是什麼？'
        with web_model_task(LOCAL_LOOKUP):
            opened = self.chat.ask(self.sid, prompt)
            self.assertEqual(opened['content'], '你要查哪一批的「器材櫃號」？請回覆完整批名。')
            by_batch = self.chat.ask(self.sid, '「雲井批」。')
            self.assertEqual(by_batch['content'], '你要查「雲井批」現在還是結案時的「器材櫃號」？可以回覆「現在」或「結案時」。')
            result = self.chat.ask(self.sid, '結案時。')
            self.assertEqual(result['content'], '「雲井批」結案時沿用預設「L-05」。')
            next_opening = self.chat.ask(self.sid, prompt)
            by_time = self.chat.ask(self.sid, '現在。')
            self.assertEqual(by_time['content'], '你要查哪一批目前的「器材櫃號」？請回覆完整批名。')
            with self.assertRaisesRegex(ValueError, '待確認問題已變更'):
                self.chat.read_batch(self.sid, '「泉井批」。', parent=next_opening['id'])
            final = self.chat.ask(self.sid, '「泉井批」。')
        self.assertEqual(final['content'], '「泉井批」本批沿用預設「L-08」。')
        plan = self.store.answer_context(final['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(plan['parent'], by_time['id'])
        self.assertEqual(plan['sources']['default']['id'], current)
        self.model.answer.assert_not_called()
        self.assertTrue(validate_database(self.store.path))

    def test_combined_reply_preserves_confirmed_scope_and_replays_sources(self):
        self.record('「沙燈批」已開批。')
        decided = self.record('「沙燈批」這批的「入庫標籤」確定改用「白杉」。')
        self.record('「沙燈批」已結案。')
        self.record('「砂燈批」這批的「入庫標籤」確定改用「灰杉」。')
        with web_model_task(LOCAL_LOOKUP):
            two_missing = self.chat.ask(self.sid, '本批使用的入庫標籤是什麼？')
            combined = self.chat.ask(self.sid, '批名是「沙燈批」，查結案時。')
            only_time = self.chat.ask(self.sid, '沙燈批採用的入庫標籤是什麼？')
            with self.assertRaisesRegex(ValueError, '原查閱已確認的批名或時點不同'):
                self.chat.ask(self.sid, '批名是「砂燈批」，結案時。')
            reverse = self.chat.ask(self.sid, '結案時，批名是「沙燈批」。')
            only_batch = self.chat.ask(self.sid, '目前這批用哪個入庫標籤？')
            with self.assertRaisesRegex(ValueError, '原查閱已確認的批名或時點不同'):
                self.chat.ask(self.sid, '批名是「沙燈批」，結案時。')
            self.chat.ask(self.sid, f'接續批次查閱 #{only_batch["id"]}，批名是「沙燈批」，現在。')
        for result, parent in ((combined, two_missing), (reverse, only_time)):
            self.assertEqual(result['content'], '「沙燈批」結案時採用「白杉」。')
            snapshot = self.store.answer_context(result['id'])[batch_choice_read.FIELD]['plan']
            self.assertEqual(snapshot['parent'], parent['id'])
            self.assertEqual(snapshot['sources']['decision']['id'], decided)
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root / 'dual-scope.paibackup')['path']
        restore_backup(archive, self.root / 'restored-dual-scope')
        restored = Store(self.root / 'restored-dual-scope' / 'assistant.sqlite3')
        self.assertEqual(restored.answer_context(reverse['id']), self.store.answer_context(reverse['id']))

    def test_closed_batch_time_reply_reuses_the_confirmed_close_after_reopening(self):
        decision = self.record('「河窗批」這批的「入庫標籤」確定改用「秋白」。')
        close = self.record('「河窗批」已結案。')
        opening, initial = self.read('河窗批')
        self.assertEqual(initial['status'], 'closed')
        self.record('「河窗批」已開批。')
        self.record('「河窗批」這批的「入庫標籤」確定改用「銀灰」。')
        self.record('「河窗批」已結案。')
        with web_model_task(LOCAL_LOOKUP):
            restored = self.chat.ask(self.sid, f'接續批次查閱 #{opening["id"]}，結案時。')
        self.assertEqual(restored['content'], '秋白')
        plan = self.store.answer_context(restored['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(plan['parent'], opening['id'])
        self.assertEqual(plan['sources']['decision']['id'], decision)
        self.assertEqual(plan['selection']['source']['id'], close)
        self.model.answer.assert_not_called()
        self.assertTrue(validate_database(self.store.path))

    def test_reconfirmation_keeps_withdrawal_and_is_used_by_later_occurrence_reads(self):
        self.record('「蓮尺批」已開批。')
        self.record('「蓮尺批」這批的「入庫標籤」確定改用「原色」。')
        first_close = self.record('「蓮尺批」已結案。')
        opening = self.record('「蓮尺批」已開批。')
        withdrawn = self.record('「蓮尺批」這批的「入庫標籤」撤回本批例外。')
        self.record('「蓮尺備批」這批的「入庫標籤」確定改用「新色」。')
        with web_model_task(LOCAL_LOOKUP):
            self.chat.ask(self.sid, '目前蓮尺批用哪個入庫標籤？')
            pending = self.chat.ask(self.sid, f'開批 #{opening}。')
            self.assertIn('撤回本批例外', pending['content'])
            new = self.chat.ask(self.sid, '正式核定為「新色」。')
            stale = f'接續批次查閱 #{pending["id"]}，正式核定為「失效補答」。'
            with self.assertRaisesRegex(ValueError, '定案已變更'):
                self.chat.ask(self.sid, stale)
        proof = self.store.answer_context(new['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(proof['selection']['source']['id'], opening)
        self.assertEqual(proof['sources']['prior_withdrawal']['id'], withdrawn)
        self.assertEqual(proof['sources']['decision']['id'], new['user_message_id'])
        second_close = self.record('「蓮尺批」已結案。')
        self.read('蓮尺批', historical=True)
        with web_model_task(LOCAL_LOOKUP):
            current = self.chat.ask(self.sid, f'結案 #{second_close}。')
        current_proof = self.store.answer_context(current['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(current['content'], '新色')
        self.assertEqual(current_proof['sources']['decision']['confirmed_at'], new['id'])
        self.read('蓮尺批', historical=True)
        with web_model_task(LOCAL_LOOKUP):
            old = self.chat.ask(self.sid, f'結案 #{first_close}。')
        self.assertEqual(old['content'], '原色')
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root / 'resupplied-value.paibackup')['path']
        restore_backup(archive, self.root / 'restored-value')
        reopened = Store(self.root / 'restored-value' / 'assistant.sqlite3')
        self.assertEqual(reopened.answer_context(current['id']), self.store.answer_context(current['id']))

    def test_reconfirmation_is_ignored_if_batch_closes_before_commit(self):
        self.record('「旗檐批」已開批。')
        self.record('「旗檐批」這批的「入庫標籤」撤回本批例外。')
        asking, _ = self.read('旗檐批')
        finish = answer_runs.finish

        def close_batch(*args, **kwargs):
            self.record('「旗檐批」已結案。')
            return finish(*args, **kwargs)

        with web_model_task(LOCAL_LOOKUP), patch.object(answer_runs, 'finish', side_effect=close_batch):
            with self.assertRaisesRegex(ValueError, '原批次已結案'):
                self.chat.ask(self.sid, f'接續批次查閱 #{asking["id"]}，正式核定為「未入帳」。')
        historical, plan = self.read('旗檐批', historical=True)
        self.assertEqual(plan['status'], 'withdrawn')
        self.assertNotIn('未入帳', historical['content'])
        with self.store.connect() as db:
            self.assertIsNone(batch_choice_read.pending(db, self.sid, reference=historical['id']))
        self.model.answer.assert_not_called()
        self.assertTrue(validate_database(self.store.path))

    def test_multi_field_read_confirms_only_the_prompted_field_and_reuses_the_result(self):
        self.record('「方窗批」已開批。')
        tag = self.record('「方窗批」這批的「棧板碼」撤回本批例外。')
        seal = self.record('「方窗批」這批的「封條碼」撤回本批例外。')
        shelf = self.record('「方窗批」這批的「庫位碼」正式改用「A09」。')
        self.record('「方窗備批」這批的「封條碼」正式改用「杏白」。')
        request = '查閱「方窗批」本批的「棧板碼」、「封條碼」與「庫位碼」，只回一行 JSON。'
        with web_model_task(LOCAL_LOOKUP):
            pending = self.chat.ask(self.sid, request)
            self.assertIn('庫位碼」為「A09', pending['content'])
            self.assertIn('請先補上「棧板碼」', pending['content'])
            first = self.chat.ask(self.sid, '正式核定為「杏白」。')
            self.assertIn('請先補上「封條碼」', first['content'])
            with self.assertRaisesRegex(ValueError, '定案已變更'):
                self.chat.ask(self.sid, f'接續批次查閱 #{pending["id"]}，正式核定為「錯誤」。')
            final = self.chat.ask(self.sid, '正式核定為「白鷺」。')
            reread = self.chat.ask(self.sid, request)
        self.assertEqual(final['content'], '{"棧板碼":"杏白","封條碼":"白鷺","庫位碼":"A09"}')
        self.assertEqual(reread['content'], final['content'])
        first_rows = self.store.answer_context(first['id'])[batch_choice_read.FIELD]['plan']['rows']
        rows = self.store.answer_context(final['id'])[batch_choice_read.FIELD]['plan']['rows']
        self.assertEqual(first_rows[0]['sources']['prior_withdrawal']['id'], tag)
        self.assertEqual(first_rows[1]['status'], 'withdrawn')
        self.assertEqual(rows[1]['sources']['prior_withdrawal']['id'], seal)
        self.assertEqual(rows[2]['sources']['decision']['id'], shelf)
        self.model.answer.assert_not_called()
        self.assertTrue(validate_database(self.store.path))

    def test_json_uses_the_same_selected_occurrence_for_every_field(self):
        self.record('「重窗批」已開批。')
        self.record('「重窗批」這批的「庫位碼」確定改用「前位」。')
        self.record('「重窗批」這批的「封條碼」確定改用「前條」。')
        old_close = self.record('「重窗批」已結案。')
        self.record('「重窗批」已開批。')
        self.record('「重窗批」這批的「庫位碼」確定改用「後位」。')
        self.record('「重窗批」這批的「封條碼」確定改用「後條」。')
        with web_model_task(LOCAL_LOOKUP):
            result = self.chat.ask(self.sid, '查閱「重窗批」本批的「庫位碼」與「封條碼」，只回一行 JSON。')
            self.assertIn(f'結案 #{old_close}', result['content'])
            selected = self.chat.ask(self.sid, f'結案 #{old_close}。')
            self.assertIn('已結案', selected['content'])
            historic = self.chat.ask(self.sid, '結案時。')
        self.assertEqual(historic['content'], '{"庫位碼":"前位","封條碼":"前條"}')
        plan = self.store.answer_context(historic['id'])[batch_choice_read.FIELD]['plan']
        self.assertTrue(all(row['sources']['closed']['id']==old_close for row in plan['rows']))
        self.assertTrue(validate_database(self.store.path))

    def test_multi_field_confirmation_stops_if_another_value_changes_before_commit(self):
        self.record('「斜木批」已開批。')
        self.record('「斜木批」這批的「棧板碼」撤回本批例外。')
        self.record('「斜木批」這批的「庫位碼」正式改用「先值」。')
        question = '查閱「斜木批」本批的「棧板碼」與「庫位碼」，只回一行 JSON。'
        finish = answer_runs.finish

        def revise_other(*args, **kwargs):
            self.record('「斜木批」這批的「庫位碼」正式改用「新值」。')
            return finish(*args, **kwargs)

        with web_model_task(LOCAL_LOOKUP):
            self.chat.ask(self.sid, question)
            with patch.object(answer_runs, 'finish', side_effect=revise_other):
                with self.assertRaisesRegex(ValueError, '其他欄位的有效來源已變更'):
                    self.chat.ask(self.sid, '正式核定為「未入帳」。')
            latest = self.chat.ask(self.sid, question)
        self.assertIn('庫位碼」為「新值', latest['content'])
        self.assertIn('請先補上「棧板碼」', latest['content'])
        self.assertNotIn('未入帳', latest['content'])
        self.model.answer.assert_not_called()
        self.assertTrue(validate_database(self.store.path))

    def test_typed_batch_total_preserves_exact_numbers_codes_and_source_revisions(self):
        self.record('「堤窗批」已開批。')
        bought = self.record('「堤窗批」這批的「驗收件數」正式改用「9007199254740993.10」。')
        shelf = self.record('「堤窗批」這批的「貨架碼」正式改用「007」。')
        self.record('「堤窗批」這批的「待檢件數」撤回本批例外。')
        query = ('查閱「堤窗批」本批的「驗收件數」、「待檢件數」與「貨架碼」，只回一行 JSON。'
                 '「驗收件數」須為 JSON 數字。「待檢件數」須為 JSON 數字。「貨架碼」須為 JSON 字串。'
                 '另加「總件數」為「驗收件數」與「待檢件數」之和。')
        with web_model_task(LOCAL_LOOKUP):
            pending = self.chat.ask(self.sid, query)
            self.assertIn('請先補上「待檢件數」', pending['content'])
            with self.assertRaisesRegex(ValueError, '需要有效的 JSON 數字原值'):
                self.chat.ask(self.sid, '正式核定為「007」。')
            delivered = self.chat.ask(self.sid, '正式核定為「0.20」。')
            changed = self.record('「堤窗批」這批的「待檢件數」正式改用「0.40」。')
            current = self.chat.ask(self.sid, query)
        self.assertEqual(delivered['content'], '{"驗收件數":9007199254740993.10,"待檢件數":0.20,"貨架碼":"007","總件數":9007199254740993.30}')
        self.assertEqual(current['content'], '{"驗收件數":9007199254740993.10,"待檢件數":0.40,"貨架碼":"007","總件數":9007199254740993.50}')
        original_plan = self.store.answer_context(delivered['id'])[batch_choice_read.FIELD]['plan']
        latest = self.store.answer_context(current['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual([item['source']['id'] for item in original_plan['sum']['operands']], [bought, delivered['user_message_id']])
        self.assertEqual([item['source']['id'] for item in latest['sum']['operands']], [bought, changed])
        self.assertEqual(latest['rows'][2]['sources']['decision']['id'], shelf)
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root/'batch-typed.paibackup')['path']
        restore_backup(archive, self.root/'restored-typed')
        recovered = Store(self.root/'restored-typed'/'assistant.sqlite3')
        self.assertEqual(recovered.answer_context(delivered['id']), self.store.answer_context(delivered['id']))

    def test_invalid_recorded_number_leaves_valid_code_available_without_delivering_a_total(self):
        self.record('「折窗批」已開批。')
        self.record('「折窗批」這批的「甲件數」正式改用「007」。')
        self.record('「折窗批」這批的「乙件數」正式改用「0.2」。')
        self.record('「折窗批」這批的「貨架碼」正式改用「007」。')
        query = ('查閱「折窗批」本批的「甲件數」、「乙件數」與「貨架碼」，只回一行 JSON。'
                 '「甲件數」須為 JSON 數字。另加「合計」為「甲件數」與「乙件數」之和。')
        with web_model_task(LOCAL_LOOKUP):
            result = self.chat.ask(self.sid, query)
        self.assertIn('「貨架碼」為「007」', result['content'])
        self.assertIn('請核對「甲件數」的核定原值', result['content'])
        proof = self.store.answer_context(result['id'])[batch_choice_read.FIELD]['plan']
        self.assertNotIn('sum', proof)
        self.assertEqual(proof['invalid_numbers'], ['甲件數'])
        self.model.answer.assert_not_called()

    def test_delivered_report_revisions_preserve_the_original_layout_and_batch_scope(self):
        self.record('貨架碼平常用「007」。')
        self.record('「帆窗批」已開批。')
        first = self.record('「帆窗批」這批的「甲件數」正式改用「0.10」。')
        second = self.record('「帆窗批」這批的「乙件數」正式改用「0.20」。')
        self.record('「帆窗備批」已開批。')
        question = ('查閱「帆窗批」本批的「甲件數」、「乙件數」與「貨架碼」，只回一行 JSON。'
                    '「甲件數」須為 JSON 數字。「乙件數」須為 JSON 數字。'
                    '另加「合計」為「甲件數」與「乙件數」之和。')
        with web_model_task(LOCAL_LOOKUP):
            original = self.chat.ask(self.sid, question)
            with self.assertRaisesRegex(ValueError, '原交付中具名的來源欄位'):
                self.chat.ask(self.sid, '更正這份批次 JSON 的「合計」為「99」，沿用原規格重算。')
            numeric = self.chat.ask(self.sid, '更正這份批次 JSON 的「乙件數」為「0.50」，沿用原規格重算。')
            code = self.chat.ask(self.sid, '更正這份批次 JSON 的「貨架碼」為「010」，沿用原規格重算。')
            with self.assertRaisesRegex(ValueError, '有效來源已變更'):
                self.chat.ask(self.sid, f'更正批次 JSON #{original["id"]} 的「乙件數」為「0.80」，沿用原規格重算。')
            current = self.chat.ask(self.sid, question)
        self.assertEqual(original['content'], '{"甲件數":0.10,"乙件數":0.20,"貨架碼":"007","合計":0.30}')
        self.assertEqual(numeric['content'], '{"甲件數":0.10,"乙件數":0.50,"貨架碼":"007","合計":0.60}')
        self.assertEqual(code['content'], '{"甲件數":0.10,"乙件數":0.50,"貨架碼":"010","合計":0.60}')
        self.assertEqual(current['content'], code['content'])
        self.assertEqual(self.read('帆窗備批', '貨架碼')[0]['content'], '007')
        rows = self.store.answer_context(numeric['id'])[batch_choice_read.FIELD]['plan']['rows']
        self.assertEqual(rows[0]['sources']['decision']['id'], first)
        self.assertEqual(rows[1]['sources']['prior_value']['id'], second)
        archive = create_backup(self.store.path, self.root/'batch-revision.paibackup')['path']
        restore_backup(archive, self.root/'batch-revision-restored')
        restored = Store(self.root/'batch-revision-restored'/'assistant.sqlite3')
        self.assertEqual(restored.answer_context(original['id']), self.store.answer_context(original['id']))
        self.assertEqual(restored.answer_context(code['id']), self.store.answer_context(code['id']))
        self.model.answer.assert_not_called()

    def test_delivered_revision_stops_on_same_value_new_source_before_commit(self):
        self.record('「林窗批」已開批。')
        self.record('「林窗批」這批的「驗收碼」正式改用「原值」。')
        self.record('「林窗批」這批的「庫位」正式改用「C15」。')
        query = '查閱「林窗批」本批的「驗收碼」與「庫位」，只回一行 JSON。'
        finish = answer_runs.finish

        def refresh_other(*args, **kwargs):
            self.record('「林窗批」這批的「庫位」確定改用「C15」。')
            return finish(*args, **kwargs)

        with web_model_task(LOCAL_LOOKUP):
            original = self.chat.ask(self.sid, query)
            with patch.object(answer_runs, 'finish', side_effect=refresh_other):
                with self.assertRaisesRegex(ValueError, '有效來源已變更'):
                    self.chat.ask(self.sid, f'更正批次 JSON #{original["id"]} 的「驗收碼」為「未入帳」，沿用原規格重算。')
            self.assertEqual(self.chat.ask(self.sid, query)['content'], original['content'])
            self.record('「林窗批」已結案。')
            historical = self.chat.ask(self.sid, query.replace('本批', '結案時'))
            with self.store.connect() as db:
                self.assertIsNone(batch_choice_read.pending(db, self.sid, reference=historical['id']))
        self.assertEqual(historical['content'], original['content'])
        self.assertTrue(validate_database(self.store.path))

    def test_withdrawn_operand_suspends_total_until_new_value_and_keeps_other_sources(self):
        self.record('「柳格批」已開批。')
        kept = self.record('「柳格批」這批的「甲件數」正式改用「0.10」。')
        withdrawn = self.record('「柳格批」這批的「乙件數」正式改用「0.20」。')
        other = self.record('「柳格備批」這批的「乙件數」正式改用「0.20」。')
        query = ('查閱「柳格批」本批的「甲件數」與「乙件數」，只回一行 JSON。'
                 '「甲件數」須為 JSON 數字。「乙件數」須為 JSON 數字。另加「合計」為「甲件數」與「乙件數」之和。')
        with web_model_task(LOCAL_LOOKUP):
            original = self.chat.ask(self.sid, query)
            with self.assertRaisesRegex(ValueError, '原交付中具名的來源欄位'):
                self.chat.ask(self.sid, '撤回這份批次 JSON 的「合計」。')
            waiting = self.chat.ask(self.sid, '撤回這份批次 JSON 的「乙件數」。')
            reread = self.chat.ask(self.sid, query)
            accepted = self.chat.ask(self.sid, f'接續批次查閱 #{waiting["id"]}，正式核定為「0.40」。')
        ledger = self.store.answer_context(waiting['id'])[batch_choice_read.FIELD]['plan']
        self.assertIn('「合計」暫停交付', waiting['content'])
        self.assertNotIn('0.30', waiting['content'])
        self.assertNotIn('sum', ledger)
        self.assertEqual(ledger['rows'][1]['sources']['prior_value']['id'], withdrawn)
        self.assertIn('請先補上「乙件數」', reread['content'])
        self.assertEqual(accepted['content'], '{"甲件數":0.10,"乙件數":0.40,"合計":0.50}')
        result = self.store.answer_context(accepted['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(result['rows'][0]['sources']['decision']['id'], kept)
        self.assertEqual(result['rows'][1]['sources']['prior_withdrawal']['confirmed_at'], waiting['id'])
        self.assertEqual(self.read('柳格備批', '乙件數')[1]['sources']['decision']['id'], other)
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root/'batch-withdrawal.paibackup')['path']
        restore_backup(archive, self.root/'restored-withdrawal')
        restored = Store(self.root/'restored-withdrawal'/'assistant.sqlite3')
        for mid in (original['id'], waiting['id'], accepted['id']):
            self.assertEqual(restored.answer_context(mid), self.store.answer_context(mid))

    def test_withdrawn_code_keeps_independent_sum_and_rejects_precommit_scope_change(self):
        self.record('「拱格批」已開批。')
        self.record('貨架碼平常用「007」。')
        self.record('「拱格批」這批的「甲件數」正式改用「0.10」。')
        self.record('「拱格批」這批的「乙件數」正式改用「0.20」。')
        query = ('查閱「拱格批」本批的「甲件數」、「乙件數」與「貨架碼」，只回一行 JSON。'
                 '另加「合計」為「甲件數」與「乙件數」之和。')
        finish = answer_runs.finish

        def revise_before_saving(*args, **kwargs):
            self.record('「拱格批」這批的「甲件數」正式改用「0.30」。')
            return finish(*args, **kwargs)

        with web_model_task(LOCAL_LOOKUP):
            old = self.chat.ask(self.sid, query)
            stale = f'撤回批次 JSON #{old["id"]} 的「貨架碼」。'
            with patch.object(answer_runs, 'finish', side_effect=revise_before_saving):
                with self.assertRaisesRegex(ValueError, '有效來源已變更'):
                    self.chat.ask(self.sid, stale)
            latest = self.chat.ask(self.sid, query)
            self.assertIn('"貨架碼":"007"', latest['content'])
            waiting = self.chat.ask(self.sid, f'撤回批次 JSON #{latest["id"]} 的「貨架碼」。')
            self.assertIn('「合計」為「0.50」', waiting['content'])
            self.assertIn('請先補上「貨架碼」', waiting['content'])
            self.assertNotIn('007', waiting['content'])
            self.assertIn('「合計」為「0.50」', self.chat.ask(self.sid, query)['content'])
            final = self.chat.ask(self.sid, '正式核定為「008」。')
        self.assertEqual(final['content'], '{"甲件數":"0.30","乙件數":"0.20","貨架碼":"008","合計":0.50}')
        self.assertTrue(validate_database(self.store.path))

    def test_closed_occurrence_time_reply_preserves_an_explicit_opening_selection(self):
        old_open = self.record('「銅窗批」已開批。')
        self.record('「銅窗批」這批的「入庫標籤」確定改用「蜜色」。')
        old_close = self.record('「銅窗批」已結案。')
        self.record('「銅窗批」已開批。')
        self.record('「銅窗批」這批的「入庫標籤」確定改用「灰砂」。')
        with web_model_task(LOCAL_LOOKUP):
            self.chat.ask(self.sid, '目前銅窗批用哪個入庫標籤？')
            selected = self.chat.ask(self.sid, f'開批 #{old_open}。')
            result = self.chat.ask(self.sid, '結案時。')
        self.assertIn('已結案', selected['content'])
        self.assertEqual(result['content'], f'「銅窗批」結案時採用「蜜色」（開批 #{old_open}）。')
        plan = self.store.answer_context(result['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(plan['parent'], selected['id'])
        self.assertEqual(plan['selection']['source']['id'], old_open)
        self.assertEqual(plan['sources']['closed']['id'], old_close)
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root / 'closed-time.paibackup')['path']
        restore_backup(archive, self.root / 'restored-closed-time')
        recovered = Store(self.root / 'restored-closed-time' / 'assistant.sqlite3')
        self.assertEqual(recovered.answer_context(result['id']), self.store.answer_context(result['id']))

    def test_reopened_batch_uses_the_selected_window_and_rechecks_a_late_close(self):
        self.record('入庫標籤平常用「木紋」。')
        self.record('「銅葉批」這批的「入庫標籤」確定改用「金葉」。')
        first_close = self.record('「銅葉批」已結案。')
        self.record('「銅葉批」這批的「入庫標籤」確定改用「失效稿」。')
        current_default = self.record('入庫標籤平常改用「雪紋」。')
        reopen = self.record('「銅葉批」已開批。')
        other = self.record('「銅葉備批」已開批。')
        opening, plan = self.read('銅葉批', historical=True)
        self.assertEqual(plan['schema'], batch_choice_read.OCCURRENCES_SCHEMA)
        self.assertEqual([(row.get('opened', {}).get('id'), row.get('closed', {}).get('id'))
                          for row in plan['occurrences']], [(None, first_close), (reopen, None)])
        with web_model_task(LOCAL_LOOKUP):
            with self.assertRaisesRegex(ValueError, '不在該次追問核對'):
                self.chat.ask(self.sid, f'開批 #{other}。')
            with self.assertRaisesRegex(ValueError, '不在該次追問核對'):
                self.chat.ask(self.sid, f'開批 #{first_close}。')
            earlier = self.chat.ask(self.sid, f'#{first_close}。')
        self.assertEqual(earlier['content'], '金葉')
        now_closed = self.record('「銅葉批」已結案。')
        self.record('入庫標籤平常改用「風紋」。')
        with web_model_task(LOCAL_LOOKUP):
            later = self.chat.ask(self.sid, f'接續批次查閱 #{opening["id"]}，開批 #{reopen}。')
        self.assertEqual(later['content'], '雪紋')
        receipt = self.store.answer_context(later['id'])[batch_choice_read.FIELD]['plan']
        self.assertEqual(receipt['selection']['source']['id'], reopen)
        self.assertEqual(receipt['sources']['default']['id'], current_default)
        self.assertEqual(receipt['sources']['closed']['id'], now_closed)
        self.model.answer.assert_not_called()
        archive = create_backup(self.store.path, self.root / 'occurrences.paibackup')['path']
        restore_backup(archive, self.root / 'restored-occurrences')
        restored = Store(self.root / 'restored-occurrences' / 'assistant.sqlite3')
        self.assertEqual(restored.answer_context(later['id']), self.store.answer_context(later['id']))
