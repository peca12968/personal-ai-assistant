import json
from pathlib import Path
import tempfile
import unittest

from assistant import local_chat_budget, named_topics
from assistant.backup import create_backup, restore_backup
from assistant.engine import Assistant, EngineError, render_prompt
from assistant.store import Store
from scripts.daily_expenses import DailyAssistant
from scripts.evaluate_understanding import seed_history


class Recorder:
    def __init__(self):
        self.prompts = []
        self.interrupt = False

    def answer(self, prompt, cancel=None):
        self.prompts.append(prompt)
        if self.interrupt:
            raise EngineError('合成中斷', 'cancelled')
        return '已整理目前條件。'


class NamedTopicTests(unittest.TestCase):
    question = '回到「青禾補貨」的事。依最後確認，倉別和箱數是什麼？'

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.engine = Recorder()
        self.app = DailyAssistant(self.store, self.engine)

    def add(self, *rows):
        return seed_history(self.store, self.sid, [('user', row) for row in rows])

    def context(self, question=None):
        return self.app.prepare_context(self.sid, question or self.question)

    def test_older_named_sources_reach_daily_prompt_with_order_and_exact_original_text(self):
        opening = '換個話題，談「青禾補貨」。先送北倉 11 箱。'
        update = '更正：改送東倉 7 箱。'
        self.add('先記錄通用流程。')
        source_ids = self.add(opening, update)
        self.add('話題：「青禾補貨備案」。南倉 19 箱。')
        other = self.store.new_session()
        self.store.add_message(other, 'user', '話題：「青禾補貨」。不要混入其他對話。')
        self.store.add_message(self.sid, 'assistant', '舊助理推測為西倉。')
        self.add(*(f'其他主題第 {n} 項。' for n in range(230)))
        result = self.app.ask(self.sid, self.question)
        context = self.store.answer_context(result['id'])
        topic = context['named_topic']
        self.assertEqual(topic['status'], 'found')
        self.assertEqual(topic['sources'], [{'message_id': mid, 'content': raw}
                         for mid, raw in zip(source_ids, (opening, update), strict=True)])
        self.assertNotIn(update, json.dumps(context['earlier_user_excerpts'], ensure_ascii=False))
        self.assertEqual(self.engine.prompts, [render_prompt(context)])
        self.assertIn('東倉 7 箱', self.engine.prompts[0])
        backup = create_backup(self.store.path, self.root / 'named.paibackup')
        restore_backup(backup['path'], self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        self.assertEqual(restored.answer_context(result['id'])['named_topic'], topic)

    def test_returns_join_same_title_but_duplicate_opening_is_ambiguous(self):
        opening = '話題：「青禾補貨」。第一版用北倉。'
        resumed = '回到「青禾補貨」。換成東倉。'
        followup = '再更正為 9 箱。'
        self.add(opening, '談「青禾補貨備案」。備案仍用北倉。', resumed, followup,
                 '換個題目。這是另外的工作。')
        topic = self.context()['named_topic']
        self.assertEqual([row['content'] for row in topic['sources']], [opening, resumed, followup])
        self.add('先談「青禾補貨」。這是一個另外的安排。')
        topic = self.context()['named_topic']
        self.assertEqual((topic['status'], topic['sources']), ('ambiguous', []))

    def test_excessive_rows_or_truncated_sources_are_reported_without_partial_topic(self):
        opening = '話題：「青禾補貨」。安排尚待確認。'
        self.add(opening, '更正：' + '重' * named_topics.MAX_SOURCE_CHARS)
        topic = self.context()['named_topic']
        self.assertEqual((topic['status'], topic['sources']), ('source_limit', []))
        question = '回到「新倉」。請列出最後計畫。'
        self.add('話題：「新倉」。安排尚待確認。', *('仍在討論。' for _ in range(8)))
        topic = self.context(question)['named_topic']
        self.assertEqual((topic['status'], topic['sources']), ('source_limit', []))

    def test_outside_search_window_and_similar_title_are_distinct_from_a_match(self):
        self.add('話題：「青禾補貨」。早期原話。')
        self.add(*(f'其他第 {n} 項。' for n in range(named_topics.MAX_USER_MESSAGES)))
        self.add('回到「青禾補貨」。留下無法與開頭核對的原話。',
                 '談「青禾補貨備案」。只有備案。')
        topic = self.context()['named_topic']
        self.assertEqual(topic['status'], 'not_found')
        self.assertTrue(topic['history_limited'])
        self.assertEqual(topic['scanned_user_messages'], named_topics.MAX_USER_MESSAGES)
        self.assertEqual(topic['sources'], [])

    def test_only_direct_named_returns_read_and_isolated_turns_end_named_scope(self):
        opening = '話題：「青禾補貨」。倉別先用北倉。'
        self.add(opening)
        Assistant(self.store, self.engine).ask(self.sid, '記住事實：私人記錄 AC-347')
        self.add('只根據這則訊息回答。這是獨立資料。', '這一段仍不屬於舊話題。')
        topic = self.context()['named_topic']
        self.assertEqual([row['content'] for row in topic['sources']], [opening])
        for question in ('翻譯「回到『青禾補貨』。請列出進度。」',
                         '回到「青禾補貨」。不要沿用前文，請寫新計畫。',
                         '回到「青禾補貨」。請只根據本則訊息回答。'):
            with self.subTest(question=question):
                self.assertNotIn('named_topic', self.context(question))

    def test_retry_does_not_reuse_the_question_as_a_historical_source(self):
        opening = '話題：「青禾補貨」。以東倉為準。'
        self.add(opening, '話題：「山城物流」。請先檢查地址。')
        self.engine.interrupt = True
        with self.assertRaises(EngineError):
            self.app.ask(self.sid, self.question)
        self.engine.interrupt = False
        result = self.app.retry(self.sid)
        context = self.store.answer_context(result['id'])
        self.assertEqual([row['content'] for row in context['named_topic']['sources']], [opening])
        self.assertEqual(context['retry_of']['previous_status'], 'cancelled')

    def test_natural_returns_bind_exact_work_and_stop_at_other_work(self):
        first = '銀丘庫換鎖甲組'
        second = '銀丘庫換鎖乙組'
        opening, _ = self.add(f'話題：「{first}」。先借用 17 號鑰匙。', f'話題：「{second}」。用 29 號鑰匙。')
        resume, correction, *_ = self.add(f'「{first}」接下來準備新鎖。', '更正：甲組改用 18 號。',
                                          f'關於「{second}」，目前先清點工具。', '更正：乙組改用 21 號。')
        question = f'先前的「{first}」目前要用哪一把鑰匙？'
        self.assertEqual([row['message_id'] for row in self.context(question)['named_topic']['sources']],
                         [opening, resume, correction])
        self.engine.interrupt = True
        with self.assertRaises(EngineError):
            self.app.ask(self.sid, question)
        self.engine.interrupt = False
        result = self.app.retry(self.sid)
        saved = self.store.answer_context(result['id'])['named_topic']
        self.assertEqual([row['message_id'] for row in saved['sources']], [opening, resume, correction])
        self.assertEqual(self.context('回到「銀丘庫換鎖甲組」。查鑰匙。')['named_topic']['status'], 'found')

    def test_shared_natural_name_asks_only_for_the_work_without_a_model(self):
        first, second = '海岬文冊裝箱早班', '海岬文冊裝箱晚班'
        self.add(f'話題：「{first}」。準備早班原件。', f'話題：「{second}」。準備晚班原件。')
        question = '「海岬文冊裝箱」接下來要準備什麼？'
        result = self.app.ask(self.sid, question)
        saved = self.store.answer_context(result['id'])
        self.assertEqual(self.engine.prompts, [])
        self.assertEqual(saved['answer_origin'], 'local_tool')
        self.assertEqual(saved['named_topic']['sources'], [])
        self.assertIn(f'「{first}」、「{second}」', result['content'])
        self.assertNotIn('原件', result['content'])
        backup = create_backup(self.store.path, self.root / 'shared.paibackup')
        restore_backup(backup['path'], self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        self.assertEqual(restored.answer_context(result['id']), saved)
        with self.store.connect() as db:
            bad = json.loads(json.dumps(saved))
            bad['named_topic']['natural_reference']['matches'][0]['title'] = '海岬文冊裝箱別班'
            with self.assertRaisesRegex(ValueError, named_topics.SOURCE_CHANGED):
                named_topics.validate_saved(db, result['id'], bad)

    def test_natural_recall_requires_verified_names_and_an_ordinary_continuation(self):
        self.add('話題：「銀丘庫換鎖甲組」。甲組先使用藍盒。',
                 '話題：「銀丘庫換鎖乙組」。乙組先使用紅盒。')
        for question in (
            '「沒有開過的那件事」現在進度如何？',
            '「銀丘庫換鎖甲」現在進度如何？',
            '「銀丘庫換鎖甲組」請翻譯工作名稱。',
            '翻譯『「銀丘庫換鎖甲組」現在要做什麼？』',
            '「銀丘庫換鎖甲組」接著與「銀丘庫換鎖乙組」比較。',
            '「銀丘庫換鎖甲組」現在先做什麼？只根據本則訊息回答。',
        ):
            with self.subTest(question=question):
                self.assertNotIn('named_topic', self.context(question))
        self.add('話題：「銀丘庫換鎖甲組」。今天的新工作使用黃盒。')
        question = '「銀丘庫換鎖甲組」現在要找哪個盒子？'
        context = self.context(question)
        self.assertEqual(context['named_topic']['status'], 'ambiguous')
        self.assertIn('訊息 #', named_topics.clarification(context))

    def test_natural_only_clause_keeps_originals_with_format_in_same_sentence(self):
        first, second = '林畔借用甲冊', '林畔借用乙冊'
        opening = f'話題：「{first}」。先找青色索引。'
        update = '正式更正：先找靛色索引。'
        self.add(opening, update, f'話題：「{second}」。先找紫色索引。')
        question = f'「{first}」現在要找什麼？'
        for suffix, include_other in (
            ('請用一段話，只依這件工作的使用者原話。', False),
            ('例如「只依這件工作的使用者原話」。', True),
            ('如果想縮短，可以只依這件工作的使用者原話。', True),
        ):
            with self.subTest(suffix=suffix):
                prompt = local_chat_budget.named_topic_layout(self.context(question + suffix))
                data = json.loads(prompt[-1]['content'])
                self.assertEqual('其他對話' in data, include_other)
                self.assertEqual([row[1] for row in data['同件使用者原話']], [opening, update])

    def test_choice_resumes_saved_question_after_restoring_pending_exchange(self):
        first, second = '溪原圖卡返還甲組', '溪原圖卡返還乙組'
        opening = f'話題：「{second}」。先核對白卡，再交到走廊桌。'
        correction = '正式更正：交到北窗櫃，白卡仍須先核對。'
        _, anchor, update = self.add(f'話題：「{first}」。交到石臺。', opening, correction)
        original = '「溪原圖卡返還」現在怎麼交回？請用一句話，只依這件工作的使用者原話。'
        parent = self.app.ask(self.sid, original)
        self.assertIn('請回覆要接續的完整工作名稱', parent['content'])
        backup = create_backup(self.store.path, self.root / 'before-choice.paibackup')
        restore_backup(backup['path'], self.root / 'pending-restored')
        restored = Store(self.root / 'pending-restored' / 'assistant.sqlite3')
        engine = Recorder()
        app = DailyAssistant(restored, engine)
        result = app.ask(self.sid, second)
        self.assertEqual(len(engine.prompts), 1)
        context = restored.answer_context(result['id'])
        self.assertEqual(context['current_request'], second)
        self.assertEqual(context['named_topic'][named_topics.CHOICE],
                         {'answer_id': parent['id'], 'opening_id': anchor, 'request': original})
        data = json.loads(local_chat_budget.named_topic_layout(context)[-1]['content'])
        self.assertEqual(data['本輪要求'], original)
        self.assertEqual(data['同件使用者原話'], [[anchor, opening], [update, correction]])
        self.assertNotIn('其他對話', data)
        checked = create_backup(restored.path, self.root / 'after-choice.paibackup')
        restore_backup(checked['path'], self.root / 'completed-restored')
        self.assertEqual(Store(self.root / 'completed-restored' / 'assistant.sqlite3').answer_context(result['id']),
                         context)
        with restored.connect() as db:
            altered = json.loads(json.dumps(context))
            altered['named_topic'][named_topics.CHOICE]['opening_id'] = anchor + 1
            with self.assertRaisesRegex(ValueError, named_topics.SOURCE_CHANGED):
                named_topics.validate_saved(db, result['id'], altered)

    def test_same_name_choice_requires_one_of_the_displayed_opening_ids(self):
        title = '晴川倉歸還登記'
        first, update, second, _ = self.add(f'話題：「{title}」。甲批次在北櫃交件。',
                                              '正式更正：甲批次改至值班桌。',
                                              f'話題：「{title}」。乙批次在西櫃交件。',
                                              '正式確認：乙批次已換包裝。')
        parent = self.app.ask(self.sid, f'「{title}」現在要交到哪？')
        self.assertIn(f'訊息 #{first}', parent['content'])
        self.assertIn(f'訊息 #{second}', parent['content'])
        self.assertNotIn('named_topic', self.context(title))
        self.assertNotIn('named_topic', self.context(f'訊息 #{update}'))
        question = f'訊息 #{first}'
        self.engine.interrupt = True
        with self.assertRaises(EngineError):
            self.app.ask(self.sid, question)
        self.engine.interrupt = False
        reply = self.app.retry(self.sid)
        topic = self.store.answer_context(reply['id'])['named_topic']
        self.assertEqual([source['message_id'] for source in topic['sources']], [first, update])
        self.assertEqual(topic[named_topics.CHOICE]['opening_id'], first)

    def test_an_intervening_turn_or_other_chat_cannot_supply_a_pending_choice(self):
        first, second = '梧石館簽交上午', '梧石館簽交午後'
        self.add(f'話題：「{first}」。先核對文件。', f'話題：「{second}」。先核對推車。')
        self.app.ask(self.sid, '「梧石館簽交」現在先做什麼？')
        other = self.store.new_session()
        self.assertNotIn('named_topic', self.app.prepare_context(other, second))
        self.assertNotIn('named_topic', self.context(f'請用「{second}」寫一段詩。'))
        self.add('換個話題。先整理茶水間。')
        self.store.add_message(self.sid, 'assistant', '茶水間可以先收紙杯。')
        self.assertNotIn('named_topic', self.context(second))

    def test_deferred_choice_uses_current_scoped_corrections_and_original_question(self):
        from assistant.html_chat import answer_source

        first, second = '堤岸館筆盒上午', '堤岸館筆盒下午'
        anchor, _ = self.add(f'話題：「{first}」。先檢查白繩，再放在東廊櫃。',
                             f'話題：「{second}」。先點名，再放到灰架。')
        original = '「堤岸館筆盒」現在要先檢查什麼、放哪裡？請用一句話，只依這件工作的使用者原話。'
        parent = self.app.ask(self.sid, original)
        card = answer_source(self.store.answer_context(parent['id']), message_id=parent['id'])
        self.assertEqual(card['label'], f'工作確認 #{parent["id"]}')
        question = f'接續訊息 #{parent["id"]}，選「{first}」'
        self.assertIn(question, card['detail'])
        self.app.ask(self.sid, '換個話題。先整理茶水間。')
        update, _, _ = self.add(f'回到「{first}」。正式更正：放到北窗櫃，白繩照查。',
                                 f'回到「{second}」。正式更正：下午放到石架。',
                                 '有人曾說下午應放到藍櫃。')
        reply = self.app.ask(self.sid, question)
        context = self.store.answer_context(reply['id'])
        topic = context['named_topic']
        self.assertEqual(topic[named_topics.CHOICE]['request'], original)
        self.assertEqual([row['message_id'] for row in topic['sources']], [anchor, update])
        data = json.loads(local_chat_budget.named_topic_layout(context)[-1]['content'])
        self.assertEqual(data['本輪要求'], original)
        self.assertNotIn('其他對話', data)
        self.assertNotIn('下午放到石架', data['同件使用者原話'][-1][1])
        backup = create_backup(self.store.path, self.root / 'deferred.paibackup')
        restore_backup(backup['path'], self.root / 'deferred-restored')
        self.assertEqual(Store(self.root / 'deferred-restored' / 'assistant.sqlite3').answer_context(reply['id']),
                         context)

    def test_deferred_choice_holds_withdrawn_or_new_duplicate_and_accepts_opening_id(self):
        first, second = '蘆端館燈繩備用', '蘆端館燈繩領用'
        anchor, _ = self.add(f'話題：「{first}」。備用批次用灰櫃。', f'話題：「{second}」。領用批次用長桌。')
        parent = self.app.ask(self.sid, '「蘆端館燈繩」接下來放在哪？')
        stem = f'接續訊息 #{parent["id"]}，選'
        self.add(f'話題：「{first}」。另開一批用西櫃。')
        question = stem + f'「{first}」'
        self.assertEqual(self.context(question)['named_topic']['status'], 'ambiguous')
        repeated = self.app.ask(self.sid, question)
        self.assertIn('同名批次', repeated['content'])
        self.assertEqual(self.engine.prompts, [])
        by_id = stem + f'訊息 #{anchor}'
        topic = self.context(by_id)['named_topic']
        self.assertEqual(topic['status'], 'found')
        self.assertEqual([row['message_id'] for row in topic['sources']], [anchor])
        self.add(f'撤回工作訊息 #{anchor}。')
        cancelled = self.app.ask(self.sid, by_id)
        self.assertIn('已撤回', cancelled['content'])
        self.assertEqual(self.store.answer_context(cancelled['id'])['named_topic']['sources'], [])
        self.assertEqual(self.engine.prompts, [])

    def test_deferred_choice_rejects_another_session_or_an_unlisted_candidate(self):
        first, second = '晚汀館票根甲', '晚汀館票根乙'
        self.add(f'話題：「{first}」。保留一張票根。', f'話題：「{second}」。保留兩張票根。')
        parent = self.app.ask(self.sid, '「晚汀館票根」目前要留幾張？')
        other = self.store.new_session()
        for sid, choice in ((other, first), (self.sid, '晚汀館銀票根')):
            with self.subTest(sid=sid, choice=choice), self.assertRaisesRegex(ValueError, named_topics.CHOICE_UNAVAILABLE):
                self.app.ask(sid, f'接續訊息 #{parent["id"]}，選「{choice}」')
        self.assertEqual(self.engine.prompts, [])

    def test_named_overflow_preserves_full_context_and_declines_specialized_or_forged_inputs(self):
        self.add('話題：「青禾補貨」。以東倉為準。', '換個話題。現在談其他事項。')
        context = self.context()
        original = render_prompt(context)
        recovered = local_chat_budget.recovery_prompt(original)
        boundary = local_chat_budget.DATA_BOUNDARY
        guide, _, payload = recovered.rpartition(boundary)
        self.assertEqual(guide, local_chat_budget.GUIDANCE + named_topics.GUIDANCE)
        self.assertEqual(payload, original.rpartition(boundary)[2])
        for extra in ({'image_inputs': [{'id': 1}]},
                      {'documents': {'catalog': [{'id': 1}], 'excerpts': []}},
                      {'named_topic': {**context['named_topic'], 'title': '偽造題名'}},
                      {'current_request': '回到「青禾補貨」。請上傳原始資料。'}):
            with self.subTest(extra=extra):
                self.assertIsNone(local_chat_budget.recovery_prompt(render_prompt({**context, **extra})))
