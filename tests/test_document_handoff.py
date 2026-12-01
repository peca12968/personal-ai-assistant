import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from assistant import answer_runs, document_handoff, document_handoff_choice
from assistant.backup import validate_database
from assistant.local_chat_budget import verified_iis_context
from assistant.qwen27_engine import Q8_ALIAS, Qwen27Engine
from assistant.store import Store
from scripts.daily_delivery import WebChatEngine
from scripts.daily_expenses import DailyAssistant
from scripts.learning.runtime import LOCAL_LOOKUP, ModelPowerRequired, report_chat_usage, web_model_task


QUESTION = '附檔交件：依展台附件交班，輸出 JSON，欄位 gap（安全區寬度）保留下限與單位，每項含 value 和 source。'


class DocumentHandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.store = Store(Path(tmp) / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.engine = Mock(display_name='Qwen3.8-27B Q8_0')
        self.engine.describe.return_value = {'model': 'Qwen3.8-27B', 'precision': 'Q8_0'}
        self.chat = DailyAssistant(self.store, WebChatEngine(self.engine))

    def source(self, name='場務.txt', code='YA-19'):
        return self.store.import_document_bytes(
            self.sid, name, f'展台交班 {code}\n安全區至少留 8.60 公分，入口標線另為 2.20 公分。\n'.encode())['id']

    def route(self, replies):
        todo = iter(replies)

        def answer(prompt, cancel=None):
            context = verified_iis_context(prompt)
            messages = Qwen27Engine.format_messages(prompt, alias=Q8_ALIAS)
            self.assertEqual([row['role'] for row in messages], ['system', 'user'])
            self.assertEqual(json.loads(messages[1]['content']), json.loads(json.dumps(context[document_handoff.STAGE]['data'])))
            stage, raw = next(todo)
            self.assertEqual(context[document_handoff.STAGE]['kind'], stage)
            report_chat_usage(127, 4)
            return raw() if callable(raw) else raw

        self.engine.answer.side_effect = answer

    def test_source_options_are_private_and_exact_span_is_replayed(self):
        doc = self.source()
        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])), ('review', '[2]')])
        with web_model_task('chat'):
            result = self.chat.ask(self.sid, QUESTION)
        self.assertEqual(result['content'], '{"gap":{"value":"至少留 8.60 公分","source":"YA-19"}}')
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT role FROM messages ORDER BY id').fetchall()[0][0], 'user')
            self.assertEqual(db.execute('SELECT count(*) FROM messages').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT count(*) FROM answer_runs').fetchone()[0], 1)
        context = self.store.answer_context(result['id'])
        receipt = context[document_handoff.FIELD]
        self.assertEqual(receipt['accepted'][0]['line'], 2)
        self.assertEqual(context['answer_token_usage']['model_calls'], 2)
        self.assertTrue(validate_database(self.store.path))
        receipt['trace'][-1][1] = '[0]'
        with self.assertRaises(ValueError):
            document_handoff.validate(receipt, result['content'], QUESTION)

    def test_same_value_from_an_omitted_document_is_reviewed_independently(self):
        first, second = self.source(), self.source('另外的場務.txt', 'YA-20')
        self.route([('extract', json.dumps([['gap', first, 2, '8.60 公分', 'YA-19']])), ('review', '[2,2]')])
        with web_model_task('chat'):
            result = self.chat.ask(self.sid, QUESTION)
        self.assertIn('要採用哪一筆', result['content'])
        context = self.store.answer_context(result['id'])
        self.assertEqual([row['document'] for row in context[document_handoff.FIELD]['accepted']], [first, second])

    def test_matching_does_not_include_embedded_decimal_or_signed_values(self):
        doc = self.source()
        self.store.import_document_bytes(self.sid, '近似值.txt',
                                         '展台另外的量尺 YA-23\n此處另有 18.60 公分及 -8.60 公分。\n'.encode())
        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])), ('review', '[2]')])
        with web_model_task('chat'):
            result = self.chat.ask(self.sid, QUESTION)
        self.assertEqual(result['content'], '{"gap":{"value":"至少留 8.60 公分","source":"YA-19"}}')

    def test_new_options_preserve_the_minimum_wording_in_its_exact_span(self):
        text = '接縫最少留 4.25 公釐。'
        self.assertNotIn('最少留 4.25 公釐', document_handoff.nearby(text, '4.25 公釐'))
        self.assertIn('最少留 4.25 公釐',
                      document_handoff.nearby(text, '4.25 公釐', schema=document_handoff.SCHEMA))

    def test_v1_receipts_keep_their_original_candidate_selection(self):
        first = self.source()
        self.source('另外的場務.txt', 'YA-20')
        with self.store.connect() as db:
            plan = document_handoff.capture(db, self.sid, QUESTION, schema=document_handoff.SCHEMA_V1)
        replies = iter([json.dumps([['gap', first, 2, '8.60 公分', 'YA-19']]), '[2]'])
        answer, receipt = document_handoff.produce(plan, lambda *_: next(replies))
        self.assertEqual(answer, '{"gap":{"value":"至少留 8.60 公分","source":"YA-19"}}')
        self.assertEqual(document_handoff.validate(receipt, answer, QUESTION), receipt)

    def test_new_document_prevents_commit_after_the_model_returns(self):
        doc = self.source()

        def revoke():
            self.store.import_document_bytes(self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())
            return '[2]'

        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])), ('review', revoke)])
        with web_model_task('chat'), self.assertRaisesRegex(ValueError, '附件|附檔'):
            self.chat.ask(self.sid, QUESTION)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM messages WHERE role='assistant'").fetchone()[0], 0)
            self.assertEqual(db.execute('SELECT status FROM answer_runs').fetchone()[0], 'failed')

    def test_power_and_format_are_checked_before_work(self):
        self.source()
        with self.assertRaises(ModelPowerRequired):
            self.chat.ask(self.sid, QUESTION)
        with web_model_task('chat'), self.assertRaisesRegex(ValueError, '欄位'):
            self.chat.ask(self.sid, '附檔交件：請列出安全區寬度。')
        self.engine.answer.assert_not_called()
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM messages').fetchone()[0], 0)

    def test_explicitly_withdrawn_source_never_reaches_review(self):
        doc = self.source()
        self.store.import_document_bytes(self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())
        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])), ('locate', '[2]')])
        with web_model_task('chat'):
            result = self.chat.ask(self.sid, QUESTION)
        self.assertEqual(result['content'], '請補上安全區寬度的原值與來源。')
        self.assertEqual(self.engine.answer.call_count, 2)


    def pending_choices(self):
        question = '附檔交件：請從展台附件輸出 JSON，欄位 gap（安全區寬度）、close（封簧順序）分別含 value 和 source。'
        codes = ('YA-19', 'YA-20')
        proposals = []
        for code in codes:
            receipt = self.store.import_document_bytes(
                self.sid, f'{code}.txt',
                f'展台交班 {code}\n安全區至少留 8.60 公分。\n封簧先合雙環再推栓。\n'.encode())
            doc = receipt['id']
            proposals.extend([['gap', doc, 2, '至少留 8.60 公分', code],
                              ['close', doc, 3, '先合雙環再推栓', code]])
        self.route([('extract', json.dumps(proposals)), ('review', '[1,1,1,1]')])
        with web_model_task('chat'):
            return self.chat.ask(self.sid, question)

    def test_two_fields_can_be_selected_separately_after_one_source_is_revoked(self):
        root = self.pending_choices()
        with web_model_task(LOCAL_LOOKUP), self.assertRaisesRegex(ValueError, '多欄'):
            self.chat.continue_document_handoff(self.sid, '選用單號 YA-19', root['id'])
        with web_model_task(LOCAL_LOOKUP):
            first = self.chat.continue_document_handoff(self.sid, '「安全區寬度」選用單號 YA-19', root['id'])
        self.assertTrue(first['content'].startswith('封簧順序要採用哪一筆？'))
        self.store.import_document_bytes(self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())
        with web_model_task(LOCAL_LOOKUP):
            second = self.chat.continue_document_handoff(self.sid, '「封簧順序」選用單號 YA-20', first['id'])
            self.assertTrue(second['content'].startswith('安全區寬度要採用哪一筆？'))
            self.assertNotIn('YA-19', second['content'])
            done = self.chat.continue_document_handoff(self.sid, '「安全區寬度」選用單號 YA-20', second['id'])
        self.assertEqual(json.loads(done['content']), {
            'gap': {'value': '至少留 8.60 公分', 'source': 'YA-20'},
            'close': {'value': '先合雙環再推栓', 'source': 'YA-20'},
        })
        receipt = self.store.answer_context(done['id'])[document_handoff_choice.FIELD]
        self.assertEqual(receipt['plan']['root'], root['id'])
        self.assertEqual(len(receipt['plan']['selections']), 2)
        self.assertEqual(self.engine.answer.call_count, 2)
        self.assertTrue(validate_database(self.store.path))

    def test_continuation_revalidates_attachments_in_the_commit_transaction(self):
        root = self.pending_choices()
        finish = answer_runs.finish

        def revoke_before_finish(*args, **options):
            self.store.import_document_bytes(self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())
            return finish(*args, **options)

        with (patch.object(answer_runs, 'finish', side_effect=revoke_before_finish),
              web_model_task(LOCAL_LOOKUP), self.assertRaisesRegex(ValueError, '附件有新增或變更')):
            self.chat.continue_document_handoff(self.sid, '「安全區寬度」選用單號 YA-19', root['id'])
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM messages WHERE role='assistant'").fetchone()[0], 1)
            self.assertEqual(db.execute('SELECT status FROM answer_runs ORDER BY rowid DESC LIMIT 1').fetchone()[0], 'failed')
        self.assertEqual(self.engine.answer.call_count, 2)
        retry = answer_runs.retry_target(self.store, self.sid)
        with web_model_task(LOCAL_LOOKUP):
            resumed = self.chat.continue_document_handoff(self.sid, retry['question'], root['id'], retry=retry)
        self.assertIn('單號 YA-19 已撤回', resumed['content'])
        self.assertEqual(resumed['user_message_id'], retry['user_message_id'])
        self.assertEqual(self.engine.answer.call_count, 2)
        self.assertTrue(validate_database(self.store.path))


    def test_explicit_history_choice_resumes_only_the_named_work_and_its_latest_choices(self):
        original = self.pending_choices()
        with web_model_task(LOCAL_LOOKUP):
            first = self.chat.continue_document_handoff(self.sid, '「安全區寬度」選用單號 YA-19', original['id'])
        original_context = self.store.answer_context(original['id'])
        candidates = original_context[document_handoff.FIELD]['accepted']
        proposals = [[p['key'], p['document'], p['line'], p['value'], p['code']] for p in candidates]
        question = original_context['current_request'].replace('JSON', 'CSV')
        self.route([('extract', json.dumps(proposals)), ('review', '[1,1,1,1]')])
        with web_model_task('chat'):
            unrelated = self.chat.ask(self.sid, question)
        followup = f'接續附檔交件 #{original["id"]}， 「封簧順序」選用單號 YA-20'
        with web_model_task(LOCAL_LOOKUP):
            with self.assertRaisesRegex(ValueError, '重新載入'):
                self.chat.continue_document_handoff(self.sid, followup, unrelated['id'])
            result = self.chat.continue_document_handoff(self.sid, followup, first['id'])
        self.assertEqual(json.loads(result['content']), {
            'gap': {'value': '至少留 8.60 公分', 'source': 'YA-19'},
            'close': {'value': '先合雙環再推栓', 'source': 'YA-20'},
        })
        plan = result[document_handoff_choice.FIELD]['plan']
        self.assertEqual((plan['root'], plan['parent']), (original['id'], first['id']))
        another = self.store.new_session()
        with self.store.connect() as db, self.assertRaisesRegex(ValueError, '核對回答編號'):
            document_handoff_choice.resolve(db, another, followup)
        self.assertEqual(self.engine.answer.call_count, 4)
        self.assertTrue(validate_database(self.store.path))


    def test_scoped_model_uses_only_the_requested_document_and_ignores_unrelated_imports(self):
        doc = self.source()
        self.source('東槽.txt', 'YA-20')
        question = QUESTION.replace('附檔交件：', f'附檔交件：[D{doc}]。')

        def import_unrelated():
            self.source('第三張原單.txt', 'YA-21')
            return '[2]'

        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])),
                    ('review', import_unrelated)])
        original = self.engine.answer.side_effect

        def inspect_scope(prompt, cancel=None):
            stage = verified_iis_context(prompt)[document_handoff.STAGE]
            if stage['kind'] == 'extract':
                self.assertEqual([row[0] for row in stage['data']['文件']], [doc])
            self.assertNotIn('YA-20', prompt)
            return original(prompt, cancel)

        self.engine.answer.side_effect = inspect_scope
        with web_model_task('chat'):
            result = self.chat.ask(self.sid, question)
        self.assertEqual(result['content'], '{"gap":{"value":"至少留 8.60 公分","source":"YA-19"}}')
        self.assertEqual(result['document_count'], 1)
        self.assertTrue(validate_database(self.store.path))

    def test_scoped_handoff_refuses_to_commit_when_a_relevant_note_arrives(self):
        doc = self.source()
        question = QUESTION.replace('附檔交件：', f'附檔交件：[D{doc}]。')

        def revoke():
            self.store.import_document_bytes(self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())
            return '[2]'

        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])), ('review', revoke)])
        with web_model_task('chat'), self.assertRaisesRegex(ValueError, '附檔在核對期間變更'):
            self.chat.ask(self.sid, question)
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM messages WHERE role='assistant'").fetchone()[0], 0)

    def test_scope_rejects_unknown_duplicate_or_foreign_document_ids_before_model_use(self):
        doc = self.source()
        another = self.store.new_session()
        other_doc = self.store.import_document_bytes(another, '其他對話.txt', '來源 HA-70\n數值 3。\n'.encode())['id']
        for refs in (f'[D{doc}]、[D{doc}]', f'[D{other_doc}]', '[D9000]', '[D0001]'):
            with self.subTest(refs=refs), web_model_task('chat'), self.assertRaisesRegex(ValueError, '文件'):
                self.chat.ask(self.sid, QUESTION.replace('附檔交件：', f'附檔交件：{refs}。'))
        self.engine.answer.assert_not_called()
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM messages').fetchone()[0], 0)

    def test_missing_field_on_first_handoff_can_use_a_late_exact_csv_source(self):
        dock = self.store.import_document_bytes(
            self.sid, '館藏交班.txt', '紙樣入藏正式交班 FG-20\n通行淨寬至少留 2.40 公尺。\n'.encode())['id']
        question = f'附檔交件：[D{dock}]。紙樣入藏交班 CSV，欄位 width（通行淨寬）、move（搬運方式）。'
        self.route([('extract', json.dumps([['width', dock, 2, '2.40 公尺', 'FG-20']])),
                    ('review', '[2]'), ('locate', '[]')])
        with web_model_task('chat'):
            root = self.chat.ask(self.sid, question)
        self.assertEqual(root['content'], '請補上搬運方式的原值與來源。')
        other = self.store.new_session()
        foreign = self.store.import_document_bytes(
            other, '另一段對話.txt', '別館正式交班 FG-82\n搬運方式：直立, 不可堆疊\n'.encode())['id']
        correct = self.store.import_document_bytes(
            self.sid, '正式補件.txt', '紙樣入藏正式指令 FG-48\n搬運方式：平放, 不可堆疊\n'.encode())['id']
        with web_model_task(LOCAL_LOOKUP):
            with self.assertRaisesRegex(ValueError, '找不到指定的附件'):
                self.chat.continue_document_handoff(self.sid, f'「搬運方式」採用補件 [D{foreign}:L2]。', root['id'])
            result = self.chat.continue_document_handoff(self.sid, f'「搬運方式」採用補件 [D{correct}:L2]。', root['id'])
        self.assertEqual(result['content'], 'field,value,source\nwidth,至少留 2.40 公尺,FG-20\nmove,"平放, 不可堆疊",FG-48')
        plan = self.store.answer_context(result['id'])[document_handoff_choice.FIELD]['plan']
        self.assertEqual(plan['supplements'][0]['line_text'], '搬運方式：平放, 不可堆疊')
        self.assertEqual(self.engine.answer.call_count, 3)
        self.assertTrue(validate_database(self.store.path))

    def test_supplement_withdrawn_at_commit_does_not_issue_a_result(self):
        dock = self.source('入口規範.txt')
        question = QUESTION.replace('附檔交件：', f'附檔交件：[D{dock}]。')
        self.route([('extract', '[]'), ('locate', '[]')])
        with web_model_task('chat'):
            root = self.chat.ask(self.sid, question)
        doc = self.store.import_document_bytes(
            self.sid, '新規範.txt', '展台正式核定 YA-20\n安全區寬度：至少留 9.30 公分\n'.encode())['id']
        command = f'「安全區寬度」採用補件 [D{doc}:L2]。'
        finish = answer_runs.finish

        def withdraw(*args, **options):
            note = f'展台撤回 YA-40\n撤回 [D{doc}] 單號 YA-20。\n'
            self.store.import_document_bytes(self.sid, '撤回.txt', note.encode())
            return finish(*args, **options)

        with (patch.object(answer_runs, 'finish', side_effect=withdraw), web_model_task(LOCAL_LOOKUP),
              self.assertRaisesRegex(ValueError, '補件已撤回')):
            self.chat.continue_document_handoff(self.sid, command, root['id'])
        with self.store.connect() as db:
            self.assertEqual(db.execute("SELECT id FROM messages WHERE role='assistant'").fetchone()[0], root['id'])
            self.assertEqual(db.execute("SELECT count(*) FROM messages WHERE role='assistant'").fetchone()[0], 1)
        self.assertEqual(self.engine.answer.call_count, 2)

    def test_same_supplement_label_in_two_jobs_uses_the_specified_pending_job(self):
        roots = []
        for room, code in [('北館', 'VR-20'), ('南館', 'VR-21')]:
            doc = self.store.import_document_bytes(
                self.sid, f'{room}活動.txt', f'{room}映演交接 {code}\n設備已準備。\n'.encode())['id']
            question = f'附檔交件：[D{doc}]。{room}映演交班 JSON，欄位 cutoff（報到截止）。'
            self.route([('extract', '[]'), ('locate', '[]')])
            with web_model_task('chat'):
                roots.append(self.chat.ask(self.sid, question))

        held = []
        alias = '最晚簽到時刻'
        for index, (room, cutoff, code) in enumerate([('北館', '18:20', 'VR-30'), ('南館', '19:35', 'VR-31')]):
            doc = self.store.import_document_bytes(
                self.sid, f'{room}報到補件.txt', f'{room}正式映演 {code}\n{alias}：{cutoff}\n'.encode())['id']
            root = roots[index]['id']
            question = f'接續附檔交件 #{root}，「報到截止」採用補件 [D{doc}:L2]。'
            with web_model_task(LOCAL_LOOKUP):
                result = self.chat.continue_document_handoff(self.sid, question, root)
            self.assertIn(f'補件 [D{doc}:L2] 的欄名是「{alias}」', result['content'])
            held.append(result['id'])

        confirm = f'確認補件欄名為「{alias}」。'
        with web_model_task(LOCAL_LOOKUP):
            south = self.chat.continue_document_handoff(self.sid, confirm, held[1])
            north = self.chat.continue_document_handoff(
                self.sid, f'接續附檔交件 #{roots[0]["id"]}，{confirm}', held[0])
        self.assertEqual(json.loads(north['content']), {'cutoff': {'value': '18:20', 'source': 'VR-30'}})
        self.assertEqual(json.loads(south['content']), {'cutoff': {'value': '19:35', 'source': 'VR-31'}})
        self.assertEqual(self.engine.answer.call_count, 4)
        self.assertTrue(validate_database(self.store.path))


    def test_scoped_source_already_withdrawn_by_a_note_outside_the_document_scope(self):
        doc = self.source()
        note = self.store.import_document_bytes(
            self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())['id']
        question = QUESTION.replace('附檔交件：', f'附檔交件：[D{doc}]。')
        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])), ('locate', '[2]')])
        with web_model_task('chat'):
            result = self.chat.ask(self.sid, question)
        self.assertEqual(result['content'], '請補上安全區寬度的原值與來源。')
        receipt = self.store.answer_context(result['id'])[document_handoff.FIELD]
        self.assertEqual([row['id'] for row in receipt['plan']['revocations']], [note])
        self.assertTrue(validate_database(self.store.path))


    def test_scoped_root_distinguishes_qualified_withdrawal_from_duplicate_code(self):
        retired = self.source('西槽.txt')
        current = self.source('東槽.txt')
        note = self.store.import_document_bytes(
            self.sid, '西槽撤回.txt', f'展台撤回 YA-40\n撤回 [D{retired}] 單號 YA-19。\n'.encode())['id']
        for doc in [retired, current]:
            responses = [('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']]))]
            self.route(responses + ([('locate', '[2]')] if doc == retired else [('review', '[2]')]))
            question = QUESTION.replace('附檔交件：', f'附檔交件：[D{doc}]。')
            with web_model_task('chat'):
                answer = self.chat.ask(self.sid, question)
            receipt = self.store.answer_context(answer['id'])[document_handoff.FIELD]
            if doc == retired:
                self.assertEqual(answer['content'], '請補上安全區寬度的原值與來源。')
                self.assertEqual(receipt['plan']['withdrawn'], [retired])
                self.assertEqual([entry['id'] for entry in receipt['plan']['revocations']], [note])
            else:
                self.assertEqual(answer['content'], '{"gap":{"value":"至少留 8.60 公分","source":"YA-19"}}')
                self.assertEqual(receipt['plan']['revocations'], [])
        self.assertTrue(validate_database(self.store.path))

    def test_scoped_root_preserves_ambiguity_and_original_code_witness_on_restore(self):
        doc = self.source('西槽.txt')
        witness = self.source('東槽.txt')
        note = self.store.import_document_bytes(self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())['id']
        self.route([('extract', json.dumps([['gap', doc, 2, '8.60 公分', 'YA-19']])), ('review', '[2]')])
        question = QUESTION.replace('附檔交件：', f'附檔交件：[D{doc}]。')
        with web_model_task('chat'):
            answer = self.chat.ask(self.sid, question)
        self.assertTrue(answer['content'].startswith(f'撤回紀錄 [D{note}] 的單號 YA-19 指向哪一份原件？'))
        receipt = self.store.answer_context(answer['id'])[document_handoff.FIELD]
        self.assertEqual(receipt['plan']['withdrawn'], [])
        self.assertEqual(receipt['plan']['ambiguous'], [doc])
        self.assertEqual([entry['id'] for entry in receipt['plan']['code_witnesses']], [witness])
        self.assertEqual(receipt['accepted'], [])
        self.assertEqual([entry['document'] for entry in receipt['held']], [doc])
        self.source('後來新增.txt')
        with web_model_task(LOCAL_LOOKUP):
            message = f'接續附檔交件 #{answer["id"]}，確認撤回紀錄 [D{note}] 單號 YA-19 指向 [D{witness}]。'
            result = self.chat.continue_document_handoff(self.sid, message, answer['id'])
        self.assertEqual(result['content'], '{"gap":{"value":"至少留 8.60 公分","source":"YA-19"}}')
        self.assertEqual(self.engine.answer.call_count, 2)
        self.assertTrue(validate_database(self.store.path))


    def test_scoped_note_cannot_revoke_an_original_imported_after_it(self):
        note = self.store.import_document_bytes(
            self.sid, '先匯入的撤回.txt', '展台撤回 YA-40\n撤回 [D2] 單號 YA-19。\n'.encode())['id']
        doc = self.source()
        self.assertEqual((note, doc), (1, 2))
        question = QUESTION.replace('附檔交件：', f'附檔交件：[D{doc}]。')
        with web_model_task('chat'), self.assertRaisesRegex(ValueError, '先匯入的原件'):
            self.chat.ask(self.sid, question)
        self.engine.answer.assert_not_called()

    def test_initial_review_uncertainty_only_retires_with_its_actual_source(self):
        retired = self.source('南室主單.txt')
        fallback = self.source('南室覆檢.txt', 'YA-20')
        duplicate = self.source('北室主單.txt')
        note = self.store.import_document_bytes(
            self.sid, '撤回.txt', '展台撤回 YA-40\n撤回單號 YA-19。\n'.encode())['id']
        question = QUESTION.replace('附檔交件：', f'附檔交件：[D{retired}]、[D{fallback}]。')
        self.route([('extract', json.dumps([
            ['gap', retired, 2, '8.60 公分', 'YA-19'], ['gap', fallback, 2, '8.60 公分', 'YA-20'],
        ])), ('review', '[-1,2]')])
        with web_model_task('chat'):
            root = self.chat.ask(self.sid, question)
        self.assertIn(f'[D{retired}]、[D{duplicate}]', root['content'])
        root_receipt = self.store.answer_context(root['id'])[document_handoff.FIELD]
        self.assertEqual(root_receipt['pending_review'], [['gap', retired]])
        self.assertEqual(root_receipt['held'], [])
        self.assertEqual(root_receipt['accepted'][0]['document'], fallback)
        with web_model_task(LOCAL_LOOKUP):
            answer = self.chat.continue_document_handoff(
                self.sid, f'確認撤回紀錄 [D{note}] 單號 YA-19 指向 [D{retired}]。', root['id'])
        self.assertEqual(answer['content'], '{"gap":{"value":"至少留 8.60 公分","source":"YA-20"}}')
        self.assertEqual(self.engine.answer.call_count, 2)
        self.assertTrue(validate_database(self.store.path))

    def test_confirming_one_withdrawal_keeps_another_field_and_resumes_the_held_choice(self):
        first = self.source()
        gap = self.source('主入口.txt', 'YA-20')

        def closure(name, code):
            return self.store.import_document_bytes(
                self.sid, name, f'北棚交班 {code}\n封簧先合雙環再推栓。\n'.encode())['id']

        selected = closure('北棚封簧.txt', 'XB-31')
        other = closure('北棚備用.txt', 'XB-33')
        outside = closure('南棚封簧.txt', 'XB-31')
        scope = '、'.join(f'[D{doc}]' for doc in (first, gap, selected, other))
        question = f'附檔交件：{scope}。北棚交班 JSON，欄位 gap（安全區寬度）、close（封簧順序）。'
        self.route([('extract', json.dumps([
            ['gap', first, 2, '至少留 8.60 公分', 'YA-19'], ['gap', gap, 2, '至少留 8.60 公分', 'YA-20'],
            ['close', selected, 2, '先合雙環再推栓', 'XB-31'], ['close', other, 2, '先合雙環再推栓', 'XB-33'],
        ])), ('review', '[1,1,1,1]')])
        with web_model_task('chat'):
            root = self.chat.ask(self.sid, question)
        with web_model_task(LOCAL_LOOKUP):
            locked = self.chat.continue_document_handoff(self.sid, '選用單號 YA-20', root['id'])
            note = self.store.import_document_bytes(
                self.sid, '撤回單.txt', '封簧撤回 XB-40\n撤回單號 XB-31。\n'.encode())['id']
            held = self.chat.continue_document_handoff(self.sid, '選用單號 XB-31', locked['id'])
            later = self.store.import_document_bytes(
                self.sid, '追加撤回單.txt', '封簧撤回 XB-41\n撤回單號 XB-31。\n'.encode())['id']
            confirm = '確認撤回紀錄 [D{}] 單號 XB-31 指向 [D{}]。'.format
            with self.assertRaisesRegex(ValueError, '追問中的撤回文件'):
                self.chat.continue_document_handoff(self.sid, confirm(later, outside), held['id'])
            partial = self.chat.continue_document_handoff(self.sid, confirm(note, outside), held['id'])
            self.assertNotIn(f'撤回紀錄 [D{note}]', partial['content'])
            self.assertIn(f'撤回紀錄 [D{later}]', partial['content'])
            done = self.chat.continue_document_handoff(self.sid, confirm(later, outside), partial['id'])
        self.assertEqual(json.loads(done['content']), {
            'gap': {'value': '至少留 8.60 公分', 'source': 'YA-20'},
            'close': {'value': '先合雙環再推栓', 'source': 'XB-31'},
        })
        plan = self.store.answer_context(done['id'])[document_handoff_choice.FIELD]['plan']
        self.assertEqual([row['document'] for row in plan['selections']], [gap, selected])
        self.assertEqual(len(plan['confirmation_ids']), 2)
        self.assertEqual(self.engine.answer.call_count, 2)
        self.assertTrue(validate_database(self.store.path))
