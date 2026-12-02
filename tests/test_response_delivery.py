import json
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

from assistant import response_delivery as evidence
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import Assistant, EngineError, render_prompt
from assistant.local_models import CHAT_ADMISSION_ENV, CHAT_BUDGET_DETAILS_ENV
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine, extract
from scripts.learning.runtime import model_launch_ticket, web_model_task


class Raw:
    display_name = 'controlled fixture'

    def __init__(self, text):
        self.text, self.prompts = text, []

    def describe(self):
        return {'kind': 'fixture'}

    def answer(self, prompt, cancel=None):
        self.prompts.append(prompt)
        return self.text


class IdentifierDeliveryTests(unittest.TestCase):
    def test_short_question_and_complete_object_field_match(self):
        for name in ('白盒', '大白盒', 'A盒', '袋'):
            for verb in ('', '請問', '請查'):
                q = f'{verb}{name}代碼？只輸出代碼。'
                raw = f'藍盒的代碼是 K73。{name}上的代碼是 P19。'
                self.assertEqual(extract(q, raw), 'P19')

    def test_preserve_wrong_object_or_field(self):
        for q, raw in [
            ('請問大白盒代碼？只輸出代碼。', '白盒的代碼是 P19。'),
            ('請問白盒代碼？只輸出代碼。', '大白盒的代碼是 P19。'),
            ('請問白盒序號？只輸出代碼。', '白盒的代碼是 P19。'),
            ('請問白盒序號？只輸出代碼。', '白盒的序號是 P19。'),
            ('白盒代碼？只輸出代碼。', '白盒的型號是 P19。'),
            ('白盒代碼？只輸出代碼。', '白盒代碼是 P19。藍盒代碼是 K73。'),
        ]:
            with self.subTest(q=q, raw=raw):
                self.assertEqual(extract(q, raw), raw)

    def test_preserve_conflicting_or_multiple_questions(self):
        for q in ('白盒代碼？只輸出代碼。', '請問白盒代碼？只輸出代碼。'):
            raw = '白盒的代碼是 P19。白盒的代碼是 K73。'
            self.assertEqual(extract(q, raw), raw)
        raw = '白盒的代碼是 P19。'
        for q in ('藍盒代碼？白盒代碼？只輸出代碼。',
                  '白盒或藍盒代碼？只輸出代碼。',
                  '引用「白盒代碼？」。只輸出代碼。',
                  '請說明白盒代碼？只輸出代碼。'):
            self.assertEqual(extract(q, raw), raw)

    def test_only_preserve_conflict_for_same_object_and_field(self):
        q = '白盒代碼？只輸出代碼。'
        raw = '藍盒的代碼是 K73。白盒的型號是 M28。白盒的代碼是 P19。'
        self.assertEqual(extract(q, raw), 'P19')
        self.assertEqual(extract(q, '白盒的代碼是 P19。白盒的代碼是 P19。'), 'P19')


class DeliveryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.store = Store(self.root / 'original' / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.raw = Raw('藍盒的代碼是 K73。白盒上的代碼是 P19。')
        self.engine = DailyLocalEngine(self.raw)
        self.question = '白盒代碼？只輸出代碼。'

    def answer(self):
        return Assistant(self.store, self.engine).ask(self.sid, self.question)

    def test_atomic_saved_raw_and_visible_answer_without_prompt_change(self):
        answer = self.answer()
        self.assertEqual(answer['content'], 'P19')
        receipt = evidence.read(self.store, answer['id'])
        self.assertEqual(receipt['raw_answer'], self.raw.text)
        self.assertEqual(receipt['delivered_sha256'], evidence.digest('P19'))
        self.assertEqual(len(self.raw.prompts), 1)
        self.assertEqual(render_prompt(self.store.answer_context(answer['id'])), self.raw.prompts[0])
        self.assertIn(self.raw.text, evidence.describe(self.store, answer['id']))
        self.assertTrue(evidence.describe(self.store, answer['id']).endswith('P19'))
        Assistant(self.store, self.engine).ask(self.sid, '你剛剛回了什麼？')
        self.assertNotIn(self.raw.text, self.raw.prompts[-1])

    def test_single_line_json_removes_only_layout_and_replays_raw(self):
        self.question = '東班點收請交單行 JSON。保留已核定的接收人，缺少時段就填 null，並問那一欄。'
        compact = r'{"接收人":"王 班長","時段":null,"要問":"新時段為何？","序號":1.2300e+2,"備註":"前\n後"}'
        self.raw.text = compact.replace('{', '{\n    ', 1).replace(',', ',\n    ').replace('}', '\n}')
        saved = self.answer()
        self.assertEqual(saved['content'], compact)
        receipt = evidence.read(self.store, saved['id'])
        self.assertEqual(receipt['raw_answer'], self.raw.text)
        self.assertEqual(len(self.raw.prompts), 1)
        self.assertEqual(render_prompt(self.store.answer_context(saved['id'])), self.raw.prompts[0])
        target = self.root / 'json-layout-restored'
        restore_backup(create_backup(self.store.path)['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(restored.messages(self.sid)[-1]['content'], compact)
        self.assertEqual(evidence.read(restored, saved['id']), receipt)

    def test_json_delivery_turns_unique_missing_field_label_into_a_question(self):
        self.question = '西班維護請交單行 JSON。照舊填紀錄員，封件時段填 null，最後新增「要問」，只問還差的那一欄。'
        self.raw.text = r'{"紀錄員":"唐值班","封件時段":null,"要問":"封件時段","稽核":{"要問":"封件時段","倍率":1.20e+2}}'
        expected = self.raw.text.replace('"要問":"封件時段"', '"要問":"請問「封件時段」要填什麼？"', 1)
        saved = self.answer()
        self.assertEqual(saved['content'], expected)
        receipt = evidence.read(self.store, saved['id'])
        self.assertEqual(receipt['raw_answer'], self.raw.text)
        self.assertEqual(len(self.raw.prompts), 1)
        target = self.root / 'missing-json-restored'
        restore_backup(create_backup(self.store.path)['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(restored.messages(self.sid)[-1]['content'], expected)
        self.assertEqual(evidence.read(restored, saved['id']), receipt)

    def test_json_question_preserves_ambiguous_or_undeclared_missing_values(self):
        directive = '交單行 JSON，最後新增「要問」，只問還差的那一欄。'
        pending = '{"位置":null,"要問":"位置"}'
        for question, original in (
            (directive, '{"位置":null,"時間":null,"要問":"位置"}'),
            (directive, '{"位置":"北廊","要問":"位置"}'),
            (directive, '{"位置":null,"要問":"時間"}'),
            (directive, '{"位置":null,"要問":"請問位置在哪裡？"}'),
            (directive, '{"要問":"位置"}'),
            (directive, '{"位置":null,"要問":"位置","要問":"位置"}'),
            (directive, '{"位置":null,"記錄":{"要問":"位置"}}'),
            ('交單行 JSON，只列「位置」和「要問」。', pending),
            ('請解釋『交單行 JSON，最後新增「要問」，只問缺欄。』的意思。', pending),
            ('交單行 JSON，不要新增「要問」，只問缺欄。', pending),
        ):
            with self.subTest(question=question, original=original):
                self.question, self.raw.text = question, original
                self.sid = self.store.new_session()
                saved = self.answer()
                self.assertEqual(saved['content'], original)
                self.assertIsNone(evidence.read(self.store, saved['id']))

    def test_json_choice_uses_only_the_declared_field_and_the_named_source_candidates(self):
        self.store.add_message(self.sid, 'user', '社區的「陶片整理課」在上橋館及下橋館各開一場。')
        self.store.add_message(self.sid, 'assistant', '已記下兩個場館。')
        self.store.add_message(self.sid, 'user', '上橋館正式撤回「暖場檢查後」這項時間定案。兩場的接待窗口照原定案。')
        self.store.add_message(self.sid, 'assistant', '收到。')
        self.store.add_message(self.sid, 'user', '「陶片整理課加開」在東橋館及西橋館各開一場。')
        self.question = ('陶片整理課要交接給下一班。能交時用一行 JSON 依序填「接待窗口」與「開放時點」。'
                         '如果不確定我說的是哪一場，只給「待確認」欄，直接列出需要我選的兩個場館。')
        self.raw.text = '{"接待窗口":"待確認","開放時點":"待確認","需選擇場館":["上橋館","下橋館"]}'
        expected = '{"待確認":"請問你指的是「上橋館」還是「下橋館」？"}'
        saved = self.answer()
        self.assertEqual(saved['content'], expected)
        self.assertEqual(evidence.read(self.store, saved['id'])['raw_answer'], self.raw.text)
        target = self.root / 'json-choice-restored'
        restore_backup(create_backup(self.store.path)['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        follow = Raw('{"接待窗口":"朱老師","開放時點":null,"待確認":"開放時點"}')
        new = Assistant(restored, DailyLocalEngine(follow)).ask(
            self.sid, '上橋館。照原順序交一行 JSON，開放時點填 null，最後新增「待確認」，只問還差的那一欄。')
        self.assertEqual(new['content'], '{"接待窗口":"朱老師","開放時點":null,"待確認":"請問「開放時點」要填什麼？"}')
        self.assertIn(expected, [row['content'] for row in restored.answer_context(new['id'])['recent_conversation']])

    def test_json_choice_does_not_resolve_conflicting_unselected_or_unproven_candidates(self):
        source = '「書冊領取」在北廊與南廊各設一站。'
        directive = '書冊領取請交接。用單行 JSON。若不確定我指的是哪一站，只回覆『請確認』欄，列出兩個站點。'
        good = '{"需選站點":["北廊","南廊"],"窗口":null}'
        for history, request, raw in (
            ('「書冊領取加開」在北廊與南廊各設一站。', directive, good),
            (source, directive.replace('書冊領取', '文件裝訂'), good),
            (source, directive.replace('請交接', '請交接北廊'), good),
            (source, directive.replace('請交接', '請交接前者'), good),
            (source, directive, good.replace('南廊', '後廊')),
            (source, directive, good.replace('"南廊"', '"南廊","後廊"')),
            (source, directive, good.replace('null', '"呂小姐"')),
            (source, directive, '{"請確認":"請問北廊還是南廊？"}'),
            (source + '北廊已取消。', directive, good),
            (source + '我就選南廊。', directive, good),
            (source + '「南廊」。', directive, good),
            (source + '另在後廊增設第三站。', directive, good),
            (source + '「書冊領取」在北廊與後廊各設一站。', directive, good),
            ('舉例：「書冊領取」在北廊與南廊各設一站。', directive, good),
            ('以下只是舉例。' + source, directive, good),
            ('「書冊領取」在北廊與南廊和後廊各設一站。', directive, good.replace('南廊', '南廊和後廊')),
            (source, '請翻譯「' + directive + '」', good),
        ):
            with self.subTest(history=history, request=request, raw=raw):
                self.sid = self.store.new_session()
                self.store.add_message(self.sid, 'user', history)
                self.question, self.raw.text = request, raw
                saved = self.answer()
                self.assertEqual(saved['content'], raw)
                self.assertIsNone(evidence.read(self.store, saved['id']))

    def test_json_choice_adds_only_confirmed_candidates_for_the_same_work(self):
        self.question = ('夜間展圖點收請交接。用單行 JSON。若不確定我指的是哪一站，'
                         '只回覆「請選」欄，列出需要我選的三個站點。')
        self.raw.text = '{"修正名單":["二樓站","一樓站","地下一站"],"點收人":null}'
        source = '「夜間展圖點收」在「一樓站」與「二樓站」各設一站。'
        addition = '「夜間展圖點收」本次增設「地下一站」，已正式啟用。'
        other = '「夜間展圖退件」在東站和西站各設一站。'
        expected = '{"請選":"請問你指的是「一樓站」、「二樓站」還是「地下一站」？"}'
        for update, actual in (
            (addition, expected),
            (addition.replace('已正式啟用', '僅是提案'), self.raw.text),
            (addition.replace('展圖點收', '展圖退件'), self.raw.text),
            (addition + '一樓站已停辦。', self.raw.text),
            (addition + '「夜間展圖點收」本次增設「地下一站」，已正式啟用。', self.raw.text),
            (addition + '我就選二樓站。', self.raw.text),
            ('舉例：' + addition, self.raw.text),
        ):
            with self.subTest(update=update):
                self.sid = self.store.new_session()
                for note in (source, update, other):
                    self.store.add_message(self.sid, 'user', note)
                    self.store.add_message(self.sid, 'assistant', '收到。')
                reply = self.answer()
                self.assertEqual(reply['content'], actual)
                receipt = evidence.read(self.store, reply['id'])
                self.assertEqual(receipt['raw_answer'] if receipt else None,
                                 self.raw.text if update == addition else None)

    def test_json_partial_fields_remove_only_an_unrequested_named_wrapper(self):
        request = ('交單行 JSON。請核對「晚班配件定檢」這件事的兩個項目。'
                   '若只查到一個，依序填「已核對」和「待確認」，後者只問另一個項目的編號。')
        inner = '{"已核對":"L-09","待確認":"另一個項目的編號是？"}'
        original = '{"晚班配件定檢":' + inner + '}'
        for question, raw, expected in (
            (request, original, inner),
            (request + '保留外層的工作名稱。', original, original),
            (request, original.replace('晚班配件定檢', '白班配件定檢'), original.replace('晚班配件定檢', '白班配件定檢')),
            (request, original.replace('編號是？', '編號未定'), original.replace('編號是？', '編號未定')),
            (request, original[:-1]+',"總數":1}', original[:-1]+',"總數":1}'),
            ('幫我解釋「'+request+'」。', original, original),
            (request, '{"晚班配件定檢":{"待確認":"另一個項目的編號是？","已核對":"L-09"}}',
             '{"晚班配件定檢":{"待確認":"另一個項目的編號是？","已核對":"L-09"}}'),
        ):
            with self.subTest(question=question, raw=raw):
                self.sid = self.store.new_session()
                self.question, self.raw.text = question, raw
                reply = self.answer()
                self.assertEqual(reply['content'], expected)
                receipt = evidence.read(self.store, reply['id'])
                self.assertEqual(receipt['raw_answer'] if receipt else None, raw if raw != expected else None)

    def test_json_layout_keeps_quoted_directives_and_invalid_or_mixed_output(self):
        raw = '{\n  "清單": ["保留 兩個空格", "\\t"],\n  "數值": -0\n}'
        for question, draft in (
            ('請翻譯「只交單行 JSON」。', raw),
            ('為什麼要用一行 JSON？', raw),
            ('請解釋用一行 JSON 有哪些限制。', raw),
            ('不用只交單行 JSON，保留易讀的縮排。', raw),
            ('交單行 JSON，但保留原排版。', raw),
            ('給我單行 JSON。', '{\n"一": 1, "一": 2\n}'),
            ('給我單行 JSON。', '{\n"一": NaN\n}'),
            ('給我單行 JSON。', '範例如下\n'+raw),
        ):
            with self.subTest(question=question, draft=draft):
                self.question = question
                self.raw.text = draft
                self.sid = self.store.new_session()
                saved = self.answer()
                self.assertEqual(saved['content'], draft)
                self.assertIsNone(evidence.read(self.store, saved['id']))

    def test_raw_parameter_comparison_has_no_format_receipt(self):
        answer = Assistant(self.store, self.engine, allow_local_calculation=False).ask(self.sid, self.question)
        self.assertEqual(answer['content'], self.raw.text)
        self.assertIsNone(evidence.read(self.store, answer['id']))

    def test_unchanged_and_local_calculation_do_not_create_model_evidence(self):
        self.raw.text = 'P19'
        self.assertIsNone(evidence.read(self.store, self.answer()['id']))
        answer = Assistant(self.store, self.engine).ask(self.sid, '計算 12+3，只輸出整數')
        self.assertEqual(answer['content'], '15')
        self.assertIsNone(evidence.read(self.store, answer['id']))
        self.assertEqual(len(self.raw.prompts), 1)

    def test_receipt_save_failure_rolls_back_answer_and_success(self):
        with patch.object(evidence, 'save', side_effect=sqlite3.OperationalError('controlled failure')):
            with self.assertRaises(sqlite3.OperationalError):
                self.answer()
        self.assertEqual([m['role'] for m in self.store.messages(self.sid)], ['user'])
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT status FROM answer_runs').fetchone()[0], 'failed')
            for table in ('answer_contexts', 'answer_checks', 'answer_deliveries'):
                self.assertEqual(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0], 0)

    def test_cancel_after_raw_does_not_save_delivery(self):
        cancel = threading.Event()
        original = self.raw.answer
        def interrupted(prompt, stop=None):
            result = original(prompt, stop)
            cancel.set()
            return result
        self.raw.answer = interrupted
        with self.assertRaises(EngineError) as raised:
            Assistant(self.store, self.engine).ask(self.sid, self.question, cancel)
        self.assertEqual(raised.exception.code, 'cancelled')
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM answer_deliveries').fetchone()[0], 0)

    def test_backup_round_trip_and_legacy_missing_table(self):
        answer = self.answer()
        receipt = evidence.read(self.store, answer['id'])
        backup = create_backup(self.store.path)
        restored = restore_backup(backup['path'], self.root / 'restored')
        copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
        self.assertEqual(evidence.read(copy, answer['id']), receipt)
        with self.store.connect() as db:
            db.execute('DROP TABLE answer_deliveries')
        self.assertNotIn('answer_deliveries', validate_database(self.store.path))
        upgraded = Store(self.store.path)
        self.assertIsNone(evidence.read(upgraded, answer['id']))

    def test_reject_changed_raw_or_delivered_or_duplicate_json(self):
        answer = self.answer()
        receipt = evidence.read(self.store, answer['id'])
        for field, value in [('raw_answer', '不同原答'), ('raw_sha256', '0'*64), ('extra', True)]:
            with self.subTest(field=field):
                with self.store.connect() as db:
                    db.execute('UPDATE answer_deliveries SET payload=?',
                               (json.dumps({**receipt, field:value}, ensure_ascii=False),))
                with self.assertRaises(ValueError):
                    validate_database(self.store.path)
        with self.store.connect() as db:
            raw = json.dumps(receipt)[:-1] + ',"schema":"answer_delivery_v1"}'
            db.execute('UPDATE answer_deliveries SET payload=?', (raw,))
        with self.assertRaises(ValueError):
            validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('UPDATE answer_deliveries SET payload=?', (json.dumps(receipt),))
            db.execute('UPDATE messages SET content=? WHERE id=?', ('K73', answer['id']))
        with self.assertRaises(ValueError):
            validate_database(self.store.path)

    def test_strict_text_limits(self):
        for raw in ('', '\ud800', '甲' * evidence.MAX_TEXT_BYTES):
            with self.assertRaises((ValueError, UnicodeError)):
                evidence.make_receipt(raw, 'P19')

    def test_reference_window_shows_both_answers(self):
        import tkinter as tk
        from tkinter import ttk
        from assistant.context_ui import show_context
        answer = self.answer()
        root = tk.Tk()
        root.withdraw()
        try:
            show_context(root, self.store, answer['id'])
            window = next(child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
            window.withdraw()
            notebook = next(child for child in window.winfo_children() if isinstance(child, ttk.Notebook))
            self.assertEqual(notebook.tab(0, 'text'), '答案整理')
            frame = notebook.nametowidget(notebook.tabs()[0])
            texts = []
            def collect(widget):
                if isinstance(widget, tk.Text):
                    texts.append(widget.get('1.0', 'end-1c'))
                for child in widget.winfo_children():
                    collect(child)
            collect(frame)
            self.assertEqual(texts, [evidence.describe(self.store, answer['id'])])
        finally:
            root.destroy()


class MemoryFailureTests(unittest.TestCase):
    def test_worker_adds_exact_budget_details_only_for_supporting_clients(self):
        import io
        import sys
        from assistant import local_worker
        with tempfile.TemporaryDirectory() as tmp:
            for supports_details in ('0', '1'):
                output = Path(tmp) / (supports_details + '.json')
                failure = local_worker.Failure('input_too_large', input_tokens=25800)
                with (
                    web_model_task('chat'),
                    model_launch_ticket(output.parent, 'chat') as proof,
                    patch.object(os, 'environ', {**os.environ, CHAT_ADMISSION_ENV: proof,
                                                CHAT_BUDGET_DETAILS_ENV: supports_details}),
                    patch.object(sys, 'argv', ['local_worker', '--output', str(output)]),
                    patch.object(sys, 'stdin', io.TextIOWrapper(io.BytesIO(b'{}'), encoding='utf-8')),
                    patch.object(local_worker, 'infer', side_effect=failure),
                ):
                    self.assertEqual(local_worker.main(), 1)
                result = json.loads(output.read_text(encoding='utf-8'))
                self.assertEqual(result.get('input_tokens'), 25800 if supports_details == '1' else None)
                self.assertEqual(result['code'], 'input_too_large')

    def test_worker_distinguishes_windows_commit_limit_without_model_answer(self):
        import io
        import sys
        from assistant import local_worker
        from assistant.local_engine import ERRORS
        from assistant.answer_runs import ERROR_LABELS
        self.assertIn('1455', ERRORS['system_memory'])
        self.assertIn('1455', ERROR_LABELS['local_system_memory'])
        with tempfile.TemporaryDirectory() as tmp:
            for number, expected in ((1455, 'system_memory'), (126, 'inference_failed')):
                output = Path(tmp)/f'{number}.json'
                error = OSError('controlled OS failure')
                error.winerror = number
                stdin = io.TextIOWrapper(io.BytesIO(b'{}'), encoding='utf8')
                with (
                    web_model_task('chat'),
                    model_launch_ticket(output.parent, 'chat') as proof,
                    patch.object(os, 'environ', {**os.environ, CHAT_ADMISSION_ENV: proof}),
                    patch.object(sys, 'argv', ['local_worker', '--output', str(output)]),
                    patch.object(sys, 'stdin', stdin),
                    patch.object(local_worker, 'infer', side_effect=error),
                ):
                    self.assertEqual(local_worker.main(),1)
                result = json.loads(output.read_text(encoding='utf8'))
                self.assertEqual(result,dict(schema='local_inference_result_v1',status='failed',code=expected))
