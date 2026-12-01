import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from assistant import reference_lookup as ref
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import EngineError
from assistant.store import Store
from scripts.daily_expenses import DailyAssistant


CASES = json.loads((Path(__file__).resolve().parents[1] / 'evals/local_reference_dialogues.json').read_bytes())
AMENDMENTS = json.loads((Path(__file__).resolve().parents[1] / 'evals/local_reference_amendments.json').read_bytes())


class ReferenceLookupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.store = Store(self.folder / 'assistant.sqlite3')
        self.engine = Mock(spec=['answer'])
        self.engine.answer.return_value = '一般回答'
        self.app = DailyAssistant(self.store, self.engine, default_chat=True)

    def history(self, case):
        sid = self.store.new_session()
        for row in case['history']:
            self.store.add_message(sid, row['role'], row['content'])
        return sid

    def test_original_and_reserved_dialogues_link_both_deliveries(self):
        for case in CASES:
            with self.subTest(case=case['id']):
                sid = self.history(case)
                first = self.app.ask(sid, case['question'])
                reopened = DailyAssistant(Store(self.store.path), self.engine)
                reply = reopened.ask(sid, case['choice'])
                self.assertEqual((first['content'], reply['content']), (case['answer'], case['result']))
                pending = ref.read(self.store, first['id'])
                saved = ref.read(self.store, reply['id'])
                self.assertEqual(saved['plan']['prompt_answer_id'], first['id'])
                self.assertEqual(saved['plan']['facts_id'], pending['plan']['facts_id'])
                self.assertEqual(saved['plan']['original_request'], case['question'])
                self.assertFalse(saved['model_called'])
        self.engine.answer.assert_not_called()

    def test_unspecified_format_multiple_candidates_and_common_value(self):
        question = '它的高度是多少？'
        for second, third, expected in (('13 cm', '20 cm', '請指定其中一個：山青盒、瑪瑙盒、草紋盒。'),
                                        ('8 cm', '8 cm', '8 cm')):
            sid = self.store.new_session()
            self.store.add_message(sid, 'user', f'山青盒的高度是 8 cm，瑪瑙盒的高度是 {second}，草紋盒的高度是 {third}。')
            ans = self.app.ask(sid, question)
            self.assertEqual(ans['content'], expected)
            if ans[ref.FIELD]['plan']['stage'] == 'ask':
                chosen = self.app.ask(sid, '我選瑪瑙盒。')
                self.assertEqual(chosen['content'], second)
            else:
                self.assertEqual(self.app.ask(sid, '瑪瑙盒')['content'], '一般回答')

    def test_same_value_with_mandatory_clarification_and_intervening_assistant_guess(self):
        case = CASES[1]
        sid = self.store.new_session()
        self.store.add_message(sid, 'user', 'Drawer Ember has key slot X4. Drawer Fjord has key slot X4.')
        self.store.add_message(sid, 'assistant', 'I would look at Ember first. Its slot might be ZZ.')
        self.store.add_message(sid, 'user', 'Both drawers are in scope. No choice yet.')
        self.store.add_message(sid, 'assistant', 'Understood. Both drawers are still being considered.')
        self.assertEqual(self.app.ask(sid, case['question'])['content'], 'Which drawer?')
        self.assertEqual(self.app.ask(sid, 'I choose Fjord.')['content'], 'X4')

    def test_no_cross_session_guess_forged_question_or_stale_choice(self):
        case = CASES[1]
        for replacement in ('other session', 'unrecorded prompt', 'intervening turn', 'different object', 'partial name'):
            with self.subTest(replacement=replacement):
                sid = self.history(case)
                if replacement == 'unrecorded prompt':
                    self.store.add_message(sid, 'user', case['question'])
                    self.store.add_message(sid, 'assistant', case['answer'])
                else:
                    self.app.ask(sid, case['question'])
                choice = case['choice']
                if replacement == 'other session':
                    sid = self.store.new_session()
                if replacement == 'intervening turn':
                    self.store.add_message(sid, 'user', '改談別的事。')
                if replacement == 'different object':
                    choice = 'I choose Slate.'
                if replacement == 'partial name':
                    choice = 'Fjo'
                self.assertEqual(self.app.ask(sid, choice)['content'], '一般回答')

    def test_exclusions_and_raw_model_mode(self):
        case = CASES[1]
        for facts, scope, question in (
                ('Drawer Ember has key slot R8. Drawer Ember has key slot H4.', 'No choice yet.', case['question']),
                ('Drawer Ember has key slot unknown. Drawer Fjord has key slot J2.', 'No choice yet.', case['question']),
                (case['history'][0]['content'] + ' Drawer Peak has key slot W1.', 'Both drawers are in scope. No choice yet.', case['question']),
                (case['history'][0]['content'], 'Both trays are in scope. No choice yet.', 'What is its slot ID?'),
                (case['history'][0]['content'], 'I choose Ember.', case['question']),
                (case['history'][0]['content'], 'No choice yet.', case['question'] + ' Then send it.'),
                ('山青盒的內部高度是 8 cm，瑪瑙盒的內部高度是 20 cm。', '我還沒決定。', '它的高度是多少？'),
                ('如果山青紙盒的高度是 8 cm，瑪瑙紙盒的高度是 20 cm。', '我還沒選定。', CASES[3]['question'])):
            sid = self.store.new_session()
            self.store.add_message(sid, 'user', facts)
            self.store.add_message(sid, 'user', scope)
            self.assertEqual(self.app.ask(sid, question)['content'], '一般回答')
        sid = self.history(case)
        raw = DailyAssistant(self.store, self.engine, allow_local_calculation=False)
        self.assertEqual(raw.ask(sid, case['question'])['content'], '一般回答')
        sid = self.history(case)
        doc = self.folder / 'note.txt'
        doc.write_text('new facts', encoding='utf8')
        self.store.attach_document(sid, doc)
        self.assertEqual(self.app.ask(sid, case['question'])['content'], '一般回答')

    def test_retry_restore_and_changed_source(self):
        case = CASES[0]
        sid = self.history(case)
        with patch.object(ref, 'evaluate', side_effect=EngineError('已取消', 'cancelled')):
            with self.assertRaises(EngineError):
                self.app.ask(sid, case['question'])
        first = self.app.retry(sid)
        saved = create_backup(self.store.path, self.folder / 'pending.paibackup')
        restore_backup(saved['path'], self.folder / 'restored')
        restored = Store(self.folder / 'restored/assistant.sqlite3')
        app = DailyAssistant(restored, self.engine)
        reply = app.ask(sid, case['choice'])
        self.assertEqual(reply['content'], case['result'])
        validate_database(restored.path)
        self.assertEqual(ref.read(restored, reply['id'])['plan']['prompt_answer_id'], first['id'])
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=replace(content, ?, ?) WHERE id=?',
                       ('37 格', '73 格', first[ref.FIELD]['plan']['facts_id']))
        with self.assertRaises(ValueError):
            ref.read(restored, reply['id'])
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_source_change_while_submitting_cannot_publish_stale_values(self):
        case = CASES[1]
        sid = self.history(case)
        capture = ref.capture

        def replace_fact(store, session, text, before=None):
            if before is not None:
                with store.connect() as db:
                    db.execute('UPDATE messages SET content=replace(content, ?, ?) WHERE session_id=? AND role=?',
                               ('slot J2', 'slot P7', sid, 'user'))
            return capture(store, session, text, before)

        with patch.object(ref, 'capture', side_effect=replace_fact):
            with self.assertRaises(EngineError):
                self.app.ask(sid, case['question'])
        with self.assertRaises(EngineError):
            self.app.retry(sid)
        self.assertEqual(self.store.messages(sid)[-1]['role'], 'user')
        self.engine.answer.assert_not_called()

    def start_amendment(self, case):
        sid = self.store.new_session()
        self.store.add_message(sid, 'user', case['facts'])
        question, expected = case['turns'][0]
        first = self.app.ask(sid, question)
        self.assertEqual(first['content'], expected)
        return sid, first

    def test_three_turn_amendment_preserves_the_other_values_and_both_sources(self):
        for case in AMENDMENTS:
            with self.subTest(case=case['id']):
                sid, first = self.start_amendment(case)
                origin = first[ref.FIELD]['plan']
                (message, expected), (next_question, next_answer) = case['turns'][1:]
                mixed = self.app.ask(sid, message)
                saved = ref.read(self.store, mixed['id'])
                self.assertEqual(mixed['content'], expected)
                self.assertEqual(saved['schema'], 'reference_lookup_receipt_v2')
                edit = saved['plan']['correction']
                lo, hi = edit['value_span']
                self.assertEqual(message[lo:hi], edit['value'])
                self.assertEqual(origin['options'][edit['target']], edit['previous'])
                self.assertEqual(saved['plan']['options'], {**origin['options'], edit['target']: edit['value']})
                reopened = DailyAssistant(Store(self.store.path), self.engine, default_chat=True)
                later = reopened.ask(sid, next_question)
                self.assertEqual(later['content'], next_answer)
                plan = ref.read(self.store, later['id'])['plan']
                self.assertEqual((plan['prompt_answer_id'], plan['amendment_answer_id']), (first['id'], mixed['id']))
                self.assertEqual(ref.read(self.store, first['id'])['plan'], origin)
        self.engine.answer.assert_not_called()

    def test_mixed_choice_requires_an_exact_target_field_and_value(self):
        for text in ('我選銅釉樣板，另外更正：楓砂樣板的重量改為 17 g。',
                     '我選銅釉樣板，厚度改為 17 mL。', '我選銅釉樣板，厚度改為約 17 mm。',
                     '我選銅釉樣板，假設厚度改為 17 mm。', '我選銅釉樣板，厚度改為 17 mm，並寄出。',
                     '我選銅釉樣板，另外更正：紅釉樣板的厚度改為 17 mm。',
                     '我選銅釉樣板，另外更正：釉樣板的厚度改為 17 mm。'):
            with self.subTest(text=text):
                sid, _ = self.start_amendment(AMENDMENTS[0])
                self.assertEqual(self.app.ask(sid, text)['content'], '一般回答')
        sid, _ = self.start_amendment(AMENDMENTS[2])
        self.assertEqual(self.app.ask(sid, "I choose Dune. Correction: Pearl's code is unknown.")['content'], '一般回答')

    def test_followup_must_immediately_follow_the_verified_change(self):
        case = AMENDMENTS[0]
        sid, _ = self.start_amendment(case)
        reply = self.app.ask(sid, case['turns'][1][0])
        for other in (self.store.new_session(), sid):
            self.store.add_message(other, 'user', case['turns'][1][0])
            self.store.add_message(other, 'assistant', reply['content'])
            self.assertEqual(self.app.ask(other, case['turns'][2][0])['content'], '一般回答')
        sid = self.store.new_session()
        self.store.add_message(sid, 'user', '甲板的厚度是 1 mm，乙板的厚度是 2 mm，丙板的厚度是 3 mm。')
        self.app.ask(sid, '它的厚度是多少？')
        self.assertEqual(self.app.ask(sid, '我選乙板，厚度改為 4 mm。')['content'], '4 mm')
        self.assertEqual(self.app.ask(sid, '那另一個呢？')['content'], '一般回答')

    def test_saved_amendment_survives_restore_but_tampered_value_span_does_not(self):
        case = AMENDMENTS[1]
        sid, _ = self.start_amendment(case)
        mixed = self.app.ask(sid, case['turns'][1][0])
        bundle = create_backup(self.store.path, self.folder / 'amended.paibackup')
        restore_backup(bundle['path'], self.folder / 'amended')
        restored = Store(self.folder / 'amended/assistant.sqlite3')
        later = DailyAssistant(restored, self.engine).ask(sid, case['turns'][2][0])
        self.assertEqual(later['content'], case['turns'][2][1])
        validate_database(restored.path)
        with restored.connect() as db:
            for statement, column, key in (
                    ('answer_contexts', 'payload', ('message_id', mixed['id'])),
                    ('answer_runs', 'context_json', ('id', mixed['run_id']))):
                where, source = key
                context = json.loads(db.execute(f'SELECT {column} FROM {statement} WHERE {where}=?', (source,)).fetchone()[0])
                plan = context[ref.FIELD]['plan'] if statement == 'answer_contexts' else context[ref.FIELD]
                plan['correction']['value_span'] = [0, 1]
                db.execute(f'UPDATE {statement} SET {column}=? WHERE {where}=?', (json.dumps(context), source))
        with self.assertRaises(ValueError):
            ref.read(restored, later['id'])
        with self.assertRaises(ValueError):
            validate_database(restored.path)
