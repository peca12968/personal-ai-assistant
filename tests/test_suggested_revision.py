import tempfile
import unittest
from pathlib import Path

from assistant import artifacts, autonomy, goal_guidance, goal_replies, issued_text
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import Assistant
from assistant.store import Store
from test_autonomy import ScriptedEngine, action


class SuggestedRevisionTests(unittest.TestCase):
    source = '訪客通知.txt'
    target = '新版.txt'
    prefix = '\ufeff服務櫃台在北側。\t\r\n'
    suffix = '  \r\n'
    choices = ('展品仍待檢查，館員會寄信告知。', '展品正在檢查，請等館員的信！')
    task = '請用剛才交付的「訪客通知.txt」。最後一句請採用你剛才建議的那一句，原字照用。其他文字照舊，另存為「新版.txt」。'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / 'state' / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.original = self.issue(self.prefix + '立即來取件。' + self.suffix)

    def issue(self, text):
        g = autonomy.create_goal(self.store, self.sid, '對外公告', file_delivery=True)
        r = autonomy.run_goal(self.store, self.sid, g, ScriptedEngine(
            action('write_artifact', filename=self.source, content=text),
            action('deliver', filenames=[self.source], report='已交件。')))
        self.assertEqual(r['status'], 'report_ready')
        return g

    def ask(self, question, answer):
        return Assistant(self.store, ScriptedEngine(answer)).ask(self.sid, question)

    def create(self, objective=None):
        return autonomy.create_goal(self.store, self.sid, objective or self.task, from_chat=True, file_delivery=True)

    def run_work(self, gid, **kwargs):
        engine = ScriptedEngine()
        goal = autonomy.run_goal(self.store, self.sid, gid, engine, **kwargs)
        self.assertFalse(engine.prompts)
        return goal

    def reply(self, gid, text):
        snap = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, text, expected_fingerprint=snap['fingerprint'])

    def restored(self):
        archive = self.root / 'saved.paibackup'
        create_backup(self.store.path, archive)
        dest = self.root / 'restored'
        restore_backup(archive, dest)
        self.store = Store(dest / 'assistant.sqlite3')

    def test_chat_pins_both_versions_before_another_delivery(self):
        answer = self.ask('請替我擬一句通知。', self.choices[0])
        task = self.task.replace('採用你剛才建議的那一句，原字照用', '改成你前一則回覆建議的那一句，一個字也不要改')
        confirmation = self.ask(task, '我會按你選的句子交件。')
        self.issue('另一個同名版本。')
        gid = self.create(task)
        goal = self.run_work(gid, max_steps=1)
        pin = goal['conversation_context'][issued_text.KEY]
        self.assertEqual((pin['answer_id'], pin['suggestion']['id'], pin['goal_id']),
                         (confirmation['id'], answer['id'], self.original))
        self.ask('再擬一句新的。', self.choices[1])
        self.restored()
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.target).read_bytes(),
                         (self.prefix + self.choices[0] + self.suffix).encode())
        with self.store.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('遭修改。', answer['id']))
        with self.assertRaises(ValueError):
            validate_database(self.store.path)

    def test_choice_question_resume_only_selects_verified_option(self):
        self.ask('幫我寫兩種收尾。', f'1. 正式版：{self.choices[0]}\n2. 親切版：「{self.choices[1]}」')
        gid = self.create()
        waiting = self.run_work(gid)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertIn(self.choices[0], waiting['question'])
        self.assertNotIn('全文', waiting['question'])
        self.assertFalse(waiting['artifacts'])
        self.restored()
        self.reply(gid, '選第二句，正式版。')
        self.assertEqual(self.run_work(gid)['status'], 'needs_input')
        self.reply(gid, '選第二句，親切版。')
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.target).read_bytes(),
                         (self.prefix + self.choices[1] + self.suffix).encode())
        validate_database(self.store.path)

    def test_newer_suggestion_is_used_but_unrelated_answer_is_not(self):
        self.ask('寫一句通知。', self.choices[0])
        self.ask('太客套了，短一點。只回修改後的文字。', self.choices[1])
        gid = self.create()
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertIn(self.choices[1], (artifacts.directory(self.store, gid) / self.target).read_text(encoding='utf8'))
        self.issue('另一份原稿。')
        self.ask('三角形有幾條邊？', '三條邊。')
        self.ask('短一點。', '三邊。')
        gid = self.create()
        self.assertEqual(self.run_work(gid)['status'], 'needs_input')
        self.reply(gid, '新句是「請另候通知。」')
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.target).read_bytes(), '請另候通知。'.encode())

    def test_change_after_write_keeps_first_file_and_requires_new_name(self):
        self.ask('請寫兩種收尾。', '\n'.join(self.choices))
        task = self.task.replace('建議的那一句', '給的第一種收尾')
        gid = self.create(task)
        self.run_work(gid, max_steps=1)
        def amend(text):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, text, expected_fingerprint=view['fingerprint'])
        amend('改用第二句')
        self.assertEqual(self.run_work(gid)['status'], 'needs_input')
        self.reply(gid, '另存為「末版.txt」。')
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        files = artifacts.directory(self.store, gid)
        for name, selected in zip((self.target, '末版.txt'), self.choices):
            self.assertEqual((files / name).read_bytes(), (self.prefix + selected + self.suffix).encode())
        validate_database(self.store.path)

    def test_copy_first_word_order_with_ordinal_and_one_line_options(self):
        self.ask('請寫兩種簡短的收尾。', ' '.join(self.choices))
        task = ('請用剛才交付的「訪客通知.txt」，逐字照抄你剛才給的第二句收尾來替換原稿最後一句，'
                '其餘文字原樣保留，另存為「新版.txt」。')
        gid = self.create(task)
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.target).read_bytes(),
                         (self.prefix + self.choices[1] + self.suffix).encode())
        for changed in [task.replace('逐字照抄', '不要照抄'), task + '先不用交付。',
                        task.replace('你剛才', '朋友剛才')]:
            self.assertNotEqual((issued_text.revision_request(changed) or (None, None, None))[2],
                                'suggested_sentence_v1')

    def preview(self):
        with self.store.connect() as db:
            return issued_text.chat_request(db, self.sid)

    def test_chat_choice_can_replace_one_line_and_translate_the_verified_sentence(self):
        self.ask('請寫兩種收尾，第一種正式，第二種親切。', '\n'.join(self.choices))
        menu = self.ask(
            '我要用剛才交付的「訪客通知.txt」，只換最後一句，另存為「新版.txt」。'
            '先讓我選，照抄你剛才寫的兩句，用編號列出，這次親切版放第一，正式版放第二。',
            f'1. {self.choices[1]}\n2. {self.choices[0]}')
        self.issue('另一份同名稿。')
        ack = ScriptedEngine()
        original_choice = Assistant(self.store, ack).ask(self.sid, '選第一句。只在這句下方加英文。')
        context = self.store.answer_context(original_choice['id'])
        choice = context['autonomous_goals'][issued_text.KEY]['chat_choice']
        self.assertEqual((choice['displayed'], choice['original']), (1, 2))
        self.assertIn(self.choices[1], original_choice['content'])
        self.assertNotIn(self.choices[0], original_choice['content'])
        revised = Assistant(self.store, ack).ask(self.sid, '改選第二句。')
        self.assertIn(self.choices[0], revised['content'])
        self.assertNotIn(self.choices[1], revised['content'])
        self.assertFalse(ack.prompts)
        objective, pin = self.preview()
        self.assertEqual((pin['goal_id'], pin['chat_choice']['menu']['id']), (self.original, menu['id']))
        self.assertIn(self.choices[0], objective)
        gid = self.create(objective)
        english = 'The exhibits are still awaiting inspection. A staff member will email you.'
        editor = ScriptedEngine('{"translation":"' + english + '"}')
        written = autonomy.run_goal(self.store, self.sid, gid, editor, max_steps=1)
        self.assertEqual(written['steps'][0]['action']['tool'], 'write_artifact')
        prompt, = editor.prompts
        self.assertIn(self.choices[0], prompt)
        for excluded in (self.choices[1], '另一份同名稿', '立即來取件', '服務櫃台'):
            self.assertNotIn(excluded, prompt)
        self.restored()
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        result = (artifacts.directory(self.store, gid) / self.target).read_bytes()
        self.assertEqual(result, (self.prefix + self.choices[0] + '  \r\n' + english + '\r\n').encode())
        with self.store.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('被改動的選單。', menu['id']))
        with self.assertRaises(ValueError):
            validate_database(self.store.path)

    def test_combined_translation_respects_revised_choice_hold_and_missing_source(self):
        self.ask('請寫兩種收尾。', '\n'.join(self.choices))
        task = self.task.replace('建議的那一句', '給的第一句') + '只在這句下方加英文。'
        gid = self.create(task)
        missing = self.create(task)
        written = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine('{"translation":"Please wait."}'), max_steps=1)
        self.assertEqual(written['steps'][0]['action']['tool'], 'write_artifact')

        def amend(text):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, text, expected_fingerprint=view['fingerprint'])

        amend('先不要交付。')
        waiting = self.run_work(gid)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertIn('暫', waiting['question'])
        self.reply(gid, '改用第二句。')
        self.assertIn('新檔名', self.run_work(gid)['question'])
        self.reply(gid, '另存為「雙語末版.txt」。')
        editor = ScriptedEngine('{"translation":"Wait for an email from the staff."}')
        result = autonomy.run_goal(self.store, self.sid, gid, editor)
        self.assertIn(self.choices[1], editor.prompts[0])
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][-1]['action']['args']['filenames'], ['雙語末版.txt'])
        validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_artifacts WHERE goal_id=?', (self.original,))
        result = self.run_work(missing)
        self.assertEqual(result['status'], 'needs_input')
        self.assertIn('原交付版本', result['question'])

    def test_combined_translation_asks_when_target_shares_its_line(self):
        self.issue('工作人員先檢查。立即來取件。\r\n')
        self.ask('請寫一句收尾。', self.choices[0])
        task = self.task + '只在這句下方加英文。'
        gid = self.create(task)
        result = self.run_work(gid)
        self.assertEqual(result['status'], 'needs_input')
        self.assertIn('共用一行', result['question'])
        self.assertFalse(result['artifacts'])
        for changed in (task + '也改整份。', task.replace('加英文。', '加英文嗎？')):
            self.assertNotEqual((issued_text.revision_request(changed) or (None, None, None))[2],
                                'suggested_sentence_translation_v1')

    def test_choose_in_chat_with_reordered_menu_preserves_source_and_restores(self):
        self.ask('請寫兩種收尾，第一種正式，第二種親切。', '\n'.join(self.choices))
        q = ('我要用剛才交付的「訪客通知.txt」，只換最後一句，另存為「新版.txt」。'
             '先讓我選，照抄你剛才寫的兩句，用編號列出，這次親切版放第一，正式版放第二。')
        menu = self.ask(q, f'1. {self.choices[1]}\n2. {self.choices[0]}')
        self.issue('另一份同名稿。')
        self.ask('採用現在清單的第二個，請逐字使用。', '好。')
        objective, pin = self.preview()
        self.assertIn(self.choices[0], objective)
        self.assertEqual((pin['goal_id'], pin['chat_choice']['menu']['id']), (self.original, menu['id']))
        gid = self.create(objective)
        renamed = self.create(objective.replace('「新版.txt」', '「正式通知.txt」'))
        self.assertEqual(self.run_work(renamed)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, renamed) / '正式通知.txt').read_bytes(),
                         (self.prefix + self.choices[0] + self.suffix).encode())
        self.run_work(gid, max_steps=1)
        self.restored()
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.target).read_bytes(),
                         (self.prefix + self.choices[0] + self.suffix).encode())
        with self.store.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?',
                       (f'1. {self.choices[0]}\n2. {self.choices[1]}', menu['id']))
        with self.assertRaises(ValueError):
            validate_database(self.store.path)

    def test_short_style_choice_and_stale_preview(self):
        self.ask('請寫兩種收尾。', f'正式版：{self.choices[0]}\n親切版：{self.choices[1]}')
        self.ask(self.task, '剛才有兩句建議，請先選正式或親切那一句。')
        self.ask('親切版。', self.choices[1])
        preview = self.preview()
        self.assertIn(self.choices[1], preview[0])
        self.ask('先換題，上午還剩多少時間？', '請提供目前時間。')
        self.assertIsNone(self.preview())
        with self.assertRaisesRegex(ValueError, '聊天選句已變更'):
            autonomy.create_goal(self.store, self.sid, preview[0], from_chat=True,
                                 file_delivery=True, revision_preview=preview)
        self.assertEqual(len(autonomy.goals(self.store, self.sid)), 1)

    def test_unverified_menu_and_conflicting_style_cannot_bind_choice(self):
        for menu, short in [(f'1. 新的候選句。\n2. {self.choices[0]}', '選第一句。'),
                            (f'1. {self.choices[1]}\n2. {self.choices[0]}', '選第二句，親切版。'),
                            ('哪一句都可以。', '如果選第二句呢？')]:
            with self.subTest(menu=menu, short=short):
                self.ask('請寫兩種收尾，第一種正式，第二種親切。', '\n'.join(self.choices))
                self.ask(self.task, menu)
                self.ask(short, self.choices[0])
                preview = self.preview()
                if short.startswith('如果'):
                    self.assertIsNone(preview)
                else:
                    waiting = self.run_work(self.create(preview[0]))
                    self.assertEqual(waiting['status'], 'needs_input')
                    self.assertIn(self.choices[0], waiting['question'])
                    self.assertFalse(waiting['artifacts'])

    def test_separate_reordering_then_change_of_mind_uses_last_displayed_menu(self):
        self.ask('請寫兩種收尾，第一種正式，第二種親切。', '\n'.join(self.choices))
        menu = self.ask(self.task, f'1. {self.choices[0]}\n2. {self.choices[1]}')
        reordered = self.ask('順序倒過來，只列原句。', f'1. {self.choices[1]}\n2. {self.choices[0]}')
        self.ask('選第二句。', self.choices[0])
        self.assertIn(self.choices[0], self.preview()[0])
        self.ask('改選第一句。', self.choices[1])
        objective, pin = self.preview()
        self.assertEqual((pin['chat_choice']['origin']['id'], pin['chat_choice']['menu']['id']),
                         (menu['id'], reordered['id']))
        gid = self.create(objective)
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.target).read_bytes(),
                         (self.prefix + self.choices[1] + self.suffix).encode())
        validate_database(self.store.path)

    def test_topic_change_between_menu_and_choice_does_not_resume_old_work(self):
        self.ask('請寫兩種收尾。', '\n'.join(self.choices))
        self.ask(self.task, f'1. {self.choices[0]}\n2. {self.choices[1]}')
        self.ask('先別改公告，給我兩個午餐選項。', '1. 豆腐。\n2. 拌飯。')
        self.ask('選第二個。', '拌飯。')
        self.assertIsNone(self.preview())

    def test_complete_displayed_variant_replaces_only_first_source_sentence(self):
        friendly = '歡迎！場地還在準備，請稍候。'
        self.ask('請寫兩種開場白，第一種正式，第二種親切。每行一種。', self.choices[0] + '\n' + friendly)
        self.ask(self.task.replace('最後一句', '第一句'), f'1. {friendly}\n2. {self.choices[0]}')
        self.ask('選第一句，親切版。', friendly)
        preview = self.preview()
        gid = self.create(preview[0])
        self.assertEqual(self.run_work(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.target).read_bytes(),
                         ('\ufeff' + friendly + '\t\r\n立即來取件。' + self.suffix).encode())
