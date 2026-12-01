import tempfile
import unittest
from pathlib import Path

from assistant import named_setting_read, setting_followup
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import Assistant
from assistant.store import Store
from test_autonomy import ScriptedEngine


class SettingFollowupTests(unittest.TestCase):
    tone = '那她平常的說話方式呢？'
    missing = ('那他的開頭方式呢？'
               '有定案就貼原句，缺資料回「未提供」，若不知道指誰就只問我是哪一位。')

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.engine = ScriptedEngine('一般回答')
        self.app = Assistant(self.store, self.engine)
        self.sid = self.store.new_session()

    def note(self, text, sid=None, role='user'):
        return self.store.add_message(sid or self.sid, role, text)

    def ask(self, prompt, **kwargs):
        return self.app.ask(self.sid, prompt, **kwargs)

    def test_same_pronoun_question_uses_the_current_explicit_scope(self):
        self.note('陸小姐的助理回覆語氣是「先結論再例子」。孟小姐的助理回覆語氣是「沉穩扼要」。')
        self.note('這輪只查孟小姐的助理。')
        self.note('我們就查陸小姐。', role='assistant')
        self.assertEqual(self.ask(self.tone)['content'], '沉穩扼要')
        self.note('這輪只問陸小姐的助理。')
        self.assertEqual(self.ask(self.tone)['content'], '先結論再例子')
        self.assertFalse(self.engine.prompts)

    def test_missing_owner_asks_one_question_and_revalidates_field_after_restore(self):
        self.note('方先生的助理訓練起點是「先看小模型成果」。')
        self.note('卓先生的助理訓練起點是「先整理實際需求」。')
        self.note('我還沒決定要查哪一位。')
        first = self.ask(self.missing)
        self.assertEqual(first['content'], setting_followup.OWNER_QUESTION)
        self.assertEqual(setting_followup.read(self.store, first['id'])['plan']['field'], '訓練起步方案')
        self.note('更正：方先生的助理訓練起點改成「先做離線驗收」。')
        archive = create_backup(self.store.path)['path']
        restore_backup(archive, self.root / 'restore')
        restored = Store(self.root / 'restore' / 'assistant.sqlite3')
        restored_app = Assistant(restored, self.engine)
        answer = restored_app.ask(self.sid, '方先生', expected_setting_parent=first['id'])
        self.assertEqual(answer['content'], '先做離線驗收')
        receipt = setting_followup.read(restored, answer['id'])
        self.assertEqual((receipt['plan']['parent'], receipt['plan']['field']), (first['id'], '訓練起步方案'))
        with self.assertRaisesRegex(ValueError, '已變更'):
            restored_app.ask(self.sid, '卓先生', expected_setting_parent=first['id'])
        self.assertFalse(self.engine.prompts)

    def test_withdrawal_and_missing_settings_do_not_reuse_another_persons_value(self):
        self.note('段先生的助理訓練起步方案是「先做環境確認」。')
        self.note('溫先生的助理訓練起步方案是「保留測試資料」。')
        self.note('我還沒選查誰。')
        clarification = self.ask(self.missing)
        self.assertEqual(clarification['content'], setting_followup.OWNER_QUESTION)
        self.note('撤回段先生的助理訓練起點設定。')
        answer = self.ask('我指的是段先生。', expected_setting_parent=clarification['id'])
        self.assertEqual(answer['content'], '未提供')
        self.assertFalse(self.engine.prompts)

    def test_stale_or_other_thread_reply_cannot_consume_pending_question(self):
        self.note('我還沒決定查哪一個人。')
        reply = self.ask('那他的訓練起點呢？')
        self.assertEqual(reply['content'], setting_followup.OWNER_QUESTION)
        with self.assertRaisesRegex(ValueError, '已變更'):
            self.app.ask(self.store.new_session(), '朱小姐', expected_setting_parent=reply['id'])
        self.note('先換個話題。')
        with self.assertRaisesRegex(ValueError, '已變更'):
            self.ask('朱小姐', expected_setting_parent=reply['id'])
        self.assertEqual(self.ask('朱小姐')['content'], '一般回答')
        self.assertIsNone(setting_followup.reply_owner('不是朱小姐。'))
        self.assertTrue(named_setting_read.matches('逐字查閱朱小姐的助理語氣。'))


if __name__=='__main__':
    unittest.main()
