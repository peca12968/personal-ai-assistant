import tempfile
import unittest
from pathlib import Path

from assistant import named_setting_read
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import Assistant
from assistant.store import Store
from test_autonomy import ScriptedEngine


class NamedSettingReadTests(unittest.TestCase):
    query = '逐字查閱蘇先生的助理回覆語氣。缺資料只回「未提供」。'

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.engine = ScriptedEngine('一般回覆')
        self.app = Assistant(self.store, self.engine)

    def record(self, note, *, sid=None, role='user'):
        return self.store.add_message(sid or self.sid, role, note)

    def test_same_request_distinguishes_missing_and_present_for_named_person(self):
        self.record('林小姐的預設回覆語氣是「直接清楚」。')
        self.record('蘇先生的回覆語氣是「猜測值」。', role='assistant')
        self.record('蘇先生的回覆語氣是「別的對話」。', sid=self.store.new_session())
        self.record('假設這項被採用。蘇先生的回覆語氣是「假設值」。')
        self.record('蘇先生的訓練起步方案為「額外的欄位」。')
        self.record('這句只是範例「蘇先生的回覆語氣是『測試』」。')
        missing = self.app.ask(self.sid, self.query)
        self.assertEqual(missing['content'], '未提供')
        source = self.record('正式紀錄蘇先生的回覆語氣是「逐條核對」。')
        known = self.app.ask(self.sid, self.query)
        self.assertEqual(known['content'], '逐條核對')
        inspected = named_setting_read.read(self.store, known['id'])
        self.assertEqual([row['id'] for row in inspected['plan']['sources']], [source])
        self.assertFalse(self.engine.prompts)

    def test_conflict_correction_and_withdrawal_are_scoped_and_restorable(self):
        initial = self.record('先記蘇先生的聊天口吻是「輕鬆、精簡」。那是他的助理。')
        first = self.app.ask(self.sid, self.query)
        self.assertEqual(first['content'], '輕鬆、精簡')
        self.record('蘇先生的話題風格是「用途不明」。')
        self.record('蘇先生的回覆語氣是「略快」。')
        self.assertIn('多筆', self.app.ask(self.sid, self.query)['content'])
        self.record('更正：林小姐的回覆語氣改成「改的是別人」。')
        self.assertIn('多筆', self.app.ask(self.sid, self.query)['content'])
        self.record('更正：蘇先生的回覆語氣改成「讀取 [D1:L2]」。')
        corrected = self.app.ask(self.sid, self.query)
        self.assertEqual(corrected['content'], '讀取 [D1:L2]')
        self.record('撤回蘇先生的助理回覆語氣設定。')
        self.assertEqual(self.app.ask(self.sid, self.query)['content'], '未提供')
        restore_backup(create_backup(self.store.path)['path'], self.root / 'restore')
        restored = Store(self.root / 'restore' / 'assistant.sqlite3')
        self.assertEqual(named_setting_read.read(restored, first['id'])['output'], '輕鬆、精簡')
        self.assertEqual(named_setting_read.read(restored, corrected['id'])['output'], '讀取 [D1:L2]')
        with restored.connect() as db:
            db.execute('UPDATE messages SET session_id=? WHERE id=?',
                       (restored.new_session(), initial))
        with self.assertRaisesRegex(ValueError, '對話來源'):
            validate_database(restored.path)

    def test_named_card_and_literal_training_field_use_exact_user_notes(self):
        self.record('先記錢小姐的聊天口吻是「逐項說明」。那是她的助理。')
        self.record('簡同學的訓練起步方案是「方案乙」。簡同學的回覆語氣是「簡短」。')
        self.assertEqual(self.app.ask(self.sid, '錢小姐預設的回覆語氣，依她那張設定卡怎麼寫？只貼說話方式。')['content'],
                         '逐項說明')
        self.assertEqual(self.app.ask(self.sid, '請逐字查閱簡同學的助理訓練起點。')['content'], '方案乙')
        self.assertEqual(self.app.ask(self.sid, self.query + '再幫我寫公告。')['content'], '一般回覆')
        self.assertEqual(len(self.engine.prompts), 1)
