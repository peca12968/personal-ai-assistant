import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, goal_guidance, goal_replies, issued_text
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.store import Store
from assistant.engine import Assistant
from test_autonomy import ScriptedEngine, action


class IssuedTextTests(unittest.TestCase):
    source = '家長 通知.txt'
    dest = '修正版.txt'
    task = '請用剛才交付的「家長 通知.txt」。請只把「照常。」改成「另行通知。」，其餘文字、換行都原樣保留，另存為「修正版.txt」。'

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / 'state' / 'assistant.sqlite3')
        self.sid = self.store.new_session()

    def issue(self, body, sid=None):
        sid = sid or self.sid
        gid = autonomy.create_goal(self.store, sid, '交付通知及內部明細', file_delivery=True)
        worker = ScriptedEngine(action('write_artifact', filename='內部.json', content='{"支出":1950}'),
                                action('write_artifact', filename=self.source, content=body),
                                action('deliver', filenames=[self.source, '內部.json'], report='完成。'))
        self.assertEqual(autonomy.run_goal(self.store, sid, gid, worker)['status'], 'report_ready')
        return gid

    def revise(self, sid=None):
        return autonomy.create_goal(self.store, sid or self.sid, self.task, file_delivery=True, from_chat=True)

    def run_revision(self, gid):
        return autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine())

    def test_pinned_saved_bytes_only_and_restored_delivery(self):
        original = '\ufeff  通知 👪\r\n\r\n照常。\t \r\n'
        old = self.issue(original)
        gid = self.revise()
        self.issue('另一份照常。')
        source_path = artifacts.directory(self.store, old) / self.source
        source_path.write_bytes(b'changed disk copy')
        result = self.run_revision(gid)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual([s['action']['tool'] for s in result['steps']], ['write_artifact', 'deliver'])
        expected = original.replace('照常。', '另行通知。').encode()
        self.assertEqual((artifacts.directory(self.store, gid) / self.dest).read_bytes(), expected)
        self.assertEqual(source_path.read_bytes(), b'changed disk copy')
        self.assertNotIn('1950', json.dumps(result, ensure_ascii=False))
        archive = self.root / 'saved.paibackup'
        create_backup(self.store.path, archive)
        restored = self.root / 'restored'
        restore_backup(archive, restored)
        copy = Store(restored / 'assistant.sqlite3')
        artifacts.rebuild(copy, self.sid, gid)
        self.assertEqual((artifacts.directory(copy, gid) / self.dest).read_bytes(), expected)
        with copy.connect() as db:
            db.execute("UPDATE autonomous_steps SET action_json=json_set(action_json,'$.args.content','不同') "
                       "WHERE goal_id=? AND sequence=1", (gid,))
        with self.assertRaises(ValueError):
            validate_database(copy.path)

    def test_duplicate_clarification_after_restore(self):
        self.issue('第一行照常。\n第二行照常。\n')
        gid = self.revise()
        wait = self.run_revision(gid)
        self.assertIn('出現 2 次', wait['question'])
        self.assertEqual(wait['artifacts'], [])
        archive = self.root / 'pending.paibackup'
        create_backup(self.store.path, archive)
        restore_backup(archive, self.root / 'copy')
        self.store = Store(self.root / 'copy' / 'assistant.sqlite3')
        snap = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, '只改第二處。', expected_fingerprint=snap['fingerprint'])
        result = self.run_revision(gid)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.dest).read_bytes(),
                         '第一行照常。\n第二行另行通知。\n'.encode())
        validate_database(self.store.path)

    def test_missing_sentence_source_and_other_session(self):
        self.issue('他人的照常。', self.store.new_session())
        missing = self.revise()
        gid = self.issue('已取消。')
        absent = self.revise()
        self.assertIn('原交付紀錄無法核對', self.run_revision(missing)['question'])
        self.assertIn('找不到指定原句', self.run_revision(absent)['question'])
        snap = goal_replies.snapshot(self.store, self.sid, absent)
        goal_replies.save(self.store, self.sid, absent, '原句是「已取消。」', expected_fingerprint=snap['fingerprint'])
        self.assertEqual(self.run_revision(absent)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, absent) / self.dest).read_bytes(), '另行通知。'.encode())
        gid = self.issue('另一個版本照常。')
        lost = self.revise()
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_artifacts WHERE goal_id=? AND name=?', (gid, self.source))
        self.assertTrue((artifacts.directory(self.store, gid) / self.source).is_file())
        result = self.run_revision(lost)
        self.assertIn('原交付紀錄無法核對', result['question'])
        self.assertFalse(result['artifacts'])

    def test_sent_chat_request_keeps_its_delivery_across_a_later_same_name(self):
        from assistant import answer_runs
        old = self.issue('上午照常。')
        assistant = Assistant(self.store, ScriptedEngine('修訂要求已準備，可保存目標。'))
        completed = assistant.ask(self.sid, self.task)
        prepared = assistant.prepare_context(self.sid, self.task)
        self.issue('晚上照常。')
        with self.assertRaisesRegex(ValueError, '保存來源已變更'):
            answer_runs.begin(self.store, self.sid, 'c' * 32, self.task, prepared)
        gid = self.revise()
        pin = autonomy.get_goal(self.store, self.sid, gid)['conversation_context'][issued_text.KEY]
        self.assertEqual((pin['answer_id'], pin['goal_id']), (completed['id'], old))
        self.assertEqual(self.run_revision(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.dest).read_bytes(), '上午另行通知。'.encode())
        validate_database(self.store.path)

    def test_revise_one_delivered_file_and_carry_the_named_companion_exactly(self):
        from assistant import web_goals

        keep = '場務備註.txt'
        original = '\ufeff活動照常。\r\n  公開通知\r\n'
        companion = '內場照常。\r\n \t照常。\r\n'
        objective = self.task + f'「{keep}」照舊，和新版一起交付。'

        def issue_pair(notice, notes):
            gid = autonomy.create_goal(self.store, self.sid, '交付通知及場務備註。', file_delivery=True)
            result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename=self.source, content=notice),
                action('write_artifact', filename=keep, content=notes),
                action('deliver', filenames=[self.source, keep], report='兩份交付。')))
            self.assertEqual(result['status'], 'report_ready')
            return gid

        old = issue_pair(original, companion)
        chat = Assistant(self.store, ScriptedEngine('已記下只修訂公告，沿用場務備註。'))
        answer = chat.ask(self.sid, objective)
        issue_pair('新一批照常。', '另一批場務。')
        gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True, file_delivery=True)
        result = self.run_revision(gid)
        self.assertEqual(result['status'], 'report_ready')
        pin = result['conversation_context'][issued_text.KEY]
        self.assertEqual((pin['answer_id'], pin['goal_id']), (answer['id'], old))
        self.assertEqual([s['action']['tool'] for s in result['steps']], ['write_artifact', 'write_artifact', 'deliver'])
        files = [(self.dest, original.replace('照常。', '另行通知。')), (keep, companion)]
        for name, expected in files:
            self.assertEqual((artifacts.directory(self.store, gid) / name).read_bytes(), expected.encode())
        self.assertEqual((artifacts.directory(self.store, old) / self.source).read_bytes(), original.encode())
        self.assertEqual(result['steps'][-1]['action']['args']['filenames'], [self.dest, keep])
        backup = create_backup(self.store.path)
        restored = self.root / 'paired'
        restore_backup(backup['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        review = web_goals.read(copy, self.sid, gid)
        for receipt, (name, expected) in zip(review['files'], files, strict=True):
            self.assertEqual(web_goals.download(copy, self.sid, gid, name, receipt['sha256'])['content'], expected)
        with copy.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_remove(observation_json,'$.artifacts[1]') "
                       "WHERE goal_id=? AND sequence=3", (gid,))
        with self.assertRaises(ValueError):
            validate_database(copy.path)

    def test_web_pair_runs_off_and_will_not_carry_a_file_from_a_separate_delivery(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp
        from tests.test_html_chat import FakeQwen

        source, dest, other = '閉館告示.txt', '閉館告示新版.txt', '清點表.csv'
        notice, checklist = '　今晚七點離場。\r\n', '項目,數量\r\n引導牌,4\r\n'
        objective = (f'幫我把剛才交付的「{source}」裡的「今晚七點離場。」改成「今晚八點離場。」，'
                     f'其餘保持原樣，另存為「{dest}」。請「{other}」保持原樣，與修訂版一併交付。')
        self.assertIsNone(issued_text.paired_request(objective.replace('請「', '不要「')))
        self.assertIsNone(issued_text.paired_request(objective.replace('其餘保持原樣，', '其餘保持原樣，只需交付公告稿，')))

        def issue(*entries):
            gid = autonomy.create_goal(self.store, self.sid, '交付閉館文件。', file_delivery=True)
            actions = [action('write_artifact', filename=name, content=body) for name, body in entries]
            actions.append(action('deliver', filenames=[name for name, _ in entries], report='交付。'))
            self.assertEqual(autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(*actions))['status'], 'report_ready')

        def run():
            gid = app.dispatch('create-goal', {'sid': self.sid, 'objective': objective})['goal']
            before = web_goals.read(self.store, self.sid, gid)
            self.assertTrue(before['literal_batch'])
            app.dispatch('run-goal', {'sid': self.sid, 'goal': gid, 'fingerprint': before['fingerprint'],
                                      'expected_model': app.model_state()})
            app.worker.join(5)
            self.assertEqual(app.status()['stage'], 'done', app.status()['error'])
            self.assertEqual(app.mode, 'off')
            return gid, web_goals.read(self.store, self.sid, gid)

        with patch('assistant.html_chat.Qwen27Engine', FakeQwen):
            app = ChatApp(self.store, controlled=True)
        with patch.object(app.engine, 'answer', side_effect=AssertionError('verbatim revision called the model')) as model:
            issue((other, checklist))
            issue((source, notice))
            waiting, review = run()
            self.assertEqual(review['status'], 'needs_input')
            self.assertIn(other, review['question'])
            self.assertEqual(autonomy.get_goal(self.store, self.sid, waiting)['artifacts'], [])
            issue((source, notice), (other, checklist))
            finished, review = run()
            self.assertEqual(review['status'], 'report_ready')
            self.assertEqual([file['name'] for file in review['files']], [dest, other])
            self.assertEqual((artifacts.directory(self.store, finished) / other).read_bytes(), checklist.encode())
            model.assert_not_called()
        app.close()
        validate_database(self.store.path)

    def test_scope_keeps_conditional_quoted_or_extra_work_in_normal_worker(self):
        self.assertIsNotNone(issued_text.request(self.task))
        inline = '幫我把剛才交付的「家長 通知.txt」裡的「照常。」改成「另行通知。」，其他照舊，另存成修正版.txt。'
        self.assertEqual(issued_text.request(inline), issued_text.request(self.task))
        for request in ('如果可以，' + self.task, '他說「' + self.task + '」', self.task + '另外請新增活動日期。',
                        self.task.replace('請只把', '不要把'), self.task.replace(self.dest, self.source)):
            self.assertIsNone(issued_text.request(request), request)

    def test_occurrence_in_initial_request_preserves_overlapping_matches(self):
        self.issue('AAAA\r\n')
        task = '請將剛才交付的「家長 通知.txt」中的「AAA」改成「B」，其餘文字、空白與換行原樣保留，另存為「修正版.txt」。只改第二處。'
        gid = autonomy.create_goal(self.store, self.sid, task, file_delivery=True, from_chat=True)
        self.assertEqual(self.run_revision(gid)['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, gid) / self.dest).read_bytes(), b'AB\r\n')

    def test_batch_revision_uses_one_original_and_keeps_other_edits_when_one_is_corrected(self):
        original = '\ufeff  入口 A-17。\r\nB-23 已登記。\r\n後場 B-23。\t\r\n'
        source = self.issue(original)
        goal = ('請用剛才交付的「家長 通知.txt」。請只把「A-17」改成「B-23」。'
                '請只把「B-23」改成「C-41」。其他文字、空白與換行原樣保留。另存為「修正版.txt」。')
        gid = autonomy.create_goal(self.store, self.sid, goal, file_delivery=True, from_chat=True)
        waiting = self.run_revision(gid)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertIn('第 2 項', waiting['question'])
        self.assertEqual(waiting['artifacts'], [])
        goal_replies.save(self.store, self.sid, gid, '還要確認。',
                          expected_fingerprint=goal_replies.snapshot(self.store, self.sid, gid)['fingerprint'])
        still_waiting = self.run_revision(gid)
        self.assertIn('請指定要補答的項目', still_waiting['question'])
        self.assertEqual(still_waiting['artifacts'], [])
        goal_replies.save(self.store, self.sid, gid, '第2項只改第2處。',
                          expected_fingerprint=goal_replies.snapshot(self.store, self.sid, gid)['fingerprint'])
        old = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=1)
        self.assertEqual(old['status'], 'paused')
        folder = artifacts.directory(self.store, gid)
        first = '\ufeff  入口 B-23。\r\nB-23 已登記。\r\n後場 C-41。\t\r\n'.encode()
        self.assertEqual((folder / self.dest).read_bytes(), first)
        goal_guidance.save(self.store, self.sid, gid, '第2項新句改成「D-58」。另存為「核准版.txt」。',
                           expected_fingerprint=goal_guidance.snapshot(self.store, self.sid, gid)['fingerprint'])
        final = self.run_revision(gid)
        self.assertEqual(final['status'], 'report_ready')
        expected = '\ufeff  入口 B-23。\r\nB-23 已登記。\r\n後場 D-58。\t\r\n'.encode()
        self.assertEqual((folder / '核准版.txt').read_bytes(), expected)
        self.assertEqual((folder / self.dest).read_bytes(), first)
        self.assertEqual((artifacts.directory(self.store, source) / self.source).read_bytes(), original.encode())
        validate_database(self.store.path)

    def test_batch_overlap_keeps_original_and_waits_before_writing(self):
        self.issue('庫存 AB。\r\n下次 C。')
        goal = ('請用剛才交付的「家長 通知.txt」。請只把「AB」改成「X」。'
                '請只把「B」改成「Y」。其他原樣保留。另存為「修正版.txt」。')
        self.assertIsNone(issued_text.batch_request(goal + '另外重寫下次備註。'))
        gid = autonomy.create_goal(self.store, self.sid, goal, file_delivery=True, from_chat=True)
        waiting = self.run_revision(gid)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertIn('重疊', waiting['question'])
        self.assertEqual(waiting['artifacts'], [])
