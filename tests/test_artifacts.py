import contextlib
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts as f, autonomy as a, goal_artifact_revision, goal_guidance, goal_replies, goal_review
from assistant.answer_runs import LeaseBusy, lease
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.store import Store
from assistant.autonomy_status import goal_context
from scripts.publish import validate_path
from test_autonomy import ScriptedEngine, action


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / 'state' / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.gid = a.create_goal(self.store, self.sid, '交付整理文件', file_delivery=True)

    def test_actual_utf8_bytes_and_delivery_receipt_match(self):
        body = '# 測試成果\n\n可使用的內容。\n'
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='成果.md', content=body),
            action('deliver', report='文件已交付，待確認。', filenames=['成果.md'])))
        self.assertEqual(result['status'], 'report_ready')
        receipt = result['steps'][-1]['observation']['artifacts'][0]
        actual = (f.directory(self.store, self.gid) / '成果.md').read_bytes()
        self.assertEqual(actual, body.encode('utf-8'))
        self.assertEqual(receipt['sha256'], hashlib.sha256(actual).hexdigest())
        self.assertEqual(receipt['size_bytes'], len(actual))
        summary = goal_context(self.store, self.sid)['goals'][0]
        self.assertTrue(summary['file_delivery'])
        self.assertEqual(summary['saved_artifact_count'], 1)
        self.assertNotIn(body, json.dumps(summary, ensure_ascii=False))
        self.assertNotIn('成果.md', json.dumps(summary, ensure_ascii=False))
        self.assertNotIn(str(self.store.path), json.dumps(summary))

    def test_named_delivery_cannot_finish_with_only_the_revised_file(self):
        gid = a.create_goal(self.store, self.sid, '只交付「入口.json」、`提醒.md`及「器材.csv」。', file_delivery=True)
        files = {'入口.json': '{"門":"西門"}', '提醒.md': '# 入口提醒\n', '器材.csv': '項目,件數\n背帶,4\n'}
        pending = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            *(action('write_artifact', filename=name, content=content) for name, content in files.items()),
            action('write_artifact', filename='草稿.txt', content='內部備註')), max_steps=4)
        result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=['入口.json'], report='只交其中一份。'),
            action('deliver', filenames=[*files, '草稿.txt'], report='混入未指定的草稿。'),
            action('deliver', filenames=list(files), report='交付三份指定檔案。')), max_steps=3)
        self.assertEqual([step['action']['tool'] for step in result['steps'][4:]], ['invalid', 'invalid', 'deliver'])
        self.assertEqual(result['steps'][:4], pending['steps'])
        self.assertEqual([row['name'] for row in result['steps'][-1]['observation']['artifacts']], list(files))
        validate_database(self.store.path)

    def test_delivery_repairs_only_the_reviewed_disk_conflict_and_retries_without_model(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        contents = {'動線.json': '{"出口":"東側"}', '值勤.md': '# 值勤\n', '封條.csv': '品項,封條\n讀卡器,S-8\n'}
        gid = a.create_goal(self.store, self.sid, '只交付「動線.json」、「值勤.md」及「封條.csv」。', file_delivery=True)
        initial = a.run_goal(self.store, self.sid, gid, ScriptedEngine(*(action('write_artifact', filename=name, content=body)
            for name, body in contents.items())), max_steps=3)
        folder = f.directory(self.store, gid)
        retained = {name: (folder / name).stat().st_mtime_ns for name in ('動線.json', '封條.csv')}
        target = folder / '值勤.md'
        target.write_bytes(b'external edits\r\n')
        paused = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=list(contents), report='三份檔案已核對。')))
        self.assertEqual(paused['status'], 'paused')
        reviewed = web_goals.read(self.store, self.sid, gid)
        files = reviewed['delivery_recovery']
        self.assertEqual([(row['name'], row['status']) for row in files],
                         [('動線.json', 'matches'), ('值勤.md', 'changed'), ('封條.csv', 'matches')])
        self.assertFalse(reviewed['files'])
        app = ChatApp(self.store, controlled=True)
        body = {'sid': self.sid, 'goal': gid, 'name': '值勤.md', 'fingerprint': reviewed['fingerprint'],
                'ticket': files[1]['ticket']}
        target.write_bytes(b'later external edits\r\n')
        with self.assertRaises(ValueError):
            app.dispatch('recover-delivery-file', body)
        self.assertEqual(target.read_bytes(), b'later external edits\r\n')
        fresh = web_goals.read(self.store, self.sid, gid)
        saved = app.dispatch('recover-delivery-file', dict(body, ticket=fresh['delivery_recovery'][1]['ticket']))
        self.assertEqual((folder / saved['archived']).read_bytes(), b'later external edits\r\n')
        self.assertEqual(target.read_bytes(), contents['值勤.md'].encode())
        self.assertEqual(retained, {name: (folder / name).stat().st_mtime_ns for name in retained})
        self.assertEqual(app.mode, 'off')
        ready = web_goals.read(self.store, self.sid, gid)
        self.assertTrue(ready['delivery_retry'])
        final = a.run_goal(self.store, self.sid, gid, None, delivery_retry=ready['delivery_retry'],
                           expected_fingerprint=ready['fingerprint'])
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(final['steps'][:3], initial['steps'])
        self.assertEqual([row['name'] for row in final['steps'][-1]['observation']['artifacts']], list(contents))
        self.assertEqual(retained, {name: (folder / name).stat().st_mtime_ns for name in retained})
        validate_database(self.store.path)

    def test_recovery_interrupted_after_archiving_leaves_retry_and_the_external_bytes_intact(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        gid = a.create_goal(self.store, self.sid, '只交付「確認.txt」及「項目.json」。', file_delivery=True)
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='確認.txt', content='已核對'),
            action('write_artifact', filename='項目.json', content='{"編號":74}')), max_steps=2)
        folder = f.directory(self.store, gid)
        external = folder / '確認.txt'
        external.write_bytes(b'external copy')
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=['確認.txt', '項目.json'], report='核對兩份。')))
        current = web_goals.read(self.store, self.sid, gid)
        app = ChatApp(self.store, controlled=True)
        body = {'sid': self.sid, 'goal': gid, 'name': external.name, 'fingerprint': current['fingerprint'],
                'ticket': current['delivery_recovery'][0]['ticket']}
        with patch.object(f, 'materialize', side_effect=OSError('interrupted file write')):
            with self.assertRaisesRegex(ValueError, '磁碟版本已保留'):
                app.dispatch('recover-delivery-file', body)
        archive, = folder.glob('保留磁碟版本-*/確認.txt')
        self.assertEqual(archive.read_bytes(), b'external copy')
        self.assertFalse(external.exists())
        ready = web_goals.read(self.store, self.sid, gid)
        self.assertEqual([row['status'] for row in ready['delivery_recovery']], ['missing', 'matches'])
        clone_path = self.root / 'disk-recovery-restored'
        restore_backup(create_backup(self.store.path)['path'], clone_path)
        clone = Store(clone_path / 'assistant.sqlite3')
        restored = web_goals.read(clone, self.sid, gid)
        result = a.run_goal(clone, self.sid, gid, None, delivery_retry=restored['delivery_retry'],
                            expected_fingerprint=restored['fingerprint'])
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual((f.directory(clone, gid) / '確認.txt').read_bytes(), '已核對'.encode())
        self.assertEqual(archive.read_bytes(), b'external copy')

    def test_finished_delivery_disk_recovery_keeps_the_original_receipt_after_restore(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        name = '完成稿.txt'
        body = '已簽核的內容\r\n'
        final = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename=name, content=body),
            action('write_artifact', filename='附件.json', content='{"數量":3}'),
            action('deliver', filenames=[name, '附件.json'], report='已完成交付。')))
        self.assertEqual(final['status'], 'report_ready')
        folder = f.directory(self.store, self.gid)
        (folder / name).write_bytes(b'outside edits')

        def repair(app):
            review = web_goals.read(app.store, self.sid, self.gid)
            self.assertEqual(review['status'], 'report_ready')
            self.assertIsNone(review['delivery_retry'])
            row = next(row for row in review['delivery_recovery'] if row['name'] == name)
            return app.dispatch('recover-delivery-file', {'sid': self.sid, 'goal': self.gid, 'name': name,
                'fingerprint': review['fingerprint'], 'ticket': row['ticket']})

        app = ChatApp(self.store, controlled=True)
        with patch.object(f, '_ensure_file', side_effect=OSError('interrupted after archiving')):
            with self.assertRaisesRegex(ValueError, '磁碟版本已保留'):
                repair(app)
        archive, = folder.glob('保留磁碟版本-*/完成稿.txt')
        self.assertEqual(archive.read_bytes(), b'outside edits')
        self.assertFalse((folder / name).exists())

        restored_path = self.root / 'restored-completed-delivery'
        restore_backup(create_backup(self.store.path)['path'], restored_path)
        restored = Store(restored_path / 'assistant.sqlite3')
        app = ChatApp(restored, controlled=True)
        with self.assertRaises(FileNotFoundError):
            f.directory(restored, self.gid)
        with restored.connect() as db:
            inventory = f.inventory(db, self.gid)
        before = web_goals.read(restored, self.sid, self.gid)
        self.assertIsNone(repair(app)['archived'])
        target = f.directory(restored, self.gid)
        self.assertEqual((target / name).read_bytes(), body.encode('utf-8'))
        self.assertFalse((target / '附件.json').exists())
        after = web_goals.read(restored, self.sid, self.gid)
        self.assertEqual((after['status'], after['steps'], after['files']),
                         ('report_ready', before['steps'], before['files']))
        self.assertEqual([row['status'] for row in after['delivery_recovery']], ['matches', 'missing'])
        self.assertEqual(archive.read_bytes(), b'outside edits')
        with restored.connect() as db:
            self.assertEqual(f.inventory(db, self.gid), inventory)
        validate_database(restored.path)

    def test_changed_delivery_manifest_survives_interrupted_publication_and_restore(self):
        from assistant import goal_artifact_manifest, web_goals
        from assistant.html_chat import ChatApp

        initial = '交付檔案「場次.csv」及「場務.md」。'
        gid = a.create_goal(self.store, self.sid, initial, file_delivery=True)
        notes = '# 說明\n場務保留原先的安排。\n'
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='場次.csv', content='場次,座位\n試場,7\n'),
            action('write_artifact', filename='場務.md', content=notes)), max_steps=2)
        app = ChatApp(self.store, controlled=True)
        before = web_goals.read(self.store, self.sid, gid)
        original_payload = {'sid': self.sid, 'goal': gid, 'fingerprint': before['fingerprint'],
                            'manifest_update': True, 'answer': '交付清單將「場次.csv」改為「晚場.csv」。'}
        with self.assertRaisesRegex(ValueError, '目前有效'):
            app.dispatch('reply-goal', dict(original_payload, answer='交付清單移除「不存在.txt」。'))
        review = app.dispatch('reply-goal', original_payload)
        self.assertEqual(review['delivery_manifest']['files'], [{'name': '晚場.csv', 'status': 'missing'},
                                                                {'name': '場務.md', 'status': 'written'}])
        self.assertEqual(app.mode, 'off')
        with self.assertRaises(ValueError):
            app.dispatch('reply-goal', original_payload)
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='晚場.csv', content='場次,座位\n晚場,8\n'),
            action('write_artifact', filename='補記.txt', content='本項另做補記。')), max_steps=2)
        selected = ['晚場.csv', '場務.md', '補記.txt']
        with patch.object(f, 'materialize', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('deliver', filenames=selected, report='交付成果。')))
        halted = web_goals.read(self.store, self.sid, gid)
        self.assertEqual(halted['status'], 'paused')
        self.assertIsNotNone(halted['delivery_retry'])
        self.assertFalse(halted['files'])
        copy_path = self.root / 'delivery-list-restored'
        restore_backup(create_backup(self.store.path)['path'], copy_path)
        copy = Store(copy_path / 'assistant.sqlite3')
        restored_review = web_goals.read(copy, self.sid, gid)
        self.assertEqual(restored_review['delivery_manifest'], halted['delivery_manifest'])
        done = a.run_goal(copy, self.sid, gid, None, delivery_retry=restored_review['delivery_retry'],
                          expected_fingerprint=restored_review['fingerprint'])
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual([row['name'] for row in done['steps'][-1]['observation']['artifacts']], selected)
        proof = done['steps'][-1]['observation'][goal_artifact_manifest.RECEIPT]
        self.assertEqual(proof['manifest']['events'][-1]['citation'], '[更正#1]')
        self.assertEqual((f.directory(copy, gid) / '場務.md').read_bytes(), notes.encode())
        validate_database(copy.path)
        with copy.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json,"
                       "'$.artifact_manifest_v1.manifest.events[1].filenames[1]','冒名.csv') WHERE goal_id=? AND sequence=5", (gid,))
        with self.assertRaisesRegex(ValueError, '交付清單.*保存紀錄'):
            validate_database(copy.path)

    def test_answer_can_change_only_the_authorized_part_of_a_manifest(self):
        from assistant import web_goals

        gid = a.create_goal(self.store, self.sid, '交付清單：guide.md、list.csv。請先確認窗口。', file_delivery=True)
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('ask', question='窗口是哪一個？')))
        current = web_goals.read(self.store, self.sid, gid)
        with self.assertRaisesRegex(ValueError, '目前有效'):
            goal_replies.save(self.store, self.sid, gid, '窗口為北窗。交付清單移除 absent.txt。',
                              expected_fingerprint=current['fingerprint'])
        goal_replies.save(self.store, self.sid, gid,
                          '窗口為北窗。交付清單新增 seal.json。交付清單移除 list.csv。'
                          '舉例說「交付清單改為備案.md」。交付清單改為候選.md，好嗎？',
                          expected_fingerprint=current['fingerprint'])
        review = web_goals.read(self.store, self.sid, gid)
        self.assertEqual(review['delivery_manifest']['files'], [{'name': 'guide.md', 'status': 'missing'},
                                                                {'name': 'seal.json', 'status': 'missing'}])

    def test_ordinary_table_handoff_keeps_selected_receipt_and_exact_cells(self):
        from assistant import answer_runs, issued_table as table
        from assistant.engine import Assistant
        body = '材料,庫位,單價,備註\n棉紙,A-007,15,internal-only\n銅版紙,B-080,25,other-row'
        name = '報價.csv'

        def issue(sid, gid, content):
            result = a.run_goal(self.store, sid, gid, ScriptedEngine(
                action('write_artifact', filename=name, content=content),
                action('deliver', report='完成。', filenames=[name])))
            self.assertEqual(result['status'], 'report_ready')

        issue(self.sid, self.gid, body)
        other = self.store.new_session()
        q = '請查剛才交付的報價表，核對棉紙的庫位與單價，再附原表指紋。'
        self.assertEqual(goal_context(self.store, other, q)[table.CHAT]['status'], 'no_delivery')
        issue(other, a.create_goal(self.store, other, '報價', file_delivery=True), body.replace('A-007', 'other'))
        assistant = Assistant(self.store, ScriptedEngine('核對完成。'))
        answer = assistant.ask(self.sid, q)
        selected = self.store.answer_context(answer['id'])['autonomous_goals'][table.CHAT]
        self.assertEqual(selected['fields'], {'材料': '棉紙', '庫位': 'A-007', '單價': '15'})
        self.assertNotIn('internal-only', str(selected))
        prepared = assistant.prepare_context(self.sid, q)
        newer = a.create_goal(self.store, self.sid, '新版報價', file_delivery=True)
        issue(self.sid, newer, body.replace('A-007', 'A-010'))
        with self.assertRaisesRegex(ValueError, '保存來源已變更'):
            answer_runs.begin(self.store, self.sid, 'b'*32, q, prepared)
        objective = '請依剛才的報價表交付 交接.json，欄位為「庫位」、「原報價表指紋」。'
        gid = a.create_goal(self.store, self.sid, objective, from_chat=True, file_delivery=True)
        context = a.get_goal(self.store, self.sid, gid)['conversation_context']
        with self.store.connect() as db:
            proof = table.original(db, self.sid, objective, context['messages'], context[table.KEY])
        path = f.directory(self.store, self.gid) / name
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        path.unlink()
        current = table.evidence(self.store, self.sid, proof)
        self.assertEqual((current['sha256'], current['disk'], current['goal_id']), (sha, 'missing', self.gid))
        for wrong in ({'原報價表指紋': 'f'*64}, {'庫位': 'A-007'}, {'列': [{'原報價表指紋': '0'*64}]}):
            with self.assertRaisesRegex(ValueError, '原表指紋'):
                table.check_action(objective, {'tool': 'write_artifact', 'args': {
                    'filename': '交接.json', 'content': json.dumps(wrong)}}, [], current)
        content = json.dumps({'原報價表指紋': sha, '庫位': 'A-007'}, ensure_ascii=False)
        worker = ScriptedEngine(action('write_artifact', filename='交接.json', content=content),
                                action('deliver', report='交付。', filenames=['交接.json']))
        result = a.run_goal(self.store, self.sid, gid, worker)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual((f.directory(self.store, gid) / '交接.json').read_bytes(), content.encode())
        validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_artifacts WHERE goal_id=?', (self.gid,))
        current = table.evidence(self.store, self.sid, proof)
        self.assertEqual(current['status'], 'original_unverified')
        self.assertNotIn('sha256', current)
        self.assertNotIn('fields', current)

    def test_multirow_handoff_pins_file_and_replays_cell_updates(self):
        from assistant import issued_table
        from assistant.engine import Assistant, EngineError
        name = '備料.csv'
        body = '組別,份數,每盒容量,內部備註\n青隊,12,4,hidden1\n青隊二班,21,6,hidden2\n備用組,30,7,hidden3'
        def issue(gid, text):
            result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename=name, content=text),
                action('deliver', filenames=[name], report='交付。')))
            self.assertEqual(result['status'], 'report_ready')
        issue(self.gid, body)
        def fail():
            raise EngineError('回答中斷')
        chat = Assistant(self.store, ScriptedEngine('已查。', '已記下。', fail, '已更正。', '晚安。'))
        q = '請查剛才的備料表。只處理青隊二班與青隊，核對份數及每盒容量。不要列出內部備註。'
        first = chat.ask(self.sid, q)['id']
        table = self.store.answer_context(first)['autonomous_goals'][issued_table.CHAT]
        group = table['group']
        self.assertEqual([s['name'] for s in group['rows']], ['青隊二班', '青隊'])
        self.assertEqual([s['values']['份數'] for s in group['rows']], ['21', '12'])
        self.assertEqual(group['columns'], ['份數', '每盒容量'])
        self.assertNotIn('hidden', str(table))
        self.assertNotIn('備用組', str(table))
        newer = a.create_goal(self.store, self.sid, '另一次備料', file_delivery=True)
        issue(newer, body.replace('21,6', '80,8'))
        (f.directory(self.store, self.gid) / name).write_bytes(b'external copy')
        for invalid in ('更正，青隊的人數改為 12。', '假如青隊的份數改為 12。',
                        '更正，備用組的份數改為 12。', '更正，青隊的份數可能改為 12。'):
            self.assertNotIn(issued_table.CHAT, goal_context(self.store, self.sid, invalid))
        edit = '更正，青隊二班的份數改為 16。'
        self.assertNotIn(issued_table.CHAT, goal_context(self.store, self.store.new_session(), edit))
        second = chat.ask(self.sid, edit)['id']
        with self.assertRaises(EngineError):
            chat.ask(self.sid, '更正，青隊二班的份數改為 19，其餘照舊。')
        mid = chat.retry(self.sid)['id']
        updated = self.store.answer_context(mid)['autonomous_goals'][issued_table.CHAT]
        self.assertEqual((updated['goal_id'], updated['sha256'], updated['disk']), (self.gid, table['sha256'], 'changed'))
        self.assertEqual((updated['previous_answer_id'], updated['table_request']), (second, q))
        self.assertEqual(updated['cell_updates'], [{'row': '青隊二班', 'field': '份數', 'value': n} for n in ('16','19')])
        self.assertEqual(updated['group'], group)
        self.assertIn('青隊二班　份數：19', issued_table.describe(updated))
        objective = '請依剛才的備料表與最新更正交付 盒數.json。'
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True, from_chat=True)
        chat.ask(self.sid, '晚安。')
        self.assertNotIn(issued_table.CHAT, goal_context(self.store, self.sid, edit))
        backup = self.root / 'groups.paibackup'
        create_backup(self.store.path, backup)
        restore_backup(backup, self.root / 'restore')
        store = Store(self.root / 'restore' / 'assistant.sqlite3')
        ctx = a.get_goal(store, self.sid, gid)['conversation_context']
        with store.connect() as db:
            proof = issued_table.original(db, self.sid, objective, ctx['messages'], ctx[issued_table.KEY])
        current = issued_table.evidence(store, self.sid, proof)
        self.assertEqual(current['disk'], 'missing')
        self.assertEqual(current['group'], group)
        self.assertEqual(current['cell_updates'], updated['cell_updates'])
        with store.connect() as db:
            db.execute('DELETE FROM autonomous_artifacts WHERE goal_id=?', (self.gid,))
        unverified = issued_table.evidence(store, self.sid, proof)
        self.assertNotIn('group', unverified)
        self.assertNotIn('sha256', unverified)
        self.assertEqual(unverified['cell_updates'], updated['cell_updates'])

    def test_explicit_row_list_handles_missing_duplicate_quoted_and_numeric_ids(self):
        from assistant import issued_rows
        header = ['組別', '件數', '成本']
        rows = [['Ａ與Ｂ', '', 'secret1'], ['A', '10', 'secret2'], ['007', '2', 'secret3'], ['007', '3', 'secret4']]
        q = '請查剛才的備料表。只處理「Ａ與Ｂ」、007及缺貨組，核對件數。'
        group = issued_rows.project(q, header, rows)
        self.assertEqual(group['rows'], [{'name': 'Ａ與Ｂ', 'match': 'unique', 'values': {'件數': ''}},
                         {'name': '007', 'match': 'duplicate'}, {'name': '缺貨組', 'match': 'missing'}])
        self.assertNotIn('secret', str(group))
        for text in ('請翻譯：「只處理A與007，核對件數。」', '只處理A或007，核對件數。',
                     '只處理A與007以外，核對件數。', '只處理A與A，核對件數。'):
            self.assertFalse(issued_rows.project(text, header, rows))
        direct = '請查剛才的備料表，分別核對「Ａ與Ｂ」跟007的件數和成本。不要列出成本。'
        self.assertEqual(issued_rows.project(direct, header, rows)['columns'], ['件數'])
        self.assertFalse(issued_rows.project('只處理Ａ與Ｂ及007，核對件數。', header, rows))
        reduced = issued_rows.project(q + '不含缺貨組。', header, rows)
        self.assertEqual([r['name'] for r in reduced['rows']], ['Ａ與Ｂ', '007'])
        self.assertFalse(issued_rows.project('只查A與007，核對A的成本，核對007的件數。', header, rows))

    def test_table_row_identity_and_hash_only_request(self):
        from assistant import issued_table as table
        header = ['編號', '到場時間', '件數']
        rows = [['011', '09:05', '3'], ['12', '09:10', '6']]
        self.assertEqual(table._fields('訂量改 12，請核對件數', header, rows), {})
        self.assertEqual(table._fields('請核對編號 011 的件數', header, rows), {'編號': '011', '件數': '3'})
        self.assertEqual(table._fields('編號 011 改到 11:05，只要原表指紋', header, rows), {})
        self.assertEqual(table.reference('請查剛才的「Ａ.csv」'), 'Ａ.csv')

    def test_row_reply_pins_old_delivery_and_holds_through_clarification_and_restore(self):
        from assistant import issued_table as table
        from assistant.engine import Assistant
        name = '排班.csv'
        body = '班別,集合時間,人數,內部備註\n晚班,18:00,2,private-A\n晚班支援,19:30,3,private-B'

        def issue(gid, text):
            result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename=name, content=text),
                action('deliver', report='排班已交付。', filenames=[name])))
            self.assertEqual(result['status'], 'report_ready')

        issue(self.gid, body)
        chat = Assistant(self.store, ScriptedEngine('請提供第一欄名稱。', '請指定完整列名。', '已核對。', '晚安。'))
        q = '請查剛才的排班表，核對集合時間和人數。車輛提早 15 分鐘到。'
        initial = chat.ask(self.sid, q)
        other = a.create_goal(self.store, self.sid, '同名排班', file_delivery=True)
        issue(other, body.replace('19:30,3', '17:15,8'))
        first_bytes = (f.directory(self.store, self.gid) / name).read_bytes()
        (f.directory(self.store, self.gid) / name).write_text('磁碟已換版', encoding='utf8')
        unresolved = chat.ask(self.sid, '支援那列。')
        unresolved_proof = self.store.answer_context(unresolved['id'])['autonomous_goals'][table.CHAT]
        self.assertEqual(unresolved_proof['status'], 'select_row')
        self.assertNotIn('fields', unresolved_proof)
        choice = '「晚班支援」'
        mid = chat.ask(self.sid, choice)['id']
        proof = self.store.answer_context(mid)['autonomous_goals'][table.CHAT]
        self.assertEqual(proof['fields'], {'班別': '晚班支援', '集合時間': '19:30', '人數': '3'})
        self.assertEqual(proof['sha256'], hashlib.sha256(first_bytes).hexdigest())
        self.assertEqual((proof['goal_id'], proof['previous_answer_id'], proof['responding_to'], proof['disk']),
                         (self.gid, initial['id'], unresolved['id'], 'changed'))
        self.assertEqual(proof['previous_request'], q)
        self.assertNotIn('private-', str(proof))
        self.assertIn(q, table.describe(proof))
        objective = '請依剛才的排班表及剛才選的班別交付 集合.json。'
        self.assertEqual(table.reference('請依剛才的排班表以及新的集合條件交付 集合.json。'), '排班表')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True, from_chat=True)
        chat.ask(self.sid, '晚安。')
        self.assertNotIn(table.CHAT, goal_context(self.store, self.sid, choice))
        archive = self.root / 'shift.paibackup'
        create_backup(self.store.path, archive)
        restored = self.root / 'restore'
        restore_backup(archive, restored)
        store = Store(restored / 'assistant.sqlite3')
        context = a.get_goal(store, self.sid, gid)['conversation_context']
        with store.connect() as db:
            origin = table.original(db, self.sid, objective, context['messages'], context[table.KEY])
        evidence = table.evidence(store, self.sid, origin)
        self.assertEqual((evidence['disk'], evidence['fields'], evidence['user_report'], evidence['previous_request']),
                         ('missing', proof['fields'], choice, q))
        content = json.dumps({'班別': '晚班支援', '接車': '19:15', '原排班表指紋': proof['sha256']}, ensure_ascii=False)
        result = a.run_goal(store, self.sid, gid, ScriptedEngine(action('write_artifact', filename='集合.json', content=content),
                            action('deliver', filenames=['集合.json'], report='交付。')))
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual((f.directory(store, gid) / '集合.json').read_bytes(), content.encode())
        validate_database(store.path)

    def test_row_reply_with_missing_source_duplicate_identifier_and_unrelated_turn(self):
        from assistant import issued_table as table
        from assistant.engine import Assistant
        name = '庫存.csv'
        body = '編號,件數\n007,2\n007,5\n070,9'
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename=name, content=body),
            action('deliver', filenames=[name], report='交付。')))
        chat = Assistant(self.store, ScriptedEngine('請提供首欄編號。', '來源待確認。', '收到。'))
        q = '請查剛才的庫存表，核對件數。'
        chat.ask(self.sid, q)
        def state(choice):
            return goal_context(self.store, self.sid, choice).get(table.CHAT)
        self.assertEqual(state('007那一列')['status'], 'select_row')
        self.assertEqual(state('070')['fields'], {'編號': '070', '件數': '9'})
        for text in ('換個話題', '假設是070呢？', '請翻譯「070那一列」'):
            self.assertIsNone(state(text))
        self.assertNotIn(table.CHAT, goal_context(self.store, self.store.new_session(), '070那一列'))
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_artifacts WHERE goal_id=?', (self.gid,))
        mid = chat.ask(self.sid, '070那一列')['id']
        stale = self.store.answer_context(mid)['autonomous_goals'][table.CHAT]
        self.assertEqual(stale['status'], 'original_unverified')
        self.assertNotIn('fields', stale)
        self.assertNotIn('sha256', stale)
        objective = '請依剛才的庫存表交付 盤點.json。'
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True, from_chat=True)
        ctx = a.get_goal(self.store, self.sid, gid)['conversation_context']
        with self.store.connect() as db:
            proof = table.original(db, self.sid, objective, ctx['messages'], ctx[table.KEY])
        self.assertEqual(table.evidence(self.store, self.sid, proof)['status'], 'original_unverified')
        chat.ask(self.sid, '換個話題。')
        self.assertIsNone(state('070那一列'))

    def test_duplicate_row_can_be_narrowed_by_an_exact_second_field(self):
        from assistant import issued_table as table
        from assistant.engine import Assistant, EngineError
        name = '報價.csv'
        body = '材料,規格,單價,交期\n牛皮紙,60 磅,17,5\n牛皮紙,80 磅,21,8\n色紙,80 磅,13,1'
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename=name, content=body),
            action('deliver', filenames=[name], report='交付。')))
        def fail():
            raise EngineError('回答中斷')
        chat = Assistant(self.store, ScriptedEngine('要查哪一列？', '有兩列同名。', '請再確認規格。', fail, '已核對。'))
        q = '請查剛才的報價表，核對單價和交期；訂量 12 份。'
        chat.ask(self.sid, q)
        self.assertNotIn(table.CHAT, goal_context(self.store, self.sid, '規格是 80 磅'))
        dup = chat.ask(self.sid, '牛皮紙那一列')['id']
        info = self.store.answer_context(dup)['autonomous_goals'][table.CHAT]
        self.assertEqual((info['row_status'], info['duplicate_row']), ('duplicate', '牛皮紙'))
        miss = chat.ask(self.sid, '規格為 80')['id']
        self.assertEqual(self.store.answer_context(miss)['autonomous_goals'][table.CHAT]['row_status'], 'attribute_not_unique')
        choice = '我要規格是 80 磅的牛皮紙。'
        with self.assertRaises(EngineError):
            chat.ask(self.sid, choice)
        mid = chat.retry(self.sid)['id']
        proof = self.store.answer_context(mid)['autonomous_goals'][table.CHAT]
        self.assertEqual(proof['fields'], {'材料': '牛皮紙', '規格': '80 磅', '單價': '21', '交期': '8'})
        self.assertEqual(proof['responding_to'], miss)
        obj = '請依剛才的報價表交付 訂購.json。'
        gid = a.create_goal(self.store, self.sid, obj, from_chat=True, file_delivery=True)
        ctx = a.get_goal(self.store, self.sid, gid)['conversation_context']
        with self.store.connect() as db:
            origin = table.original(db, self.sid, obj, ctx['messages'], ctx[table.KEY])
        self.assertEqual(table.evidence(self.store, self.sid, origin)['fields'], proof['fields'])
        validate_database(self.store.path)

    def test_table_resolution_requires_one_file_and_unique_named_row(self):
        from assistant import issued_table as table
        names = ['報價.csv', '報價表.csv']
        body = '材料,單價,備註\n棉紙,15,secret-one\n棉紙,25,secret-two'
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            *(action('write_artifact', filename=n, content=body) for n in names),
            action('deliver', report='完成。', filenames=names)))
        ambiguous = goal_context(self.store, self.sid, '請查剛才的報價表，棉紙的單價多少？')[table.CHAT]
        self.assertEqual((ambiguous['status'], ambiguous['candidates']), ('select_file', names))
        one = goal_context(self.store, self.sid, '請核對剛才的「報價.csv」，棉紙的單價是多少？')[table.CHAT]
        self.assertEqual(one['fields'], {})
        self.assertEqual(one['status'], 'file_only')
        self.assertNotIn('secret-', str(one))
        for instruction in ('翻譯：「請查剛才的報價表。」', '不要沿用剛才的「報價.csv」。',
                            '請查剛才的報價表與剛才的成本表'):
            self.assertIsNone(table.reference(instruction))

    def test_issued_transfer_reference_pins_goal_row_and_previous_report(self):
        from assistant import answer_runs, delivery_followup
        from assistant.engine import Assistant

        name = '調撥.csv'
        body = '品項,調撥數量,備註\n紙箱,3,private-note\n布袋,6,private-note'
        newer_goal = a.create_goal(self.store, self.sid, '另一張單', file_delivery=True)
        other_session = self.store.new_session()
        other_goal = a.create_goal(self.store, other_session, '另一次對話', file_delivery=True)

        def deliver(sid, gid, content):
            result = a.run_goal(self.store, sid, gid, ScriptedEngine(
                action('write_artifact', filename=name, content=content),
                action('deliver', report='單據完成。', filenames=[name])))
            self.assertEqual(result['status'], 'report_ready')

        deliver(self.sid, self.gid, body)
        deliver(other_session, other_goal, body.replace('紙箱,3', '紙箱,10'))
        first = '剛才的調撥單上紙箱要搬幾件？已確認搬了兩件。'
        chat = Assistant(self.store, ScriptedEngine('紙箱預計三件，確認已搬兩件。', '接續原單。', '午安。'))
        answer = chat.ask(self.sid, first)
        original = self.store.answer_context(answer['id'])['autonomous_goals'][delivery_followup.KEY]
        self.assertEqual(original['goal_id'], self.gid)
        self.assertEqual(original['planned_fields'], {'品項': '紙箱', '調撥數量': '3'})
        self.assertNotIn('private-note', str(original))
        context = chat.prepare_context(self.sid, first)
        deliver(self.sid, newer_goal, body.replace('紙箱,3', '紙箱,9'))
        with self.assertRaisesRegex(ValueError, '保存來源已變更'):
            answer_runs.begin(self.store, self.sid, 'a' * 32, first, context)
        target = f.directory(self.store, self.gid) / name
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        target.write_bytes(b'changed private contents')
        followup = '同一張單的同一品項又搬一件，請核對剩多少。'
        mid = chat.ask(self.sid, followup)['id']
        proof = self.store.answer_context(mid)['autonomous_goals'][delivery_followup.KEY]
        self.assertEqual((proof['goal_id'], proof['sha256'], proof['disk']), (self.gid, digest, 'changed'))
        self.assertEqual(proof['previous_answer_id'], answer['id'])
        self.assertEqual(proof['previous_user_report'], first)
        self.assertEqual(proof['planned_fields'], original['planned_fields'])
        self.assertIn(digest, delivery_followup.describe(proof))
        self.assertNotIn(delivery_followup.KEY, goal_context(self.store, other_session, followup))
        for example in ('請核對這句英文翻譯：「同一張單還剩多少？」',
                        '請查這句話的標點：「幫我核對剛才的調撥單，還剩幾箱？」'):
            self.assertNotIn(delivery_followup.KEY, goal_context(self.store, self.sid, example))
        different_item = goal_context(self.store, self.sid, '同一張單的布袋要搬幾件？')[delivery_followup.KEY]
        self.assertEqual(different_item['planned_fields']['調撥數量'], '6')
        self.assertNotIn('previous_user_report', different_item)
        unknown_item = goal_context(self.store, self.sid, '同一張單的木架要搬幾件？')[delivery_followup.KEY]
        self.assertEqual(unknown_item['status'], 'select_row')
        self.assertNotIn('previous_user_report', unknown_item)
        chat.ask(self.sid, '午安。')
        self.assertNotIn(delivery_followup.KEY, goal_context(self.store, self.sid, followup))
        self.assertEqual(goal_context(self.store, self.sid, first)[delivery_followup.KEY]['goal_id'], newer_goal)

    def test_transfer_handoff_rechecks_original_and_binds_writes_after_restore(self):
        from assistant import goal_conversation, goal_transfer_handoff as handoff
        from assistant.engine import Assistant
        filename = '調撥.csv'
        body = '品項,調撥數量,備註\n紙箱,5,私用欄\n木架,2,另一品項'
        def issue(gid, text):
            a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename=filename, content=text),
                action('deliver', report='完成。', filenames=[filename])))
        issue(self.gid, body)
        chat = Assistant(self.store, ScriptedEngine('紙箱計畫五件。', '更正為一件。', '晚安。'))
        chat.ask(self.sid, '請查剛才的調撥單，紙箱已搬兩件，還有幾件？')
        question = '這張單的紙箱實際只搬了一件，請核對剩多少。'
        mid = chat.ask(self.sid, question)['id']
        other = a.create_goal(self.store, self.sid, '後交付的同名表', file_delivery=True)
        issue(other, body.replace('紙箱,5', '紙箱,9'))
        objective = '請用同一張調撥單及最新回報製作 交班.csv，附原單指紋。'
        for request in ('請用另一件工作的資料。不要沿用原單。', '翻譯這句：「請用同一張調撥單」。'):
            unrelated = a.create_goal(self.store, self.sid, request, from_chat=True)
            self.assertNotIn(handoff.KEY, a.get_goal(self.store, self.sid, unrelated)['conversation_context'])
        gid = a.create_goal(self.store, self.sid, objective, from_chat=True, file_delivery=True)
        context = a.get_goal(self.store, self.sid, gid)['conversation_context']
        self.assertEqual(context[handoff.KEY]['answer_id'], mid)
        self.assertIn(str(mid), goal_conversation.describe(context))
        chat.ask(self.sid, '晚安。')
        unrelated = a.create_goal(self.store, self.sid, objective, from_chat=True)
        self.assertNotIn(handoff.KEY, a.get_goal(self.store, self.sid, unrelated)['conversation_context'])
        with self.store.connect() as db:
            proof = handoff.original(db, self.sid, objective, context['messages'], context[handoff.KEY])
        self.assertEqual(proof['user_report'], question)
        self.assertEqual(proof['goal_id'], self.gid)
        path = f.directory(self.store, self.gid) / filename
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        csv = '原單指紋,剩餘件數\n' + sha + ',4'
        worker = ScriptedEngine(action('write_artifact', filename='交班.csv', content=csv),
                                action('deliver', report='交班。', filenames=['交班.csv']))
        state = a.run_goal(self.store, self.sid, gid, worker, max_steps=1)
        self.assertEqual(state['steps'][-1]['observation'][handoff.MARK]['disk'], 'matches')
        path.write_bytes(b'new private contents')
        state = a.run_goal(self.store, self.sid, gid, worker, max_steps=1)
        self.assertEqual(state['steps'][-1]['action']['tool'], 'invalid')
        self.assertIn('目前的交付來源', state['steps'][-1]['observation']['error'])
        current = handoff.evidence(self.store, self.sid, proof)
        self.assertEqual(current['sheet']['disk'], 'changed')
        self.assertNotIn('私用欄', str(current))
        self.assertNotIn('new private contents', str(current))
        self.assertEqual(current['sheet']['planned_fields'], {'品項': '紙箱', '調撥數量': '5'})
        def check_rows(rows):
            handoff.check_action(objective, {'tool': 'write_artifact', 'args': {
                'filename': '交班.csv', 'content': '品項,原單指紋\n' + rows}}, [], current)
        check_rows(f'紙箱,{sha}\n合計,')
        with self.assertRaisesRegex(ValueError, '指紋欄'):
            check_rows('紙箱,' + '0' * 64 + '\n合計,')
        backup = self.root / '交班.paibackup'
        create_backup(self.store.path, backup)
        dest = self.root / 'restored'
        restore_backup(backup, dest)
        restored = Store(dest / 'assistant.sqlite3')
        self.assertEqual(handoff.evidence(restored, self.sid, proof)['sheet']['disk'], 'missing')
        updated = ScriptedEngine(action('write_artifact', filename='交班.csv', content=csv),
                                 action('deliver', report='已交班。', filenames=['交班.csv']))
        result = a.run_goal(restored, self.sid, gid, updated)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][-1]['observation'][handoff.MARK]['disk'], 'missing')
        self.assertEqual((f.directory(restored, gid) / '交班.csv').read_bytes(), csv.encode())
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, 'matches') "
                       "WHERE goal_id=? AND sequence=?", ('$.' + handoff.MARK + '.disk', gid, len(result['steps'])))
        with self.assertRaisesRegex(ValueError, '指紋與原回答不符'):
            validate_database(restored.path)

    def test_transfer_handoff_takes_only_bound_contiguous_followup_reports(self):
        from assistant import goal_transfer_handoff as handoff
        from assistant.engine import Assistant
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='移動.csv', content='調出場,調入場,移動箱數\n西場,東場,4'),
            action('deliver', report='已出單。', filenames=['移動.csv'])))
        chat = Assistant(self.store, ScriptedEngine('四箱。', '兩箱。', '一箱。', '知道了。'))
        first = chat.ask(self.sid, '剛才的移動單要搬幾箱？')
        update = '現場確認從西場到東場累計搬了兩箱，沒有其他進出。'
        correction = '更正，由西場至東場實際只搬了一箱。'
        chat.ask(self.sid, update)
        chat.ask(self.sid, correction)
        request = '請用同一張移動單和最新回報製作交班表。'
        def reference():
            gid = a.create_goal(self.store, self.sid, request, from_chat=True)
            return a.get_goal(self.store, self.sid, gid)['conversation_context']
        context = reference()
        ref = context[handoff.KEY]
        self.assertEqual(ref['answer_id'], first['id'])
        self.assertEqual(len(ref['report_edits']), 2)
        with self.store.connect() as db:
            proof = handoff.original(db, self.sid, request, context['messages'], ref)
        self.assertEqual(handoff.evidence(self.store, self.sid, proof)['later_user_reports'], [update, correction])
        chat.ask(self.sid, '現場確認從北場到南場累計搬了兩箱，沒有其他進出。')
        self.assertNotIn(handoff.KEY, reference())
        another = a.create_goal(self.store, self.sid, '同路線兩品項', file_delivery=True)
        a.run_goal(self.store, self.sid, another, ScriptedEngine(
            action('write_artifact', filename='移動.csv',
                   content='品項,調出場,調入場,移動箱數\n紙箱,西場,東場,4\n餐盒,西場,東場,8'),
            action('deliver', report='已出單。', filenames=['移動.csv'])))
        chat = Assistant(self.store, ScriptedEngine('紙箱四箱。', '收到回報。'))
        chat.ask(self.sid, '請核對剛才的移動單，紙箱有幾箱？')
        chat.ask(self.sid, update)
        self.assertNotIn(handoff.KEY, reference())

    def test_transfer_lookup_requires_one_issued_file_and_one_item(self):
        from assistant.delivery_followup import KEY
        body = '品項,調撥數量\n布袋,3\n布袋,4'
        names = ['調撥.csv', '調撥單.csv']
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            *(action('write_artifact', filename=n, content=body) for n in [*names, '草稿.csv']),
            action('deliver', report='交付兩張單。', filenames=names)))
        def check(request):
            return goal_context(self.store, self.sid, '請核對剛才的' + request)[KEY]
        self.assertEqual(check('調撥單')['candidates'], names)
        self.assertEqual(check('「調撥.csv」布袋')['status'], 'select_row')
        self.assertEqual(check('「草稿.csv」')['status'], 'not_in_latest')

    def test_transfer_retry_uses_issuance_order_and_rejects_a_newer_receipt(self):
        from assistant.delivery_followup import KEY
        from assistant.engine import Assistant, EngineError
        newer_goal = a.create_goal(self.store, self.sid, '後建立的工作', file_delivery=True)
        body = '品項,調撥數量\n布袋,3'
        def issue(gid):
            a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename='調撥.csv', content=body),
                action('deliver', report='完成。', filenames=['調撥.csv'])))
        def fail():
            raise EngineError('中斷')
        issue(newer_goal)
        chat = Assistant(self.store, ScriptedEngine(fail))
        query = '請查剛才的調撥單要搬幾件？'
        with self.assertRaises(EngineError):
            chat.ask(self.sid, query)
        issue(self.gid)
        self.assertEqual(goal_context(self.store, self.sid, query)[KEY]['goal_id'], self.gid)
        with self.assertRaisesRegex(ValueError, '單據已變更'):
            chat.retry(self.sid)

    def test_chat_checks_final_field_and_disk_separately_without_rebuilding(self):
        from assistant import answer_runs
        from assistant.engine import Assistant
        query = '「交付整理文件」最後交付的檔案寫了幾件？'
        def check():
            return goal_context(self.store, self.sid, query)['delivery_field']
        self.assertEqual(check()['status'], 'not_delivered')
        body = '{"count":12,"private":"unrequested"}'
        engine = ScriptedEngine(action('write_artifact', filename='box.json', content=body),
                                action('deliver', report='交付。', filenames=['box.json']))
        a.run_goal(self.store, self.sid, self.gid, engine, max_steps=1)
        self.assertEqual(check()['status'], 'not_delivered')
        a.run_goal(self.store, self.sid, self.gid, engine)
        context = Assistant(self.store, None).prepare_context(self.sid, query)
        proof = context['autonomous_goals']['delivery_field']
        self.assertEqual((proof['status'], proof['value'], proof['disk']), ('verified', 12, 'matches'))
        self.assertNotIn('unrequested', json.dumps(context['autonomous_goals']))
        self.assertNotIn('delivery_field', goal_context(self.store, self.store.new_session(), query))
        target = f.directory(self.store, self.gid) / 'box.json'
        target.rename(target.with_suffix('.bak'))
        self.assertEqual(check()['disk'], 'missing')
        self.assertFalse(target.exists())
        target.write_bytes(b'{"count":99}')
        self.assertEqual((check()['disk'], check()['value']), ('changed', 12))
        with self.assertRaisesRegex(ValueError, '保存來源已變更'):
            answer_runs.begin(self.store, self.sid, 'b' * 32, query, context)
        self.assertEqual(target.read_bytes(), b'{"count":99}')
        with self.store.connect() as db:
            db.execute("UPDATE autonomous_artifacts SET content=? WHERE goal_id=?", ('{"count":99}', self.gid))
        self.assertEqual(check()['status'], 'unverified')

    def test_chat_requires_one_delivered_file_and_one_matching_key(self):
        query = '查一下「交付整理文件」最後交付的檔案裡，件數是多少？'
        engine = ScriptedEngine(action('write_artifact', filename='box.json', content='{"count":11,"件數":12}'),
                                action('write_artifact', filename='note.txt', content='私人備註'),
                                action('deliver', report='完成。', filenames=['box.json','note.txt']))
        a.run_goal(self.store, self.sid, self.gid, engine)
        def check(text):
            return goal_context(self.store, self.sid, text)['delivery_field']
        self.assertEqual(check(query)['status'], 'select_file')
        named = query.replace('檔案裡', '「box.json」裡')
        self.assertEqual(check(named)['status'], 'field_unverified')
        self.assertEqual(check(named.replace('件數是多少', '「count」是多少'))['value'], 11)
        self.assertEqual(check(named.replace('box.json', 'other.json'))['status'], 'not_in_delivery')
        self.assertEqual(check(named.replace('box.json', 'note.txt'))['status'], 'field_unverified')

    def test_csv_lookup_requires_a_unique_row_and_preserves_literal_cell(self):
        body = '館別,數量,備註\n海館,009,PRIVATE\n山館,17,PRIVATE\n山館,18,PRIVATE'
        engine = ScriptedEngine(action('write_artifact', filename='班表.csv', content=body),
                                action('deliver', report='交付班表。', filenames=['班表.csv']))
        a.run_goal(self.store, self.sid, self.gid, engine)
        query = '「交付整理文件」最後交付的檔案裡，「數量」是多少？'
        def field(text):
            return goal_context(self.store, self.sid, text)['delivery_field']
        self.assertEqual(field(query)['status'], 'select_row')
        named = query.replace('「數量」', '「海館」那列的「數量」')
        proof = field(named)
        self.assertEqual((proof['row'], proof['value'], proof['disk']), ('海館', '009', 'matches'))
        self.assertNotIn('PRIVATE', json.dumps(proof))
        for label in ('山館', '河館'):
            self.assertEqual(field(named.replace('海館', label))['status'], 'field_unverified')

    def test_chat_short_file_then_row_rechecks_the_original_work(self):
        from assistant.engine import Assistant
        engine = ScriptedEngine(action('write_artifact', filename='book.csv', content='站別,批號\n西站,008\n東站,021'),
                                action('write_artifact', filename='note.txt', content='另一檔'),
                                action('deliver', report='完成。', filenames=['book.csv', 'note.txt']))
        a.run_goal(self.store, self.sid, self.gid, engine)
        chat = Assistant(self.store, ScriptedEngine('請指定哪個檔案？book.csv 或 note.txt？', '哪個站別？', '008'))
        chat.ask(self.sid, '「交付整理文件」最後交付的檔案裡，「批號」是什麼？')
        self.assertNotIn('delivery_field', goal_context(self.store, self.sid, 'private.json'))
        answer = chat.ask(self.sid, 'book.csv')
        place = self.store.answer_context(answer['id'])['autonomous_goals']
        self.assertEqual(place['delivery_field']['row_key'], '站別')
        self.assertNotIn('delivery_field', goal_context(self.store, self.sid, '謝謝'))
        self.assertNotIn('delivery_field', goal_context(self.store, self.store.new_session(), '西站。'))
        answer = chat.ask(self.sid, '西站。')
        final = self.store.answer_context(answer['id'])['autonomous_goals']
        self.assertEqual((final['delivery_field']['value'], final['delivery_field']['name']), ('008', 'book.csv'))
        self.assertNotIn('delivery_field', goal_context(self.store, self.sid, '東站。'))

    def test_compare_delivery_versions_by_row_and_column_with_missing_copy(self):
        from assistant import answer_runs
        from assistant.delivery_comparison import describe
        from assistant.engine import Assistant
        files = [('a.csv','地點,號碼,金額,註\n南門,009,12,私人詞\n東門,004,6,甲\n東門,001,5,甲\n北門,007,8,甲'),
                 ('b.csv','地點,金額,號碼,註\n西門,5,003,乙\n南門,12,010,改過\n東門,6,001,乙')]
        actions = [action('write_artifact', filename=name, content=content) for name, content in files]
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            *actions, action('deliver', report='交付兩版。', filenames=['a.csv','b.csv'])))
        prefix = '比較「交付整理文件」最後交付的「a.csv」和「b.csv」，'
        query = prefix + '「南門」那列的「號碼」與「金額」有哪些變動？'
        def compared(request):
            return goal_context(self.store, self.sid, request)['delivery_comparison']
        prepared = Assistant(self.store, None).prepare_context(self.sid, query)
        backup = create_backup(self.store.path, self.root / 'versions.paibackup')
        restore_backup(backup['path'], self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        rc = goal_context(restored, self.sid, query)['delivery_comparison']
        self.assertEqual([f['disk'] for f in rc['files']], ['missing', 'missing'])
        target = f.directory(self.store, self.gid) / 'b.csv'
        target.rename(target.with_suffix('.keep'))
        check = compared(query)
        self.assertEqual(check['fields'], [{'field':'號碼', 'status':'changed','left':'009','right':'010'},
                                          {'field':'金額', 'status':'same','left':'12','right':'12'}])
        self.assertEqual([item['disk'] for item in check['files']], ['matches', 'missing'])
        self.assertFalse(target.exists())
        self.assertNotIn('私人詞', describe(check))
        with self.assertRaisesRegex(ValueError, '保存來源已變更'):
            answer_runs.begin(self.store, self.sid, 'd' * 32, query, prepared)
        self.assertNotIn('delivery_comparison', goal_context(self.store, self.store.new_session(), query))
        whole = compared(prefix + '有哪些欄位變動？')
        rows = {r['row']: r for r in whole['rows']}
        self.assertEqual([rows[k]['status'] for k in ('東門','西門','北門')], ['row_ambiguous','only_second','only_first'])
        self.assertEqual(rows['南門']['fields'], [{'field':'號碼','status':'changed'},
                                                 {'field':'金額','status':'same'}, {'field':'註','status':'changed'}])
        self.assertNotIn('私人詞', json.dumps(whole,ensure_ascii=False))
        absent = compared(query.replace('南門','北門'))
        self.assertEqual(absent['files'][1]['status'], 'row_missing')
        self.assertTrue(all(c['status']=='unknown' and 'right' not in c for c in absent['fields']))

    def test_cross_work_comparison_preserves_file_ownership_order_and_other_sessions(self):
        from assistant import answer_runs
        from assistant.delivery_comparison import describe
        from assistant.engine import Assistant, EngineError
        left = a.create_goal(self.store, self.sid, '櫃台：早班', file_delivery=True)
        right = a.create_goal(self.store, self.sid, '櫃台：晚班', file_delivery=True)
        for gid, value in ((left, '005'), (right, '021')):
            engine = ScriptedEngine(action('write_artifact', filename='box.csv', content='館別,箱號\n海館,' + value),
                                    action('deliver', report='完成。', filenames=['box.csv']))
            a.run_goal(self.store, self.sid, gid, engine)
        query = '比較「櫃台：早班」與「櫃台：晚班」各自交付的「box.csv」，「海館」那列的「箱號」有哪些變動？'
        def compare(text):
            return goal_context(self.store, self.sid, text)['delivery_comparison']
        proof = compare(query)
        self.assertEqual([f['goal_id'] for f in proof['files']], [left, right])
        self.assertEqual([(f['name'], f['disk']) for f in proof['files']], [('box.csv','matches')]*2)
        self.assertEqual(proof['fields'], [{'field':'箱號','left':'005','right':'021','status':'changed'}])
        self.assertTrue(all(f['work'] in describe(proof) and f['sha256'] in describe(proof) for f in proof['files']))
        reverse = '比較「櫃台：晚班」交付的「box.csv」和「櫃台：早班」交付的「box.csv」，「海館」那列的「箱號」有哪些變動？'
        target = f.directory(self.store, right) / 'box.csv'
        target.write_text('館別,箱號\n海館,PRIVATE', encoding='utf-8')
        second = compare(reverse)
        self.assertEqual([s['disk'] for s in second['files']], ['changed', 'matches'])
        self.assertEqual(second['fields'][0]['left'], '021')
        self.assertNotIn('PRIVATE', json.dumps(second))
        a.create_goal(self.store, self.store.new_session(), '櫃台：假日', file_delivery=True)
        missing = compare(query.replace('櫃台：晚班', '櫃台：假日'))
        self.assertEqual(missing['files'][1]['status'], 'work_missing')
        self.assertEqual(missing['fields'], [{'field':'箱號','left':'005','status':'unknown'}])
        same = compare(query.replace('櫃台：早班', right))
        self.assertEqual([s['status'] for s in same['files']], ['same_work']*2)
        class Fail:
            def answer(self, prompt, cancel=None):
                raise EngineError('測試中斷')
        app = Assistant(self.store, Fail())
        prepared = app.prepare_context(self.sid, query)
        with self.assertRaises(EngineError):
            app.ask(self.sid, query)
        duplicate = a.create_goal(self.store, self.sid, '櫃台：晚班', file_delivery=True)
        ambiguous = compare(query)
        self.assertEqual(ambiguous['files'][1]['status'], 'work_ambiguous')
        self.assertEqual({s['goal_id'] for s in ambiguous['files'][1]['candidates']}, {right, duplicate})
        self.assertNotIn('right', ambiguous['fields'][0])
        with self.assertRaisesRegex(ValueError, '保存來源已變更'):
            answer_runs.begin(self.store, self.sid, 'e'*32, query, prepared)
        with self.assertRaisesRegex(ValueError, '來源工作已變更'):
            app.retry(self.sid)
        selected = compare(query.replace('櫃台：晚班', right))
        self.assertEqual(selected['fields'], proof['fields'])
        self.assertEqual(selected['files'][1]['title'], '櫃台：晚班')
        self.assertIn('「櫃台：晚班」', describe(selected))
        self.assertIn(right, describe(selected))

        # The answer may display a different order from the database.
        shown = f'請選擇晚班工作。\n1. 晚班（{right}）\n2. 晚班（{duplicate}）'
        first = Assistant(self.store, ScriptedEngine(shown)).ask(self.sid, query)
        for reply in ('第一個', '1', right):
            chosen = compare(reply)
            self.assertEqual(chosen['fields'], proof['fields'])
            self.assertEqual(chosen['selection'], {'answer_id': first['id'], 'goal_id': right, 'side': 1})
            self.assertEqual(chosen['files'][1]['disk'], 'changed')
        self.assertEqual(compare('第二個')['files'][1]['goal_id'], duplicate)
        for invalid in (left, '第三個', '如果我選第一個呢？'):
            self.assertNotIn('delivery_comparison', goal_context(self.store, self.sid, invalid))
        a.create_goal(self.store, self.sid, '櫃台：晚班', file_delivery=True)
        self.assertEqual(compare(right)['status'], 'selection_stale')
        self.assertIn(query, describe(compare(right)))
        self.assertEqual(compare('第一個')['files'], [])

    def test_spoken_comparison_binds_abbreviations_and_projects_only_recorded_reasons(self):
        from assistant.engine import Assistant
        query = '海口跟石橋那兩張驗票表，末班那列的搭乘數為什麼不同？'
        def deliver(title, value, note, extra=False):
            gid = a.create_goal(self.store, self.sid, title, file_delivery=True)
            names = ['驗票表.csv']
            steps = [action('write_artifact', filename=names[0], content=
                            f'車次,搭乘數,搭乘數更正原因,其他原因\n末班,{value},{note},未提問的備註')]
            if extra:
                names.append('驗票表.md')
                steps.append(action('write_artifact', filename=names[1], content='另一份文件'))
            steps.append(action('deliver', report='完成。', filenames=names))
            a.run_goal(self.store, self.sid, gid, ScriptedEngine(*steps))
            return gid

        left = deliver('海口站清點', '031', '')
        right = deliver('石橋站清點', '027', '重複過閘四人')
        def compare(text):
            return goal_context(self.store, self.sid, text)['delivery_comparison']
        proof = compare(query)
        self.assertEqual([f['goal_id'] for f in proof['files']], [left, right])
        self.assertTrue(all(f['name'] == '驗票表.csv' and f['requested_stem'] == '驗票表' for f in proof['files']))
        self.assertEqual(proof['fields'], [{'field':'搭乘數','left':'031','right':'027','status':'changed'}])
        self.assertEqual(proof['recorded_reasons'], [{}, {'搭乘數更正原因':'重複過閘四人'}])
        self.assertNotIn('未提問的備註', json.dumps(proof, ensure_ascii=False))
        self.assertNotIn('recorded_reasons', compare(query.replace('為什麼不同', '差多少')))
        a.create_goal(self.store, self.store.new_session(), '海口外站')
        self.assertEqual(compare(query), proof)
        other = deliver('海口', '019', '', extra=True)
        choices = compare(query)
        self.assertEqual({c['goal_id'] for c in choices['files'][0]['candidates']}, {other, left})
        self.assertNotIn('left', choices['fields'][0])
        Assistant(self.store, ScriptedEngine(f'1. 海口站清點（{left}）\n2. 海口（{other}）')).ask(self.sid, query)
        self.assertEqual(compare('第一個')['fields'], proof['fields'])
        unresolved = compare('第二個')
        self.assertEqual(unresolved['files'][0]['status'], 'select_file')
        self.assertEqual(set(unresolved['files'][0]['names']), {'驗票表.csv', '驗票表.md'})
        self.assertNotIn('left', unresolved['fields'][0])
        self.assertEqual(unresolved['fields'][0]['right'], '027')

    def test_chat_delivery_handoff_rechecks_pinned_sources_and_written_csv(self):
        from assistant import goal_delivery_handoff as handoff
        from assistant.engine import Assistant
        ids, hashes = [], []
        for title, value in [('東館盤查', '14'), ('西館盤查', '11')]:
            gid = a.create_goal(self.store, self.sid, title, file_delivery=True)
            body = '品項,份數\n紅箱,' + value
            a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename='點交.csv', content=body),
                action('deliver', report='完成。', filenames=['點交.csv'])))
            ids.append(gid)
            hashes.append(hashlib.sha256(body.encode()).hexdigest())
        chat = Assistant(self.store, ScriptedEngine('兩館相差三份。', '收到。'))
        answer = chat.ask(self.sid, '東館和西館那兩份點交，紅箱的份數怎麼不一樣？')
        request = '把剛才兩館紅箱的份數比較整理成差額.csv。最後兩欄放西館、東館各自的 SHA-256。'
        def new(text, *, carry=True):
            return a.create_goal(self.store, self.sid, text, file_delivery=True, from_chat=carry)
        def binding(gid):
            return (a.get_goal(self.store, self.sid, gid)['conversation_context'] or {}).get(handoff.KEY)
        self.assertIsNone(binding(new(request, carry=False)))
        self.assertIsNone(binding(new(request.replace('紅箱', '藍箱'))))
        self.assertIsNone(binding(new('換個話題，另外整理成差額.csv。')))
        self.assertIsNone(binding(new(request + '不要帶入剛才的比較。')))
        gid = new(request)
        updated = new(request)
        self.assertEqual(binding(gid)['answer_id'], answer['id'])
        chat.ask(self.sid, '謝謝。')
        self.assertIsNone(binding(new(request)))
        write = lambda content: action('write_artifact', filename='差額.csv', content=content)
        deliver = action('deliver', filenames=['差額.csv'], report='完成。')
        header = '品項,差額,西館指紋,東館指紋\n紅箱,3,'
        wrong = header + ','.join(hashes)
        correct = header + ','.join(reversed(hashes))
        update = goal_guidance.snapshot(self.store, self.sid, updated)
        goal_guidance.save(self.store, self.sid, updated, '最後兩欄改為東館、西館各自的 SHA-256。',
                           expected_fingerprint=update['fingerprint'])
        revised_csv = wrong.replace('西館指紋,東館指紋', '東館指紋,西館指紋')
        revised = a.run_goal(self.store, self.sid, updated, ScriptedEngine(write(revised_csv), deliver))
        self.assertEqual(revised['status'], 'report_ready')
        state = a.run_goal(self.store, self.sid, gid, ScriptedEngine(write(wrong), write(correct)), max_steps=2)
        self.assertEqual([s['action']['tool'] for s in state['steps']], ['invalid', 'write_artifact'])
        # A disk change during inference invalidates this attempt and then the old write.
        def change():
            (f.directory(self.store, ids[1])/'點交.csv').write_text('其他內容', encoding='utf-8')
            return deliver
        state = a.run_goal(self.store, self.sid, gid, ScriptedEngine(change, deliver), max_steps=2)
        self.assertEqual([s['action']['tool'] for s in state['steps'][-2:]], ['invalid', 'invalid'])
        state = a.run_goal(self.store, self.sid, gid, ScriptedEngine(write(correct), deliver))
        self.assertEqual(state['status'], 'report_ready')
        mark = state['steps'][-1]['observation'][handoff.MARK]
        self.assertEqual(mark['disks'], ['matches', 'changed'])
        copied = self.root/'copy'
        saved = self.root/'saved.paibackup'
        create_backup(self.store.path, saved)
        restore_backup(saved, copied)
        restored = Store(copied/'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid)['steps'][-1]['observation'][handoff.MARK], mark)
        with restored.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, 'missing') "
                       "WHERE goal_id=? AND sequence=?", ('$.'+handoff.MARK+'.disks[0]', gid, len(state['steps'])))
        with self.assertRaises(ValueError):
            validate_database(restored.path)
        original = self.store.answer_context(answer['id'])['autonomous_goals']['delivery_comparison']
        verified = handoff.evidence(self.store, self.sid, original)
        with self.assertRaisesRegex(ValueError, '來源名稱'):
            handoff.check_action(request, {'tool':'write_artifact','args':{
                'filename':'差額.csv', 'content':correct.replace('西館指紋,東館指紋', '東館指紋,西館指紋')}}, [], verified)
        altered = json.loads(json.dumps(original))
        altered['fields'][0]['left'] = '80'
        self.assertNotIn('left', handoff.evidence(self.store, self.sid, altered)['fields'][0])
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_artifacts WHERE goal_id=?', (ids[1],))
        partial = handoff.evidence(self.store, self.sid, original)
        self.assertEqual(partial['fields'], [{'field':'份數','left':'14','status':'unknown'}])
        self.assertEqual(partial['files'][1]['status'], 'original_unverified')
        self.assertNotIn(hashes[1], json.dumps(partial))

    def test_chat_format_changes_keep_the_verified_comparison_and_only_user_directions(self):
        from assistant import goal_delivery_handoff as handoff, goal_conversation
        from assistant.engine import Assistant
        ids = []
        for title, n in [('南館驗收', '7'), ('北館驗收', '3')]:
            gid = a.create_goal(self.store, self.sid, title, file_delivery=True)
            a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename='點收.csv', content='項目,數量\n紙杯,' + n),
                action('deliver', filenames=['點收.csv'], report='完成。')))
            ids.append(gid)
        chat = Assistant(self.store, ScriptedEngine('兩館各有紀錄。', '寫成來源不明。', '先列南館。', '收到。'))
        compare = chat.ask(self.sid, '南館和北館那兩份點收，紙杯的數量怎麼不一樣？')
        first = chat.ask(self.sid, '原因不明時填「待確認」。')
        second = chat.ask(self.sid, '交接表的順序改一下：北館放在南館前面。')
        objective = '把剛才的比較依我更正的順序整理成差異.csv。'
        def carry():
            return a.create_goal(self.store, self.sid, objective, file_delivery=True, from_chat=True)
        gid = carry()
        saved = a.get_goal(self.store, self.sid, gid)['conversation_context']
        ref = saved[handoff.KEY]
        self.assertEqual(ref['answer_id'], compare['id'])
        edits = ref['format_edits']
        self.assertEqual([e['answer_id'] for e in edits], [first['id'], second['id']])
        self.assertEqual(edits[0]['unknown_reason'], '待確認')
        self.assertEqual(edits[1]['work_order'], ids[::-1])
        self.assertIn(f"#{edits[0]['user_id']}", goal_conversation.describe(saved))
        with self.store.connect() as db:
            proof = handoff.original(db, self.sid, objective, saved['messages'], ref)
            for request, expected in [('紙杯照剛才那兩張點收算，只交付移動單。', True),
                                      ('紙杯照剛才那兩張庫存表算。', False),
                                      ('水壺照剛才那兩張點收算。', False),
                                      ('假設紙杯照剛才那兩張點收算。', False),
                                      ('範例：「紙杯照剛才那兩張點收算」。', False)]:
                self.assertEqual(handoff._requested(request, proof), expected)
            self.assertEqual(handoff._format_edit('北館放前面，原因不明填待確認。', proof['files']),
                             {'work_order': ids[::-1], 'unknown_reason':'待確認'})
            for text in ('換個話題。先列北館，再列南館。', '北館放在南館前面；不要再用原表。',
                         '例如「北館放在南館前面」。', '北館放在南館前面？', '外館放在南館前面。'):
                self.assertIsNone(handoff._format_edit(text, proof['files']))
            tampered = json.loads(json.dumps(ref))
            tampered['format_edits'][0]['unknown_reason'] = '已證實'
            with self.assertRaises(ValueError):
                handoff.original(db, self.sid, objective, saved['messages'], tampered)
        chat.ask(self.sid, '先不要沿用這兩份來源。')
        self.assertNotIn(handoff.KEY, a.get_goal(self.store, self.sid, carry())['conversation_context'])
        self.assertEqual(a.get_goal(self.store, self.sid, gid)['conversation_context'][handoff.KEY], ref)
        archive = self.root/'format.paibackup'
        create_backup(self.store.path, archive)
        restore_backup(archive, self.root/'format')
        restored = Store(self.root/'format'/'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid)['conversation_context'][handoff.KEY], ref)

    def test_compare_json_missing_key_is_distinct_from_null_and_boolean(self):
        body = [('first.json','{"代碼":true,"舊欄":null}'),('second.json','{"代碼":1,"新欄":null}')]
        actions = [action('write_artifact', filename=k,content=v) for k,v in body]
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            *actions, action('deliver', report='完成。', filenames=[k for k,_ in body])))
        query = '比對「交付整理文件」交付的「first.json」與「second.json」，「代碼」、「舊欄」與「新欄」有什麼差異？'
        proof = goal_context(self.store, self.sid, query)['delivery_comparison']
        self.assertEqual([field['status'] for field in proof['fields']], ['changed','removed','added'])
        self.assertNotIn('left', proof['fields'][2])
        self.assertIsNone(proof['fields'][2]['right'])

    def test_csv_goal_delivers_and_rebuilds_the_exact_table_bytes(self):
        gid = a.create_goal(self.store, self.sid, '請交付「明細.CSV」。', file_delivery=True)
        body = '\ufeff名稱,數量,備註\r\n"晚場,東門",-3,"引號""保留""\r\n下一行"\r\n早場,0,\r\n'
        engine = ScriptedEngine(action('write_artifact', filename='明細.CSV', content=body),
                                action('deliver', report='明細已交付。', filenames=['明細.CSV']))
        state = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(state['status'], 'report_ready')
        payload = json.loads(engine.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        self.assertEqual(payload['artifact_filename_requirement']['filename'], '明細.CSV')
        receipt = state['steps'][-1]['observation']['artifacts'][0]
        actual = (f.directory(self.store, gid) / '明細.CSV').read_bytes()
        self.assertEqual(actual, body.encode('utf-8'))
        self.assertEqual(receipt['sha256'], hashlib.sha256(actual).hexdigest())
        self.assertEqual(receipt['size_bytes'], len(actual))

        backup = create_backup(self.store.path)
        restore_backup(backup['path'], self.root / 'csv-restore')
        restored = Store(self.root / 'csv-restore' / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), state)
        f.rebuild(restored, self.sid, gid)
        self.assertEqual((f.directory(restored, gid) / '明細.CSV').read_bytes(), actual)

    def test_late_artifact_correction_asks_for_a_replacement_and_keeps_old_bytes(self):
        gid = a.create_goal(self.store, self.sid, '請交付「配發.csv」。', file_delivery=True)
        before = '欄位,份數\n藍班,7\n'
        after = '欄位,份數\n藍班,9\n'
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='配發.csv', content=before)), max_steps=1)
        guidance = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '正式更正藍班份數為9。請保留已寫檔案，只交付符合更正的版本。',
                           expected_fingerprint=guidance['fingerprint'])
        engine = ScriptedEngine(action('deliver', report='已交付', filenames=['配發.csv']))
        waiting = a.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual(engine.prompts, [])
        self.assertIn('配發-final.csv', waiting['question'])
        proof = waiting['steps'][-1]['observation'][goal_artifact_revision.MARK]
        self.assertEqual((proof['draft']['citation'], proof['draft']['write_step']), ('[更正#1]', 1))

        saved = create_backup(self.store.path)
        restore_backup(saved['path'], self.root / 'late-csv')
        copy = Store(self.root / 'late-csv' / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), waiting)
        f.rebuild(copy, self.sid, gid)
        reviewed = goal_replies.snapshot(copy, self.sid, gid)
        for invalid in ('配發.csv', '新檔.txt', '大概可以。'):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, '定稿檔名'):
                goal_replies.save(copy, self.sid, gid, invalid, expected_fingerprint=reviewed['fingerprint'])
        goal_replies.save(copy, self.sid, gid, '可以，請用 配發-final.csv。',
                          expected_fingerprint=reviewed['fingerprint'])
        replay = ScriptedEngine(action('deliver', report='先交舊的', filenames=['配發.csv']),
                                action('write_artifact', filename='配發-final.csv', content=before),
                                action('write_artifact', filename='配發-final.csv', content=after),
                                action('deliver', report='新版已交付', filenames=['配發-final.csv']))
        finished = a.run_goal(copy, self.sid, gid, replay, max_steps=4)
        self.assertEqual(finished['status'], 'report_ready')
        self.assertEqual(finished['artifact_revision_filename']['filename'], '配發-final.csv')
        self.assertEqual([step['action']['tool'] for step in finished['steps'][-4:]],
                         ['invalid', 'invalid', 'write_artifact', 'deliver'])
        self.assertEqual((f.directory(copy, gid) / '配發.csv').read_bytes(), before.encode())
        self.assertEqual((f.directory(copy, gid) / '配發-final.csv').read_bytes(), after.encode())
        validate_database(copy.path)

        with copy.connect() as db:
            changed = dict(waiting['steps'][-1]['observation'])
            changed[goal_artifact_revision.MARK]['draft']['source_sha256'] = '0' * 64
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=2',
                       (json.dumps(changed, ensure_ascii=False), gid))
        with self.assertRaisesRegex(ValueError, '改版檔名問題'):
            validate_database(copy.path)

    def test_explicitly_superseded_file_does_not_block_another_current_file(self):
        engine = ScriptedEngine(action('write_artifact', filename='draft.txt', content='早期結果'),
                                action('write_artifact', filename='current.txt', content='獨立成果'))
        a.run_goal(self.store, self.sid, self.gid, engine, max_steps=2)
        source = goal_guidance.snapshot(self.store, self.sid, self.gid)
        goal_guidance.save(self.store, self.sid, self.gid, '舊檔「draft.txt」不可交付。只能更新受影響的分項。',
                           expected_fingerprint=source['fingerprint'])
        engine = ScriptedEngine(action('deliver', report='含舊檔', filenames=['current.txt', 'draft.txt']),
                                action('deliver', report='只交仍適用的成果', filenames=['current.txt']))
        state = a.run_goal(self.store, self.sid, self.gid, engine, max_steps=2)
        self.assertEqual(state['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in state['steps'][-2:]], ['invalid', 'deliver'])
        self.assertEqual([row['name'] for row in state['steps'][-1]['observation']['artifacts']], ['current.txt'])
        self.assertEqual((f.directory(self.store, self.gid) / 'draft.txt').read_text(encoding='utf-8'), '早期結果')

    def test_field_revision_matches_csv_cell_and_verified_cited_line(self):
        source = self.root / 'weights.txt'
        source.write_text('活動核定\n東架｜4 件｜每件 3 公斤\n西架｜4 件｜每件 3 公斤\n', encoding='utf-8')
        doc = self.store.attach_document(self.sid, source)
        gid = a.create_goal(self.store, self.sid, '交付兩個獨立清單。', file_delivery=True)
        header = '設備,件數,每件公斤,合計公斤,來源\n'
        east = header + f'東架,4,3,12,[D{doc}:L2]\n'
        west = header + f'西架,4,3,12,[D{doc}:L3]\n'
        different_field = '設備,件數,合計公斤,來源\n' + f'東架,4,3,[D{doc}:L2]\n'
        engine = ScriptedEngine(action('read', document_id=doc, start_line=2, end_line=3),
                                action('write_artifact', filename='east.csv', content=east),
                                action('write_artifact', filename='west.csv', content=west),
                                action('write_artifact', filename='unbound.csv', content=different_field))
        initial = a.run_goal(self.store, self.sid, gid, engine, max_steps=4)
        notes = (
            '舉例用「正式更正『西架』的『每件重量』為4公斤」。',
            '正式更正「西架」的「每件重量」為4公斤，如果車已到。',
            '正式更正「東架」的「每件重量」為 4000 公克，件數不變。',
        )
        for note in notes:
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=view['fingerprint'])
        fixed = ScriptedEngine(
            action('deliver', filenames=['east.csv', 'west.csv'], report='舊批次'),
            action('write_artifact', filename='renamed.csv', content=east.replace('\n', '\r\n')),
            action('deliver', filenames=['west.csv', 'unbound.csv'], report='只交獨立成果'),
        )
        done = a.run_goal(self.store, self.sid, gid, fixed, max_steps=3)
        self.assertEqual([step['action']['tool'] for step in done['steps'][-3:]], ['invalid', 'invalid', 'deliver'])
        self.assertIn('未更新的已更正欄值', done['steps'][-2]['observation']['error'])
        payload = json.loads(fixed.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        draft, = payload['superseded_artifacts']
        self.assertEqual(draft['name'], 'east.csv')
        evidence, = draft['field_revisions']
        self.assertEqual((evidence['entity'], evidence['field'], evidence['value'], evidence['citation']),
                         ('東架', '每件重量', '4000', '[更正#3]'))
        self.assertEqual(evidence['previous_sources'][0]['citation'], f'[D{doc}:L2]')
        self.assertEqual(done['steps'][:len(initial['steps'])], initial['steps'])
        self.assertIn(goal_artifact_revision.DELIVERY_MARK, done['steps'][-1]['observation'])
        self.assertEqual((f.directory(self.store, gid) / 'east.csv').read_bytes(), east.encode())

        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'inferred')
        restored = Store(self.root / 'inferred' / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), done)
        f.rebuild(restored, self.sid, gid)
        self.assertEqual((f.directory(restored, gid) / 'west.csv').read_bytes(), west.encode())
        with restored.connect() as db:
            observation = done['steps'][-1]['observation'].copy()
            observation[goal_artifact_revision.DELIVERY_MARK]['superseded'][0]['field_revisions'][0]['entity'] = '西架'
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, len(done['steps'])))
        with self.assertRaisesRegex(ValueError, '更正後的交付核對'):
            validate_database(restored.path)

    def test_document_scoped_csv_correction_distinguishes_same_item_and_values(self):
        sources = []
        for label in ('展館正式版', '場務演練版'):
            document = self.root / (label + '.txt')
            document.write_text(f'{label}\n共用支架｜4 件｜每件 3 公斤\n', encoding='utf-8')
            sources.append(self.store.attach_document(self.sid, document))
        live, demo = (f'[D{did}:L2]' for did in sources)
        gid = a.create_goal(self.store, self.sid, '核對正式清單與演練清單，各交付一份 CSV。', file_delivery=True)
        columns = '設備,件數,每件公斤,合計公斤,來源\n'
        original = columns + f'共用支架,4,3,12,{live}\n'
        rehearsal = columns + f'共用支架,4,3,12,{demo}\n'
        saved = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            *(action('read', document_id=did, start_line=2, end_line=2) for did in sources),
            action('calculate', operation='product', values=['4', '3']),
            action('write_artifact', filename='正式.csv', content=original),
            action('write_artifact', filename='演練.csv', content=rehearsal)), max_steps=5)
        folder = f.directory(self.store, gid)
        mtime = (folder / '演練.csv').stat().st_mtime_ns
        note = f'正式更正 {live} 的「共用支架」的「每件重量」為 4 公斤。交付「正式新版.csv」及既有的「演練.csv」。'
        from assistant import web_goals
        from assistant.html_chat import ChatApp
        app = ChatApp(self.store, controlled=True)
        reviewed = web_goals.read(self.store, self.sid, gid)
        self.assertTrue(reviewed['can_correct_scoped_csv'])
        body = {'sid': self.sid, 'goal': gid, 'fingerprint': reviewed['fingerprint'], 'answer': note, 'scoped_csv': True}
        with self.assertRaisesRegex(ValueError, '找不到所指定品項'):
            app.dispatch('reply-goal', dict(body, answer=note.replace(live, '[D99:L2]')))
        app.dispatch('reply-goal', body)
        self.assertEqual(app.mode, 'off')
        corrected = columns + f'共用支架,4,4,16,{live} [更正#1]\n'
        stale_renamed = original.replace('\n', '\r\n')
        engine = ScriptedEngine(
            action('deliver', filenames=['正式.csv', '演練.csv'], report='舊值'),
            action('write_artifact', filename='改名.csv', content=stale_renamed),
            json.dumps({'tool': 'deliver', 'filenames': ['演練.csv'], 'report': '漏交正式版'}, ensure_ascii=False),
            action('write_artifact', filename='錯套.csv', content=corrected.replace(live, demo)),
            '```json\n' + action('write_artifact', filename='正式新版.csv', content=corrected) + '\n```',
            json.dumps({'tool': 'deliver', 'filenames': ['正式新版.csv', '演練.csv'], 'report': '正式版已更正，演練沿用。'},
                       ensure_ascii=False))
        done = a.run_goal(self.store, self.sid, gid, engine, max_steps=6)
        self.assertEqual([step['action']['tool'] for step in done['steps'][5:]], ['invalid'] * 4 + ['write_artifact', 'deliver'])
        self.assertEqual(done['steps'][:5], saved['steps'])
        self.assertEqual((folder / '正式.csv').read_text(encoding='utf-8'), original)
        self.assertEqual((folder / '演練.csv').stat().st_mtime_ns, mtime)
        self.assertEqual((folder / '正式新版.csv').read_bytes(), corrected.encode('utf-8'))
        proof = done['steps'][-1]['observation'][goal_artifact_revision.DELIVERY_MARK]
        record, = proof['superseded']
        self.assertEqual(record['name'], '正式.csv')
        self.assertEqual(record['field_revisions'][0]['scope_citation'], live)
        self.assertEqual(record['derived_revisions'][0]['value'], '16000')
        restore_backup(create_backup(self.store.path)['path'], self.root / 'document-scope-restored')
        copy = Store(self.root / 'document-scope-restored/assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid)['steps'], done['steps'])
        f.rebuild(copy, self.sid, gid)
        self.assertEqual((f.directory(copy, gid) / '演練.csv').read_bytes(), rehearsal.encode('utf-8'))
        with copy.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json,"
                       "'$.artifact_field_revision_check.superseded[0].field_revisions[0].scope_citation', ?) "
                       "WHERE goal_id=? AND sequence=11", (demo, gid))
        with self.assertRaisesRegex(ValueError, '更正後的交付核對'):
            validate_database(copy.path)

    def test_document_scoped_correction_replays_only_one_weight_group(self):
        docs = []
        for name in ('外場核定', '內場核定'):
            source = self.root / (name + '.txt')
            source.write_text(f'{name}\n舞台座｜2 件｜每件 3 公斤\n摺梯｜3 件｜每件 2 公斤\n', encoding='utf8')
            docs.append(self.store.attach_document(self.sid, source))
        out, indoor = docs
        active = [f'[D{out}:L2]', f'[D{out}:L3]']
        other = [f'[D{indoor}:L2]', f'[D{indoor}:L3]']
        gid = a.create_goal(self.store, self.sid, '分開算兩個場地的合載重量，各交付一份 CSV。', file_delivery=True)
        head = '設備,合計公斤,來源\n'
        draft, affected = '外場草稿.csv', '外場核定.csv'
        retained = '內場.csv'
        outside = head + f'合載,12,{" ".join(active)}\n'
        inside = head + f'合載,12,{" ".join(other)}\n'
        formula = {'operation': 'sum', 'values': [{'operation': 'product', 'values': ['2', '3']},
                                                  {'operation': 'product', 'values': ['3', '2']}]}
        original = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read_ranges', ranges=[{'document_id': did, 'start_line': 2, 'end_line': 3} for did in docs]),
            action('calculate_expression', expression=formula),
            action('write_artifact', filename=draft, content=outside),
            action('write_artifact', filename=retained, content=inside)), max_steps=4)
        correction = f'正式更正 {active[0]} 的「舞台座」的「每件重量」為 4 公斤。'
        goal_guidance.save(self.store, self.sid, gid, correction,
                           expected_fingerprint=goal_guidance.snapshot(self.store, self.sid, gid)['fingerprint'])
        new = head + f'合載,14,{" ".join(active)} [更正#1]\n'
        result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=[retained], report='少一份。'),
            action('write_artifact', filename=affected, content=new),
            action('deliver', filenames=[affected, retained], report='已交付兩份清單。')), max_steps=3)
        self.assertEqual([step['action']['tool'] for step in result['steps'][4:]], ['invalid', 'write_artifact', 'deliver'])
        self.assertEqual(result['steps'][:4], original['steps'])
        receipt = result['steps'][-1]['observation'][goal_artifact_revision.DELIVERY_MARK]
        record, = receipt['superseded']
        group, = record['aggregate_revisions']
        self.assertEqual((record['name'], group['value'], group['members'][1]['value']), (draft, '14000', '6000'))
        self.assertEqual(group['input_revisions'][0]['scope_citation'], active[0])
        validate_database(self.store.path)

    def test_weight_total_revision_replays_matching_product_and_keeps_equal_independent_total(self):
        source = self.root / 'lights.txt'
        source.write_text('裝車核定\n河岸燈架｜4 件｜每件 3 公斤\n丘上燈架｜4 件｜每件 3 公斤\n', encoding='utf-8')
        doc = self.store.attach_document(self.sid, source)
        gid = a.create_goal(self.store, self.sid, '分別提供兩種燈架的合計重量 CSV。', file_delivery=True)
        head = '設備,合計公斤,來源\n'
        river = head + f'河岸燈架,12,[D{doc}:L2]\n'
        hill = head + f'丘上燈架,12,[D{doc}:L3]\n'
        formula = {'operation': 'sum', 'values': [{'operation': 'product', 'values': ['4', '3']}] * 2}
        initial = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=doc, start_line=2, end_line=3),
            action('calculate_expression', expression=formula),
            action('write_artifact', filename='river.csv', content=river),
            action('write_artifact', filename='hill.csv', content=hill)), max_steps=4)

        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '正式更正「河岸燈架」的「每件重量」為 4 公斤，件數不變。',
                           expected_fingerprint=view['fingerprint'])
        output = head + f'河岸燈架,16,[D{doc}:L2] [更正#1]\n'
        replay = ScriptedEngine(action('deliver', filenames=['river.csv', 'hill.csv'], report='舊檔'),
                                action('write_artifact', filename='river-new.csv', content=river.replace(',12,', ',12.0,')),
                                action('write_artifact', filename='river-new.csv', content=output),
                                action('deliver', filenames=['river-new.csv', 'hill.csv'], report='現行清單'))
        result = a.run_goal(self.store, self.sid, gid, replay, max_steps=4)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in result['steps'][-4:]],
                         ['invalid', 'invalid', 'write_artifact', 'deliver'])
        self.assertEqual(result['steps'][:4], initial['steps'])
        receipt = result['steps'][-1]['observation'][goal_artifact_revision.DELIVERY_MARK]
        self.assertEqual(receipt['version'], 2)
        old, = receipt['superseded']
        proof, = old['derived_revisions']
        self.assertEqual(old['name'], 'river.csv')
        self.assertEqual((proof['entity'], proof['previous_value'], proof['value'], proof['value_unit']),
                         ('河岸燈架', '12000', '16000', '公克'))
        self.assertEqual((proof['previous_sources'][0]['citation'], proof['calculation']['step']), (f'[D{doc}:L2]', 2))
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'derived')
        restored = Store(self.root / 'derived' / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), result)
        f.rebuild(restored, self.sid, gid)
        folder = f.directory(restored, gid)
        for name, content in [('river.csv', river), ('river-new.csv', output), ('hill.csv', hill)]:
            self.assertEqual((folder / name).read_bytes(), content.encode())
        with restored.connect() as db:
            observation = result['steps'][-1]['observation'].copy()
            observation[goal_artifact_revision.DELIVERY_MARK]['superseded'][0]['derived_revisions'][0]['calculation']['path'] = '/values/1'
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, len(result['steps'])))
        with self.assertRaisesRegex(ValueError, '更正後的交付核對'):
            validate_database(restored.path)

    def test_weight_total_requires_saved_product_and_tracks_an_equal_total_after_two_changes(self):
        source = self.root / 'weights-total.txt'
        source.write_text('備材\n南門掛架｜4 件｜每件 3 公斤\n', encoding='utf-8')
        doc = self.store.attach_document(self.sid, source)
        gid = a.create_goal(self.store, self.sid, '整理南門掛架裝車重量。', file_delivery=True)
        head = '品項,合計公斤,來源\n'
        value = head + f'南門掛架,12,[D{doc}:L2]\n'
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=doc, start_line=2, end_line=2),
            action('calculate', operation='sum', values=['5', '7']),
            action('write_artifact', filename='unbound.csv', content=value),
            action('calculate', operation='product', values=['4', '3']),
            action('write_artifact', filename='computed.csv', content=value)), max_steps=5)
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid,
                           '正式更正「南門掛架」的「件數」為 8 件。正式更正「南門掛架」的「每件重量」為 1.5 公斤。',
                           expected_fingerprint=view['fingerprint'])
        revised = value.replace(f'[D{doc}:L2]', f'[D{doc}:L2] [更正#1]')
        engine = ScriptedEngine(action('write_artifact', filename='old-source.csv', content=value.replace(',12,', ',12.00,')),
                                action('write_artifact', filename='updated.csv', content=revised),
                                action('deliver', filenames=['updated.csv'], report='引用更正後的合計'))
        result = a.run_goal(self.store, self.sid, gid, engine, max_steps=3)
        self.assertEqual(result['status'], 'report_ready')
        payload = json.loads(engine.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        old, = payload['superseded_artifacts']
        self.assertEqual(old['name'], 'computed.csv')
        proof, = old['derived_revisions']
        self.assertEqual((proof['previous_value'], proof['value']), ('12000', '12000'))
        self.assertEqual([row['field'] for row in proof['input_revisions']], ['件數', '每件重量'])
        self.assertEqual(result['steps'][-3]['action']['tool'], 'invalid')
        self.assertEqual(proof['required_corrections'], ['[更正#1]'])

    def test_weight_group_matches_a_sum_subtree_and_preserves_independent_equal_total(self):
        source = self.root / 'loads.txt'
        source.write_text('載重\n白棚架｜4 件｜每件 3 公斤\n藍棚架｜4 件｜每件 3 公斤\n護欄｜6 件｜每件 4 公斤\n',
                          encoding='utf-8')
        doc = self.store.attach_document(self.sid, source)
        gid = a.create_goal(self.store, self.sid, '提供棚架合載及護欄獨立總重。', file_delivery=True)
        head = '項目,合計公斤,來源\n'
        old = head + f'棚架合載,24,[D{doc}:L2] [D{doc}:L3]\n'
        independent = head + f'護欄,24,[D{doc}:L4]\n'
        member = {'operation': 'product', 'values': ['4', '3']}
        group = {'operation': 'sum', 'values': [member, member]}
        tree = {'operation': 'sum', 'values': [group, {'operation': 'product', 'values': ['6', '4']}]}
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=doc, start_line=2, end_line=4),
            action('calculate_expression', expression=tree),
            action('write_artifact', filename='stage.csv', content=old),
            action('write_artifact', filename='barrier.csv', content=independent)), max_steps=4)
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '正式更正「藍棚架」的「每件重量」為 5 公斤，件數不變。',
                           expected_fingerprint=view['fingerprint'])
        updated = head + f'棚架合載,32,[D{doc}:L2] [D{doc}:L3] [更正#1]\n'
        engine = ScriptedEngine(
            action('deliver', filenames=['stage.csv', 'barrier.csv'], report='舊合計'),
            action('write_artifact', filename='stage-new.csv', content=updated.replace(f' [D{doc}:L3]', '')),
            action('write_artifact', filename='stage-new.csv', content=updated),
            action('deliver', filenames=['stage-new.csv', 'barrier.csv'], report='有效的合載和護欄'))
        result = a.run_goal(self.store, self.sid, gid, engine, max_steps=4)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][:4], before['steps'])
        self.assertEqual([step['action']['tool'] for step in result['steps'][4:]],
                         ['invalid', 'invalid', 'write_artifact', 'deliver'])
        receipt = result['steps'][-1]['observation'][goal_artifact_revision.DELIVERY_MARK]
        self.assertEqual(receipt['version'], 3)
        draft, = receipt['superseded']
        proof, = draft['aggregate_revisions']
        self.assertEqual((draft['name'], proof['entity'], proof['previous_value'], proof['value']),
                         ('stage.csv', '棚架合載', '24000', '32000'))
        self.assertEqual(proof['aggregation']['sum']['path'], '/values/0')
        self.assertEqual({row['path'] for row in proof['aggregation']['products']},
                         {'/values/0/values/0', '/values/0/values/1'})
        saved = create_backup(self.store.path)
        restore_backup(saved['path'], self.root / 'aggregate')
        copy = Store(self.root / 'aggregate' / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), result)
        paths = f.rebuild(copy, self.sid, gid)
        folder = Path(paths['directory'])
        self.assertEqual((folder / 'stage.csv').read_bytes(), old.encode())
        self.assertEqual((folder / 'stage-new.csv').read_bytes(), updated.encode())
        self.assertEqual((folder / 'barrier.csv').read_bytes(), independent.encode())
        with copy.connect() as db:
            observation = result['steps'][-1]['observation'].copy()
            observation[goal_artifact_revision.DELIVERY_MARK]['superseded'][0]['aggregate_revisions'][0][
                'aggregation']['products'][0]['path'] = '/values/1'
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, len(result['steps'])))
        with self.assertRaisesRegex(ValueError, '更正後的交付核對'):
            validate_database(copy.path)

    def test_weight_group_requires_each_saved_product_when_combining_prior_and_inline_results(self):
        source = self.root / 'paired-weights.txt'
        source.write_text('組合\n前架｜2 件｜每件 6 公斤\n後架｜4 件｜每件 3 公斤\n', encoding='utf-8')
        doc = self.store.attach_document(self.sid, source)
        for mode in ('mixed', 'separate', 'missing_product'):
            with self.subTest(mode=mode):
                gid = a.create_goal(self.store, self.sid, mode, file_delivery=True)
                recorded = [action('read', document_id=doc, start_line=2, end_line=3)]
                if mode != 'missing_product':
                    recorded.append(action('calculate', operation='product', values=['2', '6']))
                if mode == 'separate':
                    recorded.append(action('calculate', operation='product', values=['4', '3']))
                    recorded.append(action('calculate', operation='sum', values=['12', '12']))
                else:
                    recorded.append(action('calculate_expression', expression={
                        'operation': 'sum', 'values': ['12', {'operation': 'product', 'values': ['4', '3']}] }))
                recorded.append(action('write_artifact', filename='group.csv', content=
                                       f'項目,合計公斤,來源\n組合,24,[D{doc}:L2] [D{doc}:L3]\n'))
                a.run_goal(self.store, self.sid, gid, ScriptedEngine(*recorded), max_steps=len(recorded))
                view = goal_guidance.snapshot(self.store, self.sid, gid)
                goal_guidance.save(self.store, self.sid, gid, '正式更正「前架」的「每件重量」為 8 公斤。',
                                   expected_fingerprint=view['fingerprint'])
                engine = ScriptedEngine(action('deliver', filenames=['group.csv'], report='交付既有合計'))
                result = a.run_goal(self.store, self.sid, gid, engine, max_steps=1)
                payload = json.loads(engine.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
                if mode == 'missing_product':
                    self.assertNotIn('superseded_artifacts', payload)
                else:
                    self.assertEqual(result['steps'][-1]['action']['tool'], 'invalid')
                    draft, = payload['superseded_artifacts']
                    proof, = draft['aggregate_revisions']
                    self.assertEqual(proof['value'], '28000')
                    self.assertEqual([row['step'] for row in proof['aggregation']['products']], [2, 3])

    def test_csv_rejects_invalid_table_before_reserving_an_artifact(self):
        for body in ('A,A\n1,2\n', 'A, \n1,2\n', 'A,B\n1\n', 'A,B\n"x,2\n', 'A,B\n1,2,3\n'):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, 'CSV'):
                f.write(self.store, self.gid, 'bad.csv', body)
        self.assertEqual(a.get_goal(self.store, self.sid, self.gid)['artifacts'], [])
        self.assertFalse((self.store.path.parent / 'autonomy-artifacts').exists())

    def test_screen_goal_cannot_write_or_inherit_file_scope(self):
        screen = a.create_goal(self.store, self.sid, '一般目標')
        result = a.run_goal(self.store, self.sid, screen, ScriptedEngine(
            action('write_artifact', filename='no.csv', content='名稱,數量\n早場,1\n'), action('finish', report='文字成果')))
        self.assertEqual(result['steps'][0]['action']['tool'], 'invalid')
        self.assertEqual(result['artifacts'], [])
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='yes.txt', content='內容'), action('deliver', report='完成', filenames=['yes.txt'])))
        child = a.create_goal(self.store, self.sid, '新階段', parent_id=self.gid)
        self.assertFalse(a.get_goal(self.store, self.sid, child)['file_delivery'])

    def test_file_goal_requires_real_files_before_report_ready(self):
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('finish', report='我已寫入不存在的文件'), action('deliver', report='已完成', filenames=['missing.md'])), max_steps=2)
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(result['result'], '')
        self.assertTrue(all(s['action']['tool'] == 'invalid' for s in result['steps']))
        self.assertFalse((self.store.path.parent / 'autonomy-artifacts').exists())

    def test_filenames_formats_json_and_limits_are_validated_before_write(self):
        for name in ['../escape.md', 'C:\\escape.md', 'report.md:stream', 'CON.txt', 'com¹.txt', '.secret.md',
                     'report.md ', 'report.py', 'report.html', 'a/' + 'b.md']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                f.write(self.store, self.gid, name, 'text')
        for content in ['{"x":1,"x":2}', 'NaN', '{bad}']:
            with self.assertRaises(ValueError):
                f.write(self.store, self.gid, 'bad.json', content)
        for content in ['', '\x00', 'x' * 12001, '\ud800']:
            with self.assertRaises(ValueError):
                f.write(self.store, self.gid, 'bad.txt', content)
        self.assertEqual(a.get_goal(self.store, self.sid, self.gid)['artifacts'], [])
        for i in range(4):
            f.write(self.store, self.gid, f'report-{i}.json', '{"sum":30}')
        with self.assertRaises(ValueError):
            f.write(self.store, self.gid, 'fifth.txt', 'too many')

    def test_same_content_retry_reuses_file_and_different_content_never_overwrites(self):
        f.write(self.store, self.gid, 'report.md', 'original')
        path = f.directory(self.store, self.gid) / 'report.md'
        stamp = path.stat().st_mtime_ns
        f.write(self.store, self.gid, 'REPORT.MD', 'original')
        self.assertEqual(path.stat().st_mtime_ns, stamp)
        with self.assertRaises(ValueError):
            f.write(self.store, self.gid, 'report.md', 'replacement')
        self.assertEqual(path.read_text(), 'original')
        self.assertEqual(len(a.get_goal(self.store, self.sid, self.gid)['artifacts']), 1)

    def test_external_existing_file_is_not_replaced(self):
        path = f.directory(self.store, self.gid, create=True) / 'report.txt'
        path.write_text('EXTERNAL_CONTENT', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, '未覆寫'):
            f.write(self.store, self.gid, 'report.txt', 'new report')
        self.assertEqual(path.read_text(), 'EXTERNAL_CONTENT')
        self.assertEqual(a.get_goal(self.store, self.sid, self.gid)['artifacts'][0]['recorded_status'], 'uncertain')

    def test_changed_file_is_not_delivered_as_verified(self):
        f.write(self.store, self.gid, 'report.txt', 'original')
        path = f.directory(self.store, self.gid) / 'report.txt'
        path.write_text('changed', encoding='utf-8')
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('deliver', report='已完成', filenames=['report.txt'])), max_steps=1)
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(result['steps'][0]['action']['tool'], 'invalid')
        self.assertEqual(path.read_text(), 'changed')

    def test_delivery_names_all_conflicts_before_reconstructing_any_file(self):
        from assistant import continuous, web_goals

        names = ['missing.txt', 'outside.txt', 'saved.txt', 'changed.txt']
        for name in names:
            f.write(self.store, self.gid, name, f'expected {name}')
        folder = f.directory(self.store, self.gid)
        (folder / names[0]).unlink()
        for name in (names[1], names[3]):
            (folder / name).write_bytes(b'external')
        stamp = (folder / names[2]).stat().st_mtime_ns
        finish = action('deliver', report='已核對文件。', filenames=names)
        engine = ScriptedEngine(finish)
        blocked = continuous.run_continuous(self.store, self.sid, self.gid, engine, max_steps=6)
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual(blocked['status'], 'paused')
        self.assertEqual(blocked['continuous_runs'][0]['reason'], 'artifact_conflict')
        self.assertEqual(blocked['steps'][-1]['observation']['artifact_conflicts'], [names[1], names[3]])
        self.assertFalse((folder / names[0]).exists())
        view = web_goals.read(self.store, self.sid, self.gid)
        self.assertEqual(view['files'], [])
        self.assertEqual(view['file_path'], str(folder))
        for name in (names[1], names[3]):
            self.assertIn(name, view['notice'])
            self.assertEqual((folder / name).read_bytes(), b'external')
            (folder / name).rename(folder / (name + '.external'))
        ready = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(finish), max_steps=1)
        self.assertEqual(ready['status'], 'report_ready')
        self.assertEqual((folder / names[2]).stat().st_mtime_ns, stamp)
        view = web_goals.read(self.store, self.sid, self.gid)
        self.assertFalse(view['notice'])
        self.assertEqual([row['name'] for row in view['files']], names)

    def test_interruption_after_intent_can_resume_without_duplicate_file(self):
        with patch('assistant.artifacts.materialize', side_effect=RuntimeError('interrupted')):
            with self.assertRaises(RuntimeError):
                a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
                    action('write_artifact', filename='resume.md', content='saved intent')))
        saved = a.get_goal(self.store, self.sid, self.gid)
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(saved['artifacts'][0]['recorded_status'], 'prepared')
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('deliver', report='已恢復文件', filenames=['resume.md'])))
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(len(result['artifacts']), 1)
        self.assertEqual((f.directory(self.store, self.gid) / 'resume.md').read_text(), 'saved intent')

    def test_flush_failure_keeps_first_file_and_retry_finishes_saved_delivery(self):
        first = '已核對.txt'
        second = '補件.txt'
        f.write(self.store, self.gid, first, '已核對')
        folder = f.directory(self.store, self.gid)
        stamp = (folder / first).stat().st_mtime_ns
        with patch('assistant.artifacts.os.fsync', side_effect=OSError('simulated')):
            with self.assertRaises(ValueError):
                f.write(self.store, self.gid, second, 'recoverable')
        self.assertEqual([path.name for path in folder.iterdir()], [first])
        saved = a.get_goal(self.store, self.sid, self.gid)['artifacts']
        self.assertEqual([row['recorded_status'] for row in saved], ['verified', 'uncertain'])
        result = a.run_goal(Store(self.store.path), self.sid, self.gid, ScriptedEngine(
            action('deliver', report='已恢復兩份文件', filenames=[first, second])))
        self.assertEqual(result['status'], 'report_ready')
        receipts = result['steps'][-1]['observation']['artifacts']
        self.assertEqual(receipts[1]['sha256'], hashlib.sha256(b'recoverable').hexdigest())
        self.assertEqual((folder / second).read_bytes(), b'recoverable')
        self.assertEqual((folder / first).read_bytes(), '已核對'.encode('utf-8'))
        self.assertEqual((folder / first).stat().st_mtime_ns, stamp)

    def test_interrupted_publication_replays_checked_delivery_without_model(self):
        from assistant import web_goals

        names = ['盤點.md', '空間.json']
        data = ['# 雨棚點交\n雨棚固定帶 4 條 [D1:L1]\n', '{"訪客時段":"10:20–11:40"}']
        note = self.root / '定案.txt'
        note.write_text('雨棚固定帶 4 條\n', encoding='utf-8')
        sid = self.sid
        did = self.store.attach_document(sid, note)
        gid = a.create_goal(self.store, sid, '核對雨棚並交付兩份檔案。', file_delivery=True)
        engine = ScriptedEngine(action('read', document_id=did, start_line=1, end_line=1),
                                *(action('write_artifact', filename=name, content=body)
                                  for name, body in zip(names, data, strict=True)))
        prepared = a.run_goal(self.store, sid, gid, engine, max_steps=3)
        folder = f.directory(self.store, gid)
        first_stamp = (folder / names[0]).stat().st_mtime_ns
        (folder / names[1]).unlink()

        def interrupt(*args):
            active = web_goals.read(self.store, sid, gid)
            self.assertEqual(active['status'], 'running')
            self.assertIsNone(active['delivery_retry'])
            raise SystemExit(91)

        with patch.object(f, '_publish_file', side_effect=interrupt), self.assertRaises(SystemExit):
            a.run_goal(self.store, sid, gid, ScriptedEngine(action(
                'deliver', filenames=names, report='依 [D1:L1] 交付兩件。')), max_steps=1)
        visible = web_goals.read(Store(self.store.path), sid, gid)
        self.assertEqual(visible['status'], 'paused')
        self.assertIsNotNone(visible['delivery_retry'])
        restore_backup(create_backup(self.store.path)['path'], self.root / 'recovered')
        recovered_store = Store(self.root / 'recovered' / 'assistant.sqlite3')
        for store in (recovered_store, Store(self.store.path)):
            current = web_goals.read(store, sid, gid)
            result = a.run_goal(store, sid, gid, None, expected_fingerprint=current['fingerprint'],
                                delivery_retry=current['delivery_retry'])
            self.assertEqual(result['status'], 'report_ready')
            self.assertEqual(result['steps'][:-1], prepared['steps'])
            self.assertTrue(result['steps'][-1]['observation']['delivery_recovered'])
            self.assertEqual([f._record(store, gid, name)['content'] for name in names], data)
            self.assertEqual([(f.directory(store, gid) / name).read_bytes() for name in names],
                             [body.encode('utf-8') for body in data])
            self.assertIsNone(web_goals.read(store, sid, gid)['delivery_retry'])
        self.assertEqual((folder / names[0]).stat().st_mtime_ns, first_stamp)

    def test_restored_interrupted_delivery_accepts_correction_before_retry(self):
        from assistant import goal_guidance, web_goals
        from assistant.html_chat import ChatApp

        sid = self.sid
        source = self.root / '核定.txt'
        source.write_text('核准碼已核定為 XH-73。\n獨立批號為 XH-73。\n', encoding='utf8')
        did = self.store.attach_document(sid, source)
        old, shared, final_name = '交件.md', '獨立.txt', '新交件.md'
        gid = a.create_goal(self.store, sid, f'核准碼核定後才可交付。只交付「{old}」及「{shared}」。', file_delivery=True)
        prior = a.run_goal(self.store, sid, gid, ScriptedEngine(action('read', document_id=did, start_line=1, end_line=2),
            action('write_artifact', filename=old, content=f'核准碼：XH-73 [D{did}:L1]'),
            action('write_artifact', filename=shared, content=f'獨立批號：XH-73 [D{did}:L2]')), max_steps=3)
        (f.directory(self.store, gid) / old).unlink()

        def stop_publication(*args):
            active = web_goals.read(self.store, sid, gid)
            self.assertEqual(active['status'], 'running')
            self.assertFalse(active['can_add_guidance'])
            self.assertFalse(active['can_edit_delivery_manifest'])
            raise SystemExit(91)

        with patch.object(f, 'materialize', side_effect=stop_publication), self.assertRaises(SystemExit):
            a.run_goal(self.store, sid, gid, ScriptedEngine(action('deliver', filenames=[old, shared], report='舊版。')))
        restore_backup(create_backup(self.store.path)['path'], self.root / 'correct-interrupted')
        copy = Store(self.root / 'correct-interrupted/assistant.sqlite3')
        asset = self.root / 'model.stub'
        asset.touch()
        with patch('assistant.qwen27_engine.model_assets', return_value=(asset, asset)):
            app = ChatApp(copy, controlled=True)
        initial = web_goals.read(copy, sid, gid)
        self.assertEqual(initial['status'], 'paused')
        self.assertTrue(initial['can_edit_delivery_manifest'] and initial['can_add_guidance'])
        self.assertIsNotNone(initial['delivery_retry'])
        body = {'sid': sid, 'goal': gid, 'fingerprint': initial['fingerprint'], 'work_guidance': True,
                'answer': f'核准碼已正式核定為 NL-62。交付清單將「{old}」改為「{final_name}」。'}
        with self.assertRaises(ValueError):
            app.dispatch('reply-goal', dict(body, answer='交付清單移除「不存在.txt」。'))
        self.assertEqual(web_goals.read(copy, sid, gid), initial)
        revised = app.dispatch('reply-goal', body)
        self.assertEqual(app.mode, 'off')
        self.assertIsNone(revised['delivery_retry'])
        self.assertEqual(revised['delivery_manifest']['files'], [{'name': final_name, 'status': 'missing'},
                                                                 {'name': shared, 'status': 'written'}])
        with self.assertRaises(ValueError):
            app.dispatch('run-goal', {'sid': sid, 'goal': gid, 'fingerprint': revised['fingerprint'],
                                      'delivery_retry': initial['delivery_retry']})
        self.assertEqual(a.get_goal(copy, sid, gid)['steps'], prior['steps'])
        self.assertEqual(goal_guidance.snapshot(copy, sid, gid)['goal']['guidance_sources'][-1]['content'], body['answer'])
        done = a.run_goal(copy, sid, gid, ScriptedEngine(action('write_artifact', filename=final_name,
            content='核准碼：NL-62 [更正#1]'), action('deliver', filenames=[final_name, shared], report='新一版。')))
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual(done['steps'][:3], prior['steps'])
        self.assertEqual(f._record(copy, gid, shared)['content'], f'獨立批號：XH-73 [D{did}:L2]')
        validate_database(copy.path)

    def test_publication_preserves_file_created_after_staging(self):
        primitive = 'rename' if os.name == 'nt' else 'link'
        publish = getattr(os, primitive)

        def insert_other_file(pending, target):
            target.write_bytes(b'external')
            return publish(pending, target)

        with patch.object(f.os, primitive, side_effect=insert_other_file):
            with self.assertRaisesRegex(ValueError, '未覆寫'):
                f.write(self.store, self.gid, 'collision.txt', 'intended')
        folder = f.directory(self.store, self.gid)
        self.assertEqual([path.name for path in folder.iterdir()], ['collision.txt'])
        self.assertEqual((folder / 'collision.txt').read_bytes(), b'external')

    def test_cancellation_keeps_executed_file_but_stops_before_delivery(self):
        cancel = threading.Event()
        original = f.write
        def write_then_cancel(*args):
            receipt = original(*args)
            cancel.set()
            return receipt
        engine = ScriptedEngine(action('write_artifact', filename='kept.txt', content='kept'),
                                action('deliver', report='不應執行', filenames=['kept.txt']))
        with patch('assistant.artifacts.write', side_effect=write_then_cancel):
            result = a.run_goal(self.store, self.sid, self.gid, engine, cancel=cancel)
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(result['result'], '')
        self.assertEqual(len(engine.prompts), 1)
        self.assertEqual((f.directory(self.store, self.gid) / 'kept.txt').read_text(), 'kept')

    def test_unread_citations_cannot_be_saved_as_artifacts(self):
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='bad.md', content='unsupported [D99:L1]')), max_steps=1)
        self.assertEqual(result['steps'][0]['action']['tool'], 'invalid')
        self.assertEqual(result['artifacts'], [])

    def test_directory_redirection_is_rejected_without_writing_outside_goal(self):
        outside = self.root / 'elsewhere'; outside.mkdir()
        link = self.store.path.parent / 'autonomy-artifacts'
        if os.name == 'nt':
            import _winapi
            _winapi.CreateJunction(str(outside), str(link))
        else:
            link.symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            f.write(self.store, self.gid, 'blocked.md', 'must stay inside')
        self.assertEqual(list(outside.iterdir()), [])

    def test_backup_preserves_content_and_rebuild_is_explicit_and_scoped(self):
        f.write(self.store, self.gid, 'backup.json', '{"total":30}')
        backup = create_backup(self.store.path)
        target = self.root / 'restored'
        restore_backup(backup['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertFalse((target / 'autonomy-artifacts').exists())
        with self.assertRaises(ValueError):
            f.rebuild(restored, restored.new_session(), self.gid)
        with lease(restored, self.gid), self.assertRaises(LeaseBusy):
            f.rebuild(restored, self.sid, self.gid)
        rebuilt = f.rebuild(restored, self.sid, self.gid)
        self.assertEqual((Path(rebuilt['directory']) / 'backup.json').read_text(), '{"total":30}')
        with restored.connect() as db:
            db.execute("UPDATE autonomous_artifacts SET content='tampered'")
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_legacy_backup_gets_no_file_permission_and_artifacts_are_not_publishable(self):
        plain = a.create_goal(self.store, self.sid, 'legacy')
        with self.store.connect() as db:
            db.execute('DROP TABLE autonomous_delivery_changes')
            db.execute('DROP TABLE autonomous_artifacts')
            db.execute('DROP TABLE autonomous_delivery')
        backup = create_backup(self.store.path)
        target = self.root / 'legacy'
        restore_backup(backup['path'], target)
        upgraded = Store(target / 'assistant.sqlite3')
        self.assertFalse(a.get_goal(upgraded, self.sid, plain)['file_delivery'])
        for name in ['assistant/autonomy-artifacts/private.md', 'docs/AUTONOMY-ARTIFACTS/report.json']:
            self.assertFalse(validate_path(name))

    def test_reply_switches_to_text_and_preserves_the_existing_draft(self):
        before = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='draft.txt', content='原草稿'), action('ask', question='簽收人是誰？')))
        reply = '簽收人是簡同仁。這次先不用出檔，直接在這裡交文字。'
        view = goal_replies.snapshot(self.store, self.sid, self.gid)
        goal_replies.save(self.store, self.sid, self.gid, reply, expected_fingerprint=view['fingerprint'])
        state = a.get_goal(self.store, self.sid, self.gid)
        self.assertFalse(state['file_delivery'])
        self.assertEqual(state['steps'], before['steps'])
        receipt = state['delivery_mode_change']
        self.assertEqual(reply[receipt['start']:receipt['end']], '這次先不用出檔，直接在這裡交文字')
        self.assertEqual(receipt['source_sha256'], state['reply_sources'][-1]['sha256'])
        self.assertEqual(receipt['citation'], state['reply_sources'][-1]['citation'])
        self.assertFalse(goal_context(self.store, self.sid)['goals'][0]['file_delivery'])
        self.assertFalse(goal_review.snapshot(self.store)['items'][0]['file_delivery'])
        engine = ScriptedEngine(action('write_artifact', filename='extra.txt', content='多餘'),
                                action('deliver', report='原草稿', filenames=['draft.txt']),
                                action('finish', report=f'簽收人為簡同仁。{receipt["citation"]}'))
        result = a.run_goal(self.store, self.sid, self.gid, engine)
        self.assertEqual([step['action']['tool'] for step in result['steps'][-3:]], ['invalid', 'invalid', 'finish'])
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][-1]['observation']['artifacts'], [])
        self.assertEqual(result['artifacts'], before['artifacts'])
        folder = f.directory(self.store, self.gid)
        self.assertEqual([path.name for path in folder.iterdir()], ['draft.txt'])
        self.assertIn('"file_delivery": false', engine.prompts[0])
        backup = create_backup(self.store.path, self.root / 'changed-mode.paibackup')
        target = self.root / 'changed-mode'
        restore_backup(backup['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), result)
        self.assertFalse((target / 'autonomy-artifacts').exists())
        rebuilt = f.rebuild(restored, self.sid, self.gid)
        self.assertEqual((Path(rebuilt['directory']) / 'draft.txt').read_text(encoding='utf-8'), '原草稿')

    def test_guidance_change_while_waiting_keeps_question_and_can_restore_original_mode(self):
        question = '窗口是誰？'
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(action('ask', question=question)))
        stale = goal_replies.snapshot(self.store, self.sid, self.gid)
        current = goal_guidance.snapshot(self.store, self.sid, self.gid)
        goal_guidance.save(self.store, self.sid, self.gid, '取消文件交付，改為文字。', expected_fingerprint=current['fingerprint'])
        waiting = a.get_goal(self.store, self.sid, self.gid)
        self.assertEqual(waiting['question'], question)
        self.assertFalse(waiting['file_delivery'])
        self.assertEqual(waiting['delivery_mode_change']['citation'], '[更正#1]')
        with self.assertRaisesRegex(ValueError, '重新載入'):
            goal_replies.save(self.store, self.sid, self.gid, '許同仁', expected_fingerprint=stale['fingerprint'])
        current = goal_replies.snapshot(self.store, self.sid, self.gid)
        goal_replies.save(self.store, self.sid, self.gid, '窗口是許同仁。改回交檔。',
                          expected_fingerprint=current['fingerprint'])
        state = a.get_goal(self.store, self.sid, self.gid)
        self.assertTrue(state['file_delivery'])
        self.assertEqual(state['delivery_mode_change']['citation'], '[補充#1]')
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='answer.txt', content='窗口是許同仁。'),
            action('deliver', report='已交付', filenames=['answer.txt'])))
        self.assertEqual(result['status'], 'report_ready')
        validate_database(self.store.path)

    def test_quoted_conditional_questioned_and_conflicting_instructions(self):
        for text in ('舊草稿說「不用出檔。」，這段未採用。', '如果對方不收，這次不用出檔。', '這次先不用出檔？',
                     '回覆範例：\n```\n不用出檔。\n```', '回覆範例：\n~~~\n不用出檔。\n~~~',
                     "摘錄：'\n不用出檔。\n'", '> 不用出檔。'):
            with self.subTest(text=text):
                current = goal_guidance.snapshot(self.store, self.sid, self.gid)
                goal_guidance.save(self.store, self.sid, self.gid, text, expected_fingerprint=current['fingerprint'])
                self.assertTrue(a.get_goal(self.store, self.sid, self.gid)['file_delivery'])
        current = goal_guidance.snapshot(self.store, self.sid, self.gid)
        with self.assertRaisesRegex(ValueError, '同時取消及恢復'):
            goal_guidance.save(self.store, self.sid, self.gid, '不用出檔。照原要求交檔。',
                               expected_fingerprint=current['fingerprint'])
        self.assertEqual(goal_guidance.snapshot(self.store, self.sid, self.gid), current)

    def test_text_goal_cannot_enable_file_delivery_from_a_saved_note(self):
        screen = a.create_goal(self.store, self.sid, '文字目標')
        current = goal_guidance.snapshot(self.store, self.sid, screen)
        goal_guidance.save(self.store, self.sid, screen, '恢復文件交付。', expected_fingerprint=current['fingerprint'])
        state = a.get_goal(self.store, self.sid, screen)
        self.assertFalse(state['file_delivery'])
        self.assertNotIn('delivery_mode_change', state)
        with self.assertRaisesRegex(ValueError, '未啟用'):
            f.write(self.store, screen, 'unapproved.txt', '不應產生檔案')

    def test_backup_rejects_edited_or_missing_delivery_change_evidence(self):
        view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        goal_guidance.save(self.store, self.sid, self.gid, '不用出檔。', expected_fingerprint=view['fingerprint'])
        a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(action('finish', report='文字成果')))
        validate_database(self.store.path)
        with self.store.connect() as db:
            raw = db.execute('SELECT receipt_json FROM autonomous_delivery_changes').fetchone()[0]
            edited = {**json.loads(raw), 'quote': '不用交檔'}
            db.execute('UPDATE autonomous_delivery_changes SET receipt_json=?', (json.dumps(edited, ensure_ascii=False),))
        with self.assertRaisesRegex(ValueError, '交付方式更正.*原話'):
            validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_delivery_changes')
        with self.assertRaisesRegex(ValueError, '交付步驟.*交付方式'):
            validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('DROP TABLE autonomous_delivery_changes')
        with self.assertRaisesRegex(ValueError, '交付步驟.*交付方式'):
            validate_database(self.store.path)

    def test_cli_rebuilds_saved_files_without_initializing_model(self):
        from assistant.__main__ import main
        with patch('assistant.artifacts.materialize', side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                f.write(self.store, self.gid, 'cli.txt', 'local content')
        with patch('assistant.__main__.CodexEngine', side_effect=AssertionError('no model')):
            with patch('sys.argv', ['assistant', '--data-dir', str(self.store.path.parent), '--session', self.sid,
                                    '--rebuild-goal-files', self.gid]), contextlib.redirect_stdout(io.StringIO()) as output:
                main()
        result = json.loads(output.getvalue())
        self.assertEqual((Path(result['directory']) / 'cli.txt').read_text(), 'local content')

    def _wait_on_named_draft(self):
        from scripts.evaluate_artifact_filenames import prepare
        case = {'objective': '核對門號和領用人。若交檔請交 report.md。',
                'draft': 'report.md', 'also_draft': 'report-final.md', 'text_round': True}
        self.store, self.sid, self.gid = prepare(self.root / 'named-draft', case)
        engine = ScriptedEngine()
        goal = a.run_goal(self.store, self.sid, self.gid, engine)
        self.assertFalse(engine.prompts)
        self.assertEqual(goal['status'], 'needs_input')
        self.assertIn('report-final-2.md', goal['question'])
        return goal

    def test_named_draft_waits_for_new_filename_and_uses_literal_answer(self):
        from scripts.evaluate_artifact_filenames import DRAFT, reply
        before = self._wait_on_named_draft()
        for unusable in ('REPORT.md。', '定稿用「report-final.md」。', '定稿用 report-final.txt。', '../unsafe.md'):
            with self.subTest(unusable=unusable), self.assertRaisesRegex(ValueError, '同格式且尚未使用'):
                reply(self.store, self.sid, self.gid, unusable)
        self.assertEqual(a.get_goal(self.store, self.sid, self.gid), before)
        saved = reply(self.store, self.sid, self.gid, '用戶.md。')
        proof = saved['work_plan']['scope_reply']['filename_choice']
        self.assertEqual(proof['selection']['filename'], '用戶.md')
        self.assertEqual(saved['reply_sources'][-1]['question'], before['question'])
        self.assertTrue(saved['work_plan']['delivery_review']['ready'])
        self.assertEqual(saved['work_plan']['items'], before['work_plan']['items'])
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='other.md', content='錯誤檔名'),
            action('write_artifact', filename='用戶.md', content='領用人宋一珊，門號 8 號。'),
            action('deliver', report='已完成', filenames=['report.md']),
            action('deliver', report='已完成', filenames=['用戶.md'])))
        self.assertEqual([step['action']['tool'] for step in result['steps'][-4:]], ['invalid', 'write_artifact', 'invalid', 'deliver'])
        self.assertEqual([row['name'] for row in result['artifacts']], ['report.md', 'report-final.md', '用戶.md'])
        self.assertEqual((f.directory(self.store, self.gid) / 'report.md').read_text(encoding='utf-8'), DRAFT)
        validate_database(self.store.path)

    def test_filename_ask_and_actual_choice_replay_and_reject_a_changed_draft_pointer(self):
        from scripts.evaluate_artifact_filenames import reply
        waiting = self._wait_on_named_draft()
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'restored-named')
        restored = Store(self.root / 'restored-named/assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), waiting)
        saved = reply(restored, self.sid, self.gid, '定稿用「result.md」。')
        self.assertEqual(saved['status'], 'paused')
        validate_database(restored.path)
        ask = waiting['steps'][-1]
        altered = {**ask['observation'], 'artifact_filename_question': {**ask['observation']['artifact_filename_question'],
                                                                         'suggested': 'forged.md'}}
        with restored.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(altered), self.gid, ask['sequence']))
        with self.assertRaisesRegex(ValueError, '定稿檔名問題與原指示或舊草稿不一致'):
            validate_database(restored.path)

    def test_filename_reply_applies_field_revision_and_requires_the_confirmed_name(self):
        from scripts.evaluate_artifact_filenames import DRAFT, reply
        waiting = self._wait_on_named_draft()
        for invalid in ('領用人改為 result.md。', '定稿用 report.md。領用人改為周雅文。'):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, '同格式且尚未使用'):
                reply(self.store, self.sid, self.gid, invalid)
            self.assertEqual(a.get_goal(self.store, self.sid, self.gid), waiting)
        raw = '定稿用「result.md」，「領用人」改為周雅文。'
        saved = reply(self.store, self.sid, self.gid, raw)
        proof = saved['work_plan']['scope_reply']
        spans = (proof['filename_choice']['selection'], proof['revisions'][0]['evidence'])
        self.assertEqual([raw[row['start']:row['end']] for row in spans], ['定稿用「result.md」', '「領用人」改為周雅文'])
        self.assertEqual(proof['retained_items'], [2])
        self.assertEqual(proof['revisions'][0]['previous']['value'], '宋一珊')
        self.assertTrue(saved['work_plan']['delivery_review']['ready'])
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='other.md', content='錯誤檔名'),
            action('write_artifact', filename='result.md', content='領用人周雅文，門號 8 號。'),
            action('deliver', report='已完成', filenames=['result.md'])))
        self.assertEqual([step['action']['tool'] for step in result['steps'][-3:]], ['invalid', 'write_artifact', 'deliver'])
        self.assertEqual((f.directory(self.store, self.gid) / 'report.md').read_text(encoding='utf-8'), DRAFT)
        validate_database(self.store.path)

    def test_filename_reply_can_switch_to_text_and_replays_its_delivery_change(self):
        from scripts.evaluate_artifact_filenames import reply
        waiting = self._wait_on_named_draft()
        with self.assertRaisesRegex(ValueError, '同格式且尚未使用'):
            reply(self.store, self.sid, self.gid, '若主管同意，改成文字回覆。')
        self.assertEqual(a.get_goal(self.store, self.sid, self.gid), waiting)
        saved = reply(self.store, self.sid, self.gid, '改成文字回覆。領用人改為周雅文。')
        self.assertEqual(saved['status'], 'paused')
        self.assertFalse(saved['file_delivery'])
        proof = saved['work_plan']['scope_reply']
        self.assertEqual(proof['delivery_mode']['receipt']['quote'], '改成文字回覆')
        self.assertEqual(proof['revisions'][0]['value'], '周雅文')
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('finish', report='領用人周雅文，門號 8 號。')))
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['artifacts'], waiting['artifacts'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'text-after-filename')
        restored = Store(self.root / 'text-after-filename/assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), result)
        with restored.connect() as db:
            db.execute('DELETE FROM autonomous_delivery_changes WHERE goal_id=? AND citation=?',
                       (self.gid, proof['citation']))
        with self.assertRaisesRegex(ValueError, '交付方式'):
            validate_database(restored.path)

    def test_filename_is_retained_during_a_competing_field_choice(self):
        from scripts.evaluate_artifact_filenames import reply
        self._wait_on_named_draft()
        pending = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。定稿檔名改為 result.md。')
        self.assertEqual(pending['status'], 'needs_input')
        self.assertEqual(pending['question'], '領用人要改為「周雅文」或「江明洋」，還是沿用「宋一珊」？')
        self.assertEqual(pending['work_plan']['scope_reply']['retained_items'], [2, 3])
        saved = reply(self.store, self.sid, self.gid, '用江明洋。')
        self.assertTrue(saved['work_plan']['delivery_review']['ready'])
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='result.md', content='領用人江明洋，門號 8 號。'),
            action('deliver', report='已完成', filenames=['result.md'])))
        self.assertEqual(result['status'], 'report_ready')
        validate_database(self.store.path)

    def test_restoring_file_delivery_keeps_the_chosen_name_and_current_field_evidence(self):
        from scripts.evaluate_artifact_filenames import reply
        self._wait_on_named_draft()
        text = reply(self.store, self.sid, self.gid, '改成文字回覆，定稿用 later.md，門號改為 9 號。')
        self.assertFalse(text['file_delivery'])
        view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        goal_guidance.save(self.store, self.sid, self.gid, '恢復文件交付。', expected_fingerprint=view['fingerprint'])
        saved = a.get_goal(self.store, self.sid, self.gid)
        self.assertTrue(saved['file_delivery'])
        self.assertTrue(saved['work_plan']['delivery_review']['ready'])
        self.assertEqual(saved['work_plan']['items'], text['work_plan']['items'])
        result = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='wrong.md', content='錯誤檔名'),
            action('write_artifact', filename='later.md', content='領用人宋一珊，門號 9 號。'),
            action('deliver', report='已完成', filenames=['later.md'])))
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in result['steps'][-3:]], ['invalid', 'write_artifact', 'deliver'])
        validate_database(self.store.path)

    def test_field_only_reply_reopens_the_filename_question_with_a_new_source_binding(self):
        from scripts.evaluate_artifact_filenames import reply
        from assistant import artifact_names
        waiting = self._wait_on_named_draft()
        old_view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        saved = reply(self.store, self.sid, self.gid, '「領用人」改為周雅文。')
        self.assertEqual(saved['question'], waiting['question'])
        self.assertEqual(saved['artifacts'], waiting['artifacts'])
        old_ask, new_ask = waiting['steps'][-1], saved['steps'][-1]
        self.assertEqual(new_ask['sequence'], old_ask['sequence'] + 2)
        self.assertEqual(new_ask['observation'][artifact_names.ASK_MARK]['draft'], old_ask['observation'][artifact_names.ASK_MARK]['draft'])
        self.assertEqual(saved['reply_sources'][-1]['ask_sequence'], old_ask['sequence'])
        self.assertEqual(saved['work_plan']['scope_reply']['retained_items'], [2])
        with self.assertRaisesRegex(ValueError, '尚未保存'):
            goal_replies.save(self.store, self.sid, self.gid, 'result.md。', expected_fingerprint=old_view['fingerprint'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'refreshed-filename')
        restored = Store(self.root / 'refreshed-filename/assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), saved)
        with restored.connect() as db:
            db.execute('DELETE FROM autonomous_steps WHERE goal_id=? AND sequence=?', (self.gid, new_ask['sequence']))
            db.execute("UPDATE autonomous_goals SET status='paused',question='' WHERE id=?", (self.gid,))
        with self.assertRaisesRegex(ValueError, '缺少接續的定稿檔名問題'):
            validate_database(restored.path)

    def test_combined_field_choice_binds_the_current_field_and_earlier_filename_questions(self):
        from assistant.goal_stages import digest
        from scripts.evaluate_artifact_filenames import reply
        waiting = self._wait_on_named_draft()
        pending = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。')
        raw = '檔名叫「result.md」，用江明洋。'
        chosen = reply(self.store, self.sid, self.gid, raw)
        self.assertEqual(chosen['status'], 'paused')
        self.assertEqual(chosen['artifacts'], waiting['artifacts'])
        proof = chosen['work_plan']['scope_reply']
        choice = proof['filename_choice']
        self.assertEqual(choice['question_sha256'], digest(waiting['steps'][-1]))
        self.assertEqual(proof['ask_sha256'], digest(pending['steps'][-1]))
        spans = (choice['selection'], proof['language']['revision_resolution']['evidence'])
        self.assertEqual([raw[span['start']:span['end']] for span in spans], ['檔名叫「result.md」', '用江明洋'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'combined-choice')
        restored = Store(self.root / 'combined-choice/assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), chosen)
        step = chosen['steps'][-1]
        step['observation']['scope_reply']['filename_choice']['question_step'] = pending['steps'][-1]['sequence']
        with restored.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(step['observation']), self.gid, step['sequence']))
        with self.assertRaisesRegex(ValueError, '清單與保存動作不一致'):
            validate_database(restored.path)

    def test_field_choice_does_not_replace_a_filename_that_is_already_confirmed(self):
        from scripts.evaluate_artifact_filenames import reply
        self._wait_on_named_draft()
        pending = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。定稿用 result.md。')
        with self.assertRaisesRegex(ValueError, '待選更正仍未確認'):
            reply(self.store, self.sid, self.gid, '用江明洋。定稿用 replacement.md。')
        self.assertEqual(a.get_goal(self.store, self.sid, self.gid), pending)
        validate_database(self.store.path)

    def test_combined_field_choice_and_text_mode_require_the_saved_mode_event(self):
        from scripts.evaluate_artifact_filenames import reply
        self._wait_on_named_draft()
        reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。')
        state = reply(self.store, self.sid, self.gid, '用周雅文，改成文字回覆，定稿用 later.md。')
        self.assertFalse(state['file_delivery'])
        proof = state['work_plan']['scope_reply']
        self.assertEqual(proof['filename_choice']['selection']['filename'], 'later.md')
        self.assertEqual(proof['delivery_mode']['receipt']['quote'], '改成文字回覆')
        validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_delivery_changes WHERE goal_id=? AND citation=?',
                       (self.gid, proof['citation']))
        with self.assertRaisesRegex(ValueError, '交付方式'):
            validate_database(self.store.path)

    def test_filename_only_refreshes_the_field_question_and_survives_backup(self):
        from scripts.evaluate_artifact_filenames import DRAFT, reply
        waiting = self._wait_on_named_draft()
        pending = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。')
        old_view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        raw = '定稿用「result.md」，「領用人」晚點再決定。'
        named = reply(self.store, self.sid, self.gid, raw)
        self.assertEqual(named['status'], 'needs_input')
        self.assertEqual(named['question'], pending['question'])
        self.assertEqual(named['artifacts'], waiting['artifacts'])
        proof = named['work_plan']['scope_reply']
        self.assertEqual(proof['filename_choice']['question_step'], waiting['steps'][-1]['sequence'])
        self.assertEqual(named['reply_sources'][-1]['ask_sequence'], pending['steps'][-1]['sequence'])
        self.assertEqual(proof['language']['pending_revisions'], pending['work_plan']['scope_reply']['language']['pending_revisions'])
        self.assertIsNone(proof['language']['revision_resolution'])
        span = proof['field_deferral']['evidence']
        self.assertEqual(raw[span['start']:span['end']], '「領用人」晚點再決定')
        with self.assertRaisesRegex(ValueError, '尚未保存'):
            goal_replies.save(self.store, self.sid, self.gid, '用江明洋。', expected_fingerprint=old_view['fingerprint'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'name-before-field')
        restored = Store(self.root / 'name-before-field/assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), named)
        chosen = reply(restored, self.sid, self.gid, '用江明洋。')
        self.assertEqual(chosen['reply_sources'][-1]['ask_sequence'], named['steps'][-1]['sequence'])
        final = a.run_goal(restored, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='other.md', content='錯誤檔名'),
            action('write_artifact', filename='result.md', content='領用人江明洋，門號 8 號。'),
            action('deliver', report='已完成', filenames=['result.md'])))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in final['steps'][-3:]], ['invalid', 'write_artifact', 'deliver'])
        f.rebuild(restored, self.sid, self.gid)
        self.assertEqual((f.directory(restored, self.gid) / 'report.md').read_text(encoding='utf-8'), DRAFT)
        validate_database(restored.path)

    def test_filename_saved_in_text_mode_remains_active_when_files_resume_before_field_choice(self):
        from scripts.evaluate_artifact_filenames import reply
        self._wait_on_named_draft()
        pending = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。')
        named = reply(self.store, self.sid, self.gid, '改成文字回覆，「later.md」。')
        self.assertFalse(named['file_delivery'])
        self.assertEqual(named['question'], pending['question'])
        view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        goal_guidance.save(self.store, self.sid, self.gid, '恢復文件交付。', expected_fingerprint=view['fingerprint'])
        restored_mode = a.get_goal(self.store, self.sid, self.gid)
        self.assertTrue(restored_mode['file_delivery'])
        self.assertEqual(restored_mode['question'], pending['question'])
        reply(self.store, self.sid, self.gid, '用周雅文。')
        final = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='later.md', content='領用人周雅文，門號 8 號。'),
            action('deliver', report='已完成', filenames=['later.md'])))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(final['steps'][-1]['action']['args']['filenames'], ['later.md'])
        validate_database(self.store.path)

    def test_replacement_filename_replays_its_predecessor_and_preserves_the_pending_choice(self):
        from assistant.goal_stages import digest
        from scripts.evaluate_artifact_filenames import reply
        waiting = self._wait_on_named_draft()
        first = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。定稿用 first.md。')
        for invalid in ('定稿檔名改為 report.md。', '定稿檔名改為 other.md。定稿用 alternative.md。',
                        '定稿檔名改為 other.md。領用人晚點決定。用江明洋。'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                reply(self.store, self.sid, self.gid, invalid)
            self.assertEqual(a.get_goal(self.store, self.sid, self.gid), first)
        changed = reply(self.store, self.sid, self.gid, '檔名更正為 final.md，這欄稍後再決定。')
        proof = changed['work_plan']['scope_reply']
        self.assertEqual(changed['question'], first['question'])
        self.assertEqual(changed['artifacts'], waiting['artifacts'])
        self.assertEqual(proof['language']['pending_revisions'], first['work_plan']['scope_reply']['language']['pending_revisions'])
        self.assertEqual(proof['filename_choice']['question_sha256'], digest(waiting['steps'][-1]))
        self.assertEqual(proof['filename_revision']['previous_step_sha256'], digest(first['steps'][-2]))
        self.assertEqual(proof['filename_revision']['previous']['filename'], 'first.md')
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'replacement-name')
        restored = Store(self.root / 'replacement-name/assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), changed)
        reply(restored, self.sid, self.gid, '用江明洋。')
        final = a.run_goal(restored, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='first.md', content='過期檔名'),
            action('write_artifact', filename='final.md', content='領用人江明洋，門號 8 號。'),
            action('deliver', report='已完成', filenames=['final.md'])))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in final['steps'][-3:]], ['invalid', 'write_artifact', 'deliver'])
        step = changed['steps'][-2]
        step['observation']['scope_reply']['filename_revision']['previous_source_sha256'] = '0' * 64
        with restored.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(step['observation']), self.gid, step['sequence']))
        with self.assertRaisesRegex(ValueError, '清單與保存動作不一致'):
            validate_database(restored.path)

    def test_replacement_selected_while_text_is_active_survives_file_restoration(self):
        from scripts.evaluate_artifact_filenames import reply
        self._wait_on_named_draft()
        reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。定稿用 first.md。')
        text = reply(self.store, self.sid, self.gid, '改成文字回覆。檔名改用 interim.md。')
        self.assertFalse(text['file_delivery'])
        selected = reply(self.store, self.sid, self.gid, '用江明洋，檔名改為 later.md。')
        self.assertFalse(selected['file_delivery'])
        self.assertEqual(selected['work_plan']['scope_reply']['filename_revision']['previous']['filename'], 'interim.md')
        view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        goal_guidance.save(self.store, self.sid, self.gid, '恢復文件交付。', expected_fingerprint=view['fingerprint'])
        final = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='later.md', content='領用人江明洋，門號 8 號。'),
            action('deliver', report='已完成', filenames=['later.md'])))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(final['steps'][-1]['action']['args']['filenames'], ['later.md'])
        validate_database(self.store.path)

    def test_proactive_filename_guidance_rebinds_the_field_and_replays_its_source(self):
        from assistant import artifact_names
        from scripts.evaluate_artifact_filenames import reply
        waiting = self._wait_on_named_draft()
        pending = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。定稿用 first.md。')
        view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        saved = goal_guidance.save(self.store, self.sid, self.gid, '定稿檔名改為 final.md。', expected_fingerprint=view['fingerprint'])
        self.assertEqual(saved['goal']['question'], pending['question'])
        self.assertIn('final.md [更正#1]', saved['goal']['artifact_filename_status'])
        named = a.get_goal(self.store, self.sid, self.gid)
        self.assertEqual(named['reply_sources'], pending['reply_sources'])
        self.assertEqual(named['artifacts'], waiting['artifacts'])
        self.assertTrue(named['work_plan']['conditions_current'])
        proof = named['work_plan']['scope_change']
        self.assertEqual(proof['filename_choice']['selection']['quote'], '定稿檔名改為 final.md')
        self.assertEqual(proof['filename_revision']['previous']['filename'], 'first.md')
        self.assertEqual(proof['language']['pending_revisions'], pending['work_plan']['scope_reply']['language']['pending_revisions'])
        self.assertEqual(named['withdrawn_questions'][-1]['ask_sequence'], pending['steps'][-1]['sequence'])
        with self.assertRaisesRegex(ValueError, '尚未保存'):
            goal_replies.save(self.store, self.sid, self.gid, '用江明洋。', expected_fingerprint=view['fingerprint'])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'filename-guidance')
        restored = Store(self.root / 'filename-guidance/assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, self.gid), named)
        reply(restored, self.sid, self.gid, '用江明洋。')
        final = a.run_goal(restored, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='first.md', content='舊檔名'),
            action('write_artifact', filename='final.md', content='領用人江明洋，門號 8 號。'),
            action('deliver', report='已完成', filenames=['final.md'])))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in final['steps'][-3:]], ['invalid', 'write_artifact', 'deliver'])
        step = named['steps'][-2]
        self.assertTrue(step['action']['args'][artifact_names.GUIDANCE_MARK])
        step['observation']['scope_change']['filename_revision']['previous_step_sha256'] = '0' * 64
        with restored.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(step['observation']), self.gid, step['sequence']))
        with self.assertRaisesRegex(ValueError, '清單與保存動作不一致'):
            validate_database(restored.path)

    def test_proactive_filename_guidance_mode_receipt_is_atomic_and_replayable(self):
        from scripts.evaluate_artifact_filenames import reply
        self._wait_on_named_draft()
        pending = reply(self.store, self.sid, self.gid, '領用人改為周雅文或江明洋。定稿用 first.md。')
        view = goal_guidance.snapshot(self.store, self.sid, self.gid)
        for content in ('改成文字回覆，檔名改為 first.txt。', '檔名改為 a.md，檔名改為 b.md。',
                        '定稿檔名改為 result.md，領用人選周雅文。'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                goal_guidance.save(self.store, self.sid, self.gid, content, expected_fingerprint=view['fingerprint'])
            self.assertEqual(a.get_goal(self.store, self.sid, self.gid), pending)
        content = '改成文字回覆，檔名改為 later.md。'
        goal_guidance.save(self.store, self.sid, self.gid, content, expected_fingerprint=view['fingerprint'])
        saved = a.get_goal(self.store, self.sid, self.gid)
        self.assertFalse(saved['file_delivery'])
        self.assertEqual(saved['question'], pending['question'])
        mode = saved['work_plan']['scope_change']['delivery_mode']
        self.assertEqual(content[mode['start']:mode['end']], '改成文字回覆')
        validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_delivery_changes WHERE goal_id=? AND citation=?',
                       (self.gid, mode['citation']))
        with self.assertRaisesRegex(ValueError, '交付方式'):
            validate_database(self.store.path)

    def test_separate_filename_or_text_guidance_can_resolve_filename_question(self):
        for statement, expected in [('定稿檔名改為 selected.md。', True), ('改成文字回覆。', False)]:
            with self.subTest(statement=statement), tempfile.TemporaryDirectory() as scratch:
                self.root = Path(scratch)
                waiting = self._wait_on_named_draft()
                view = goal_guidance.snapshot(self.store, self.sid, self.gid)
                goal_guidance.save(self.store, self.sid, self.gid, statement, expected_fingerprint=view['fingerprint'])
                saved = a.get_goal(self.store, self.sid, self.gid)
                self.assertEqual(saved['file_delivery'], expected)
                self.assertFalse(saved['question'])
                self.assertTrue(saved['work_plan']['delivery_review']['ready'])
                self.assertEqual(saved['withdrawn_questions'][-1]['ask_sequence'], waiting['steps'][-1]['sequence'])
                validate_database(self.store.path)

    def test_current_exact_file_can_be_delivered_without_filename_question(self):
        from assistant import artifact_names
        self.assertIsNone(artifact_names.declaration('請使用 template.md。'))
        self.gid = a.create_goal(self.store, self.sid, '整理摘要。請交 report.md。', file_delivery=True)
        current = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('write_artifact', filename='report.md', content='完整摘要。')), max_steps=1)
        self.assertEqual(current['status'], 'paused')
        final = a.run_goal(self.store, self.sid, self.gid, ScriptedEngine(
            action('deliver', report='完成', filenames=['report.md'])), max_steps=1)
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(final['steps'][-1]['action']['args']['filenames'], ['report.md'])
        validate_database(self.store.path)


if __name__ == '__main__':
    unittest.main()
