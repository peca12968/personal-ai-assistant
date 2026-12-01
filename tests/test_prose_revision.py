import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from assistant import (
    access_translation, artifacts, autonomy, goal_guidance, goal_replies, issued_text,
    notice_action_translation, notice_terms, prose_revision,
)
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import Assistant
from assistant.store import Store
from test_autonomy import ScriptedEngine, action


class ProseRevisionTests(unittest.TestCase):
    task = '請用剛才交付的「公告.txt」。最後一句太像已經確定，請改得溫和一些，告訴讀者確認後會通知。前面照舊，另存並交付 新公告.txt。'
    prefix = '\ufeff甲區。  \r\n\r\n乙區：「明天？」只是提案。  '
    suffix = '\t\r\n'

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root / 'state' / 'assistant.sqlite3')
        self.sid = self.store.new_session()

    def issue(self, tail='一定會開，請到場！'):
        gid = autonomy.create_goal(self.store, self.sid, '兩份獨立文件', file_delivery=True)
        body = self.prefix + tail + self.suffix
        engine = ScriptedEngine(action('write_artifact', filename='內部.json', content='{"成本":7713}'),
                                action('write_artifact', filename='公告.txt', content=body),
                                action('deliver', filenames=['內部.json', '公告.txt'], report='已保存。'))
        self.assertEqual(autonomy.run_goal(self.store, self.sid, gid, engine)['status'], 'report_ready')
        return gid

    def create(self):
        return autonomy.create_goal(self.store, self.sid, self.task, file_delivery=True, from_chat=True)

    def test_notice_action_repair_replays_and_preserves_old_receipts(self):
        source = '先核對色標與折線後，才可批量印製管線手冊。'
        self.prefix = f'\ufeff{source} \t\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        original_id = self.issue('原本第二行。')
        raw = 'Check the color marks and fold lines before starting mass production of the pipeline handbook.'
        fixed = raw.replace('mass production', 'bulk printing')
        reply = json.dumps({'translation': raw})
        Assistant(self.store, ScriptedEngine('已選取公告。')).ask(self.sid, self.task)
        with patch.object(prose_revision.Revision, 'repair_notice_action', return_value=None):
            old_goal = self.create()
            old = autonomy.run_goal(self.store, self.sid, old_goal, ScriptedEngine(reply))
        self.assertEqual(old['status'], 'report_ready')
        self.assertEqual(old['steps'][0]['observation'][prose_revision.MARK]['proposal'], {'translation': raw})

        gid = self.create()
        draft = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(reply), max_steps=1)
        self.assertEqual(draft['steps'][0]['action']['tool'], 'write_artifact')
        self.assertEqual(draft['steps'][0]['observation'][prose_revision.MARK]['proposal'],
                         {notice_action_translation.REPAIRED: raw})
        archive = create_backup(self.store.path, self.root / 'notice.paibackup')['path']
        restore_backup(archive, self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        result = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
        self.assertEqual(result['status'], 'report_ready')
        for goal, english in ((old_goal, raw), (gid, fixed)):
            content = self.prefix + english + '\r\n原本第二行。' + self.suffix
            artifacts.rebuild(restored, self.sid, goal)
            self.assertEqual((artifacts.directory(restored, goal) / '新公告.txt').read_bytes(), content.encode())
        with restored.connect() as db:
            self.assertEqual(artifacts.saved_delivery(db, self.sid, original_id, '公告.txt')[1],
                             self.prefix + '原本第二行。' + self.suffix)
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.proposal.notice_action_translation_v1', ?)
                WHERE goal_id=? AND sequence=1""", (raw.replace('pipeline handbook', 'course schedule'), gid))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_notice_action_does_not_replace_a_new_instruction_or_take_a_model_receipt(self):
        source = '核對檔名與頁序後，才可開放公眾下載校園地圖。'
        translation = 'Check the filename and page order before making the campus map available for download.'
        turn = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, '雙語公告.txt', 1,
                                        source, (0, len(source)), [{'補充': '改成僅限工作人員。'}], [])
        proposal = {'translation': translation}
        self.assertEqual(turn.model_proposal(json.dumps(proposal)), proposal)
        with self.assertRaises(ValueError):
            turn.model_proposal(json.dumps({notice_action_translation.REPAIRED: translation}))

    def test_notice_terms_correction_reuses_accepted_phrases_after_restore(self):
        self.prefix = '\ufeff核對服務時段和科別欄位之後，才可僅供員工下載夜間門診空白掛號表。 \t\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「雙語公告.txt」。')
        original = self.issue('獨立正文。')
        Assistant(self.store, ScriptedEngine('可以續作。')).ask(self.sid, self.task)
        gid = self.create()

        def note(content):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])

        note('「夜間門診空白掛號表」英譯用「the blank registration form for the night clinic」。'
             '「服務時段」英譯用「the service hours」。'
             '「日間門診空白掛號表」英譯用「the daytime check-in list」。')
        model = ScriptedEngine('{"phrase":"the specialty field"}')
        draft = autonomy.run_goal(self.store, self.sid, gid, model, max_steps=1)
        self.assertEqual(draft['steps'][0]['observation'][prose_revision.MARK]['proposal'],
                         {notice_terms.PROPOSAL: {'second_check': 'the specialty field'}})
        self.assertEqual(json.loads(model.prompts[0].rsplit('\n', 1)[1])['待譯欄位'], '科別欄位')
        self.assertNotIn('daytime check-in', model.prompts[0])
        old = (artifacts.directory(self.store, gid) / '雙語公告.txt').read_bytes()
        note('「服務時段」英譯更正為「the evening service schedule」。')
        wait = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine())
        self.assertEqual(wait['status'], 'needs_input')
        self.assertIn('新檔名', wait['question'])
        view = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, '另存為「雙語公告第二版.txt」', expected_fingerprint=view['fingerprint'])
        archive = create_backup(self.store.path, self.root / 'notice-terms.paibackup')['path']
        restore_backup(archive, self.root / 'notice-terms')
        restored = Store(self.root / 'notice-terms' / 'assistant.sqlite3')
        result = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][2]['observation'][prose_revision.MARK]['proposal'], {notice_terms.REUSE: 1})
        rendered = ('Check the evening service schedule and the specialty field before you make the blank '
                    'registration form for the night clinic available for download by staff only.')
        artifacts.rebuild(restored, self.sid, gid)
        target = artifacts.directory(restored, gid) / '雙語公告第二版.txt'
        self.assertEqual(target.read_bytes(), (self.prefix + rendered + '\r\n獨立正文。' + self.suffix).encode())
        self.assertEqual((artifacts.directory(restored, gid) / '雙語公告.txt').read_bytes(), old)
        with restored.connect() as db:
            self.assertEqual(artifacts.saved_delivery(db, self.sid, original, '公告.txt')[1], self.prefix + '獨立正文。' + self.suffix)
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.proposal.notice_terms_reuse_v1',2)
                WHERE goal_id=? AND sequence=3""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_notice_terms_withdrawal_waits_for_the_exact_field(self):
        source = '核對出口編號及集合區標記後，才可公開下載演練集合路線圖。'
        notes = [
            {'補充': '「演練集合路線圖」英譯用「the drill assembly map」。'},
            {'補充': '「集合區標記」英譯用「the assembly area signs」。'},
            {'補充': '撤回「集合區標記」的指定英譯。'},
            {'問題': notice_terms.question('集合區標記'), '回覆': 'perhaps the control point signs'},
        ]
        turn = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, '雙語公告.txt', 1,
                                        source, (0, len(source)), notes, [])
        proposed = turn.automatic_proposal()
        self.assertEqual(proposed, {notice_terms.QUESTION: '集合區標記'})
        self.assertIn('集合區標記', turn.step(proposed)[0]['args']['question'])
        notes.append({'問題': notice_terms.question('集合區標記'), '回覆': 'the assembly zone markers'})
        self.assertIsNone(turn.automatic_proposal())
        proposal = turn.model_proposal('{"phrase":"the exit numbers"}')
        result, _ = turn.step(proposal)
        self.assertIn('the exit numbers and the assembly zone markers', result['args']['content'])
        self.assertIn('the drill assembly map publicly available', result['args']['content'])
        conflict = {'補充': '「集合區標記」英譯用「the assembly zone signs」。'
                           '「集合區標記」英譯用「the gathering point markers」。'}
        notes.append(conflict)
        self.assertEqual(turn.automatic_proposal(), proposed)

    def test_notice_terms_unwritable_file_follows_normal_validation(self):
        self.prefix = '\ufeff核對可領時段與領取窗口後，才可公開下載證件領回表。\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「雙語公告.txt」。')
        self.issue('獨立正文。')
        Assistant(self.store, ScriptedEngine('可以續作。')).ask(self.sid, self.task)
        gid = self.create()
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        notes = ('「可領時段」英譯用「the after-hours pickup window」。'
                 '「領取窗口」英譯用「the pickup counter」。'
                 '「證件領回表」英譯用「the ID collection form」。')
        goal_guidance.save(self.store, self.sid, gid, notes, expected_fingerprint=view['fingerprint'])
        original_payload = artifacts.payload

        def check_size(name, content):
            if name == '雙語公告.txt':
                raise ValueError('檔案已達大小上限。')
            return original_payload(name, content)

        with patch.object(artifacts, 'payload', side_effect=check_size):
            result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=1)
        self.assertEqual(result['steps'][0]['action']['tool'], 'invalid')
        self.assertIn('檔案已達大小上限', result['steps'][0]['observation']['error'])
        self.assertFalse(result['artifacts'])

    def test_chat_pin_scoped_model_input_and_restored_delivery(self):
        old = self.issue()
        chat = Assistant(self.store, ScriptedEngine('已選取。'))
        answer = chat.ask(self.sid, self.task)
        self.issue('另一本週報。')
        gid = self.create()
        pin = autonomy.get_goal(self.store, self.sid, gid)['conversation_context'][issued_text.KEY]
        self.assertEqual((pin['answer_id'], pin['goal_id']), (answer['id'], old))
        source = artifacts.directory(self.store, old) / '公告.txt'
        source.write_bytes(b'changed disk copy')
        draft = '場地仍待確認，屆時我們會通知大家。'
        engine = ScriptedEngine(json.dumps({'replacement': draft}))
        result = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        self.assertEqual(result['steps'][0]['action']['tool'], 'write_artifact')
        prompt, = engine.prompts
        self.assertIn('一定會開，請到場！', prompt)
        for private in ('7713', '內部.json', '另一本週報'):
            self.assertNotIn(private, prompt)
        self.assertEqual(source.read_bytes(), b'changed disk copy')
        archive = self.root / 'written.paibackup'
        create_backup(self.store.path, archive)
        restored = self.root / 'restored'
        restore_backup(archive, restored)
        store = Store(restored / 'assistant.sqlite3')
        result = autonomy.run_goal(store, self.sid, gid, ScriptedEngine())
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual((artifacts.directory(store, gid) / '新公告.txt').read_bytes(),
                         (self.prefix + draft + self.suffix).encode())
        validate_database(store.path)
        with store.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                       '$.drafted_sentence_revision.proposal.replacement','內容被改') WHERE goal_id=? AND sequence=1""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(store.path)

    def test_question_reply_reaches_editor_and_missing_source_stays_missing(self):
        old = self.issue()
        gid = self.create()
        waiting = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine('{"question":"誰會通知？"}'))
        self.assertEqual(waiting['question'], '誰會通知？')
        view = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, '服務台會用簡訊通知。', expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine('{"replacement":"確認後服務台會以簡訊通知您。"}')
        self.assertEqual(autonomy.run_goal(self.store, self.sid, gid, engine)['status'], 'report_ready')
        self.assertIn('誰會通知？', engine.prompts[0])
        self.assertIn('服務台會用簡訊通知。', engine.prompts[0])
        validate_database(self.store.path)
        self.issue()
        gid = self.create()
        with self.store.connect() as db:
            db.execute('DELETE FROM autonomous_artifacts WHERE name=? AND goal_id!=?', ('公告.txt', old))
        result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine())
        self.assertEqual(result['status'], 'needs_input')
        self.assertFalse(result['artifacts'])

    def test_add_english_after_verified_line_using_chat_pin_and_restore(self):
        self.prefix = '\ufeff請等通知再出發。  \r\n'
        self.suffix = ''
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        for changed in (self.task + '同時改第二行。', self.task.replace('新增英文', '改成英文'),
                        self.task.replace('保留全部中文', '刪除全部中文'),
                        self.task.replace('新公告.txt', '公告.txt')):
            self.assertIsNone(prose_revision.translation_request(changed))
        old = self.issue('僅供工作人員的識別碼 Q-082。')
        assistant = Assistant(self.store, ScriptedEngine('可以建立雙語通知。'))
        answer = assistant.ask(self.sid, self.task)
        self.issue('較新的同名公告。')
        gid = self.create()
        pin = autonomy.get_goal(self.store, self.sid, gid)['conversation_context'][issued_text.KEY]
        self.assertEqual((pin['goal_id'], pin['answer_id']), (old, answer['id']))
        draft = 'Please wait for further notice before setting off.'
        engine = ScriptedEngine(json.dumps({'translation': draft}))
        result = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        self.assertEqual(result['steps'][0]['action']['tool'], 'write_artifact')
        prompt, = engine.prompts
        self.assertIn('請等通知再出發。', prompt)
        for private in ('Q-082', '7713', '較新的同名公告'):
            self.assertNotIn(private, prompt)
        archive = self.root / 'written.paibackup'
        create_backup(self.store.path, archive)
        restore_backup(archive, self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        result = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
        self.assertEqual(result['status'], 'report_ready')
        expected = '\ufeff請等通知再出發。  \r\n' + draft + '\r\n僅供工作人員的識別碼 Q-082。'
        self.assertEqual((artifacts.directory(restored, gid) / '新公告.txt').read_bytes(), expected.encode())
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                       '$.drafted_sentence_revision.proposal.translation','Changed text') WHERE goal_id=? AND sequence=1""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_duplicate_line_asks_and_understands_selection_without_rebuilding_original(self):
        self.prefix = '\ufeff請使用東門。 \r\n請由值班員登記。\n'
        self.suffix = ''
        self.task = ('請用剛才交付的「公告.txt」。中文全留，只在「請使用東門。」這一行下方新增英文。'
                     '另存為「新公告.txt」。')
        self.issue('請使用東門。')
        gid = self.create()
        result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine())
        self.assertEqual(result['status'], 'needs_input')
        self.assertIn('最後一行', result['question'])
        view = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, '最後一行。', expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine('{"translation":"Two\\nlines"}', '{"translation":"Please use the east entrance."}')
        result = autonomy.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        expected = self.prefix + '請使用東門。\nPlease use the east entrance.'
        self.assertEqual((artifacts.directory(self.store, gid) / '新公告.txt').read_bytes(), expected.encode())
        validate_database(self.store.path)

    def test_pending_access_reply_preserves_checked_terms_in_delivered_file(self):
        self.prefix = '\ufeff核對證件及時段後，才可依本次定案開放獨立工作間。 \t\r\n'
        self.suffix = '\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        self.issue('工作代號 B-3。')
        chat = Assistant(self.store, ScriptedEngine('已選取。'))
        chat.ask(self.sid, self.task)
        gid = self.create()
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '共同工作間已開放使用。',
                           expected_fingerprint=view['fingerprint'])
        waiting = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine())
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertIn('獨立工作間', waiting['question'])
        self.assertIn('核准使用申請', waiting['question'])
        archive = create_backup(self.store.path, self.root / 'waiting.paibackup')['path']
        restore_backup(archive, self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        view = goal_replies.snapshot(restored, self.sid, gid)
        goal_replies.save(restored, self.sid, gid, '只受理使用申請。',
                          expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine('{"translation":"Open the workroom."}',
                                '{"access_terms_v1":{"subject":"The private workroom","checks":"The ID and time slot"}}')
        result = autonomy.run_goal(restored, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual([s['action']['tool'] for s in result['steps']], ['ask', 'invalid', 'write_artifact', 'deliver'])
        self.assertIn('證件及時段', engine.prompts[0])
        self.assertNotIn('共同工作間', engine.prompts[0])
        self.assertNotIn('工作代號', engine.prompts[0])
        draft = 'Check the ID and time slot before you open applications to use the private workroom.'
        expected = self.prefix + draft + '\r\n工作代號 B-3。' + self.suffix
        self.assertEqual((artifacts.directory(restored, gid) / '新公告.txt').read_bytes(), expected.encode())
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                       '$.drafted_sentence_revision.proposal.access_terms_v1.checks','different check')
                       WHERE goal_id=? AND sequence=3""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_scoped_decision_supersedes_in_order_and_leaves_unhandled_context_intact(self):
        line = '需核對工作編號及可用時段，才可依本次定案處理短時工作桌。'
        opening = '短時工作桌已正式定案開放實際使用。'
        approval = '正式更正：短時工作桌核准使用申請。'
        withdrawal = '短時工作桌本次定案已撤回。'

        def lookup(*notes):
            return access_translation.decision(line, [{'補充': note} for note in notes])

        self.assertEqual(lookup(opening, '長時工作桌已開放使用。').phase, 'use')
        self.assertIsNone(lookup(approval, '工作桌已開放使用。'))
        self.assertEqual(lookup(opening, approval).phase, 'approve')
        self.assertIsNone(lookup(opening + approval).phase)
        self.assertIsNone(lookup(opening, withdrawal).phase)
        self.assertIsNone(lookup(opening, '僅預覽「短時工作桌已正式定案核准使用申請」這句。'))
        self.assertIsNone(lookup(opening, '短時工作桌週五開放，限制每次 30 分鐘。'))
        self.assertIsNone(access_translation.decision(line, [{'問題': '請問今天如何交件？', '回覆': '只受理使用申請。'}]))

    def test_retries_date_for_time_and_restores_two_individual_checks(self):
        self.prefix = '\ufeff核對防塵罩清冊代號及展期結束時間後，才可依本次定案開放展品防塵罩收回盒。 \t\r\n'
        self.suffix = '\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        self.issue('獨立正文 L-128。')
        Assistant(self.store, ScriptedEngine('已選取公告。')).ask(self.sid, self.task)
        gid = self.create()
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '展品防塵罩收回盒已正式定案開放實際使用。',
                           expected_fingerprint=view['fingerprint'])
        first = 'the dust cover register code'
        subject = 'the exhibit dust cover return box'
        wrong = json.dumps({'access_terms_v1': {'subject': subject, 'checks': first + ' and the exhibition end date'}})
        engine = ScriptedEngine(wrong)
        result = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        self.assertEqual([s['action']['tool'] for s in result['steps']], ['invalid'])
        self.assertFalse(result['artifacts'])
        self.assertIn('展期結束時間', engine.prompts[0])
        self.assertNotIn('獨立正文', engine.prompts[0])
        origin = result['steps'][0]['observation'][prose_revision.MARK]
        self.assertEqual(origin['proposal']['access_terms_v2']['subject'], subject)
        archive = create_backup(self.store.path, self.root / 'pending.paibackup')['path']
        restore_backup(archive, self.root / 'pending')
        restored = Store(self.root / 'pending' / 'assistant.sqlite3')

        engine = ScriptedEngine('{"phrase":"the exhibition end date"}', '{"phrase":"the exhibition end time"}')
        written = autonomy.run_goal(restored, self.sid, gid, engine, max_steps=2)
        self.assertEqual([s['action']['tool'] for s in written['steps']], ['invalid', 'invalid', 'write_artifact'])
        self.assertEqual(len(engine.prompts), 2)
        for prompt in engine.prompts:
            self.assertIn('展期結束時間', prompt)
            self.assertNotIn('防塵罩清冊代號', prompt)
            self.assertNotIn(subject, prompt)
        repair = written['steps'][-1]['observation'][prose_revision.MARK]['proposal']['access_term_repair_v1']
        self.assertEqual(repair, {'step': 1, 'phrase': 'the exhibition end time'})
        archive = create_backup(restored.path, self.root / 'checked.paibackup')['path']
        restore_backup(archive, self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        result = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
        self.assertEqual(result['status'], 'report_ready')
        draft = f'Check {first} and the exhibition end time before you open {subject} for actual use.'
        expected = self.prefix + draft + '\r\n獨立正文 L-128。' + self.suffix
        self.assertEqual((artifacts.directory(restored, gid) / '新公告.txt').read_bytes(), expected.encode())
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.proposal.access_term_repair_v1.step',2)
                WHERE goal_id=? AND sequence=3""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_reuse_requires_the_same_checked_fields_and_a_confirmed_phase(self):
        source = '核對參觀證編號及觀景區開始時間後，才可依本次定案開放戶外觀景台。'
        notes = [{'補充': '戶外觀景台已正式定案開放實際使用。'}]
        proposal = {'access_terms_v2': {'subject': 'the outdoor viewing deck',
                                        'checks': ['the pass number', 'the opening date']}}
        turn = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, '公告.txt', 1,
                                        source, (0, len(source)), notes, [])
        _, error = turn.repair_failure(proposal)
        turn.prior.append({'action': {'tool': 'invalid'}, 'observation': {'error': error,
                           'error_phase': 'validation', prose_revision.MARK: turn.mark(proposal)}})
        self.assertEqual(turn.pending_repair(), 1)
        both_wrong = {'access_terms_v2': {'subject': 'the outdoor viewing deck', 'checks': ['the pass', 'the opening date']}}
        self.assertIsNone(turn.repair_failure(both_wrong))
        turn.notes = notes + [{'補充': '正式更正：戶外觀景台核准使用申請。'}]
        self.assertIsNone(turn.pending_repair(allow_carried=False))
        self.assertEqual(turn.pending_repair(), 1)
        self.assertIn('觀景區開始時間', turn.delivery_prompt())
        self.assertNotIn('參觀證編號', turn.delivery_prompt())
        turn.notes = notes + [{'補充': '保留觀景區開始時間，參觀證編號改成門票號碼。'}]
        self.assertIsNone(turn.pending_repair())
        turn.notes = notes + [{'補充': '戶外觀景台本次定案已撤回。'}]
        self.assertIsNone(turn.pending_repair())
        action, _ = turn.step(turn.automatic_proposal())
        self.assertEqual(action['args']['question'], access_translation.question('戶外觀景台'))

    def test_resume_only_failed_notice_phrase_after_phase_and_filename_changes(self):
        source = '核對參觀證編號及觀景區開始時間後，才可依本次定案開放戶外觀景台。'
        self.prefix = f'\ufeff{source} \t\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        original = self.issue('獨立附註。')
        Assistant(self.store, ScriptedEngine('已選取公告。')).ask(self.sid, self.task)
        gid = self.create()

        def supplement(store, content):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])

        supplement(self.store, '戶外觀景台已正式定案開放實際使用。')
        proposal = {access_translation.CHECKED_TERMS: {'subject': 'the outdoor viewing deck',
                    'checks': ['the visitor pass number', 'the viewing area opening date']}}
        before = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(json.dumps(proposal)), max_steps=1)
        self.assertEqual(before['steps'][0]['action']['tool'], 'invalid')
        self.assertEqual(before['steps'][0]['observation'][prose_revision.MARK]['proposal'], proposal)
        archive = create_backup(self.store.path, self.root / 'before.paibackup')['path']

        def resume(folder):
            restore_backup(archive, self.root / folder)
            store = Store(self.root / folder / 'assistant.sqlite3')
            supplement(store, '長時工作桌已開放使用。')
            supplement(store, '正式更正：戶外觀景台核准使用申請。')
            supplement(store, '另存為「核准公告.txt」。')
            return store

        prior_behavior = resume('legacy')
        legacy_model = ScriptedEngine(json.dumps({'translation':
            'Check the visitor pass number and the viewing area opening time '
            'before you approve applications to use the outdoor viewing deck.'}))
        original_pending = prose_revision.Revision.pending_repair
        with (patch.object(prose_revision.Revision, 'pending_repair',
                           lambda turn, **_: original_pending(turn, allow_carried=False)),
              patch.object(prose_revision.Revision, 'active_access', prose_revision.Revision.access_decision)):
            legacy = autonomy.run_goal(prior_behavior, self.sid, gid, legacy_model, max_steps=1)
        self.assertEqual(legacy['steps'][-1]['action']['tool'], 'write_artifact')
        self.assertIn(source, legacy_model.prompts[0])

        resumed = resume('pending')
        engine = ScriptedEngine('{"phrase":"the viewing area opening time"}')
        draft = autonomy.run_goal(resumed, self.sid, gid, engine, max_steps=1)
        self.assertEqual([s['action']['tool'] for s in draft['steps']], ['invalid', 'write_artifact'])
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('觀景區開始時間', engine.prompts[0])
        for term in ('參觀證編號', '戶外觀景台', '長時工作桌', '獨立附註'):
            self.assertNotIn(term, engine.prompts[0])
        proof = draft['steps'][-1]['observation'][prose_revision.MARK]['proposal']
        self.assertEqual(proof, {access_translation.CARRIED_TERM: {'step': 1, 'phrase': 'the viewing area opening time'}})
        self.assertEqual(draft['steps'][-1]['action'], legacy['steps'][-1]['action'])

        checked = create_backup(resumed.path, self.root / 'draft.paibackup')['path']
        restore_backup(checked, self.root / 'delivered')
        restored = Store(self.root / 'delivered' / 'assistant.sqlite3')
        engine = ScriptedEngine()
        result = autonomy.run_goal(restored, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(engine.prompts, [])
        expected = (self.prefix + 'Check the visitor pass number and the viewing area opening time '
                    'before you approve applications to use the outdoor viewing deck.'
                    + '\r\n獨立附註。' + self.suffix)
        self.assertEqual((artifacts.directory(restored, gid) / '核准公告.txt').read_bytes(), expected.encode())
        with restored.connect() as db:
            self.assertEqual(artifacts.saved_delivery(db, self.sid, original, '公告.txt')[1],
                             self.prefix + '獨立附註。' + self.suffix)
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.proposal.access_term_repair_v2.step',2)
                WHERE goal_id=? AND sequence=2""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)
        validate_database(prior_behavior.path)

    def test_withdrawn_phase_and_standalone_rename_pause_then_resume_phrase(self):
        self.prefix = ('\ufeff核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。 \t\r\n')
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        self.issue('附註 R-41。')
        gid = self.create()

        def add(store, content):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])

        add(self.store, '湖畔閱覽室已正式定案開放實際使用。')
        original = {access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
                    'checks': ['the badge number', 'the entry start date']}}
        before = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(json.dumps(original)), max_steps=1)
        self.assertEqual(before['steps'][0]['action']['tool'], 'invalid')
        self.assertEqual(before['steps'][0]['observation'][prose_revision.MARK]['proposal'], original)
        add(self.store, '湖畔閱覽室本次定案已撤回。')
        add(self.store, '另存為「申請公告.txt」。')
        add(self.store, '湖畔自修室已開放使用。')

        archive = create_backup(self.store.path, self.root / 'withdrawn.paibackup')['path']
        restore_backup(archive, self.root / 'control')
        control = Store(self.root / 'control' / 'assistant.sqlite3')
        old_model = ScriptedEngine('{"translation":"Check the badge number and the entry start time before '
                                   'you open the lakeside reading room for actual use."}')
        with patch.object(prose_revision.Revision, 'active_access', prose_revision.Revision.access_decision):
            old = autonomy.run_goal(control, self.sid, gid, old_model, max_steps=1)
        self.assertEqual(old['steps'][-1]['action']['tool'], 'write_artifact')
        self.assertIn('開放湖畔閱覽室', old_model.prompts[0])

        engine = ScriptedEngine()
        waiting = autonomy.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual(waiting['question'], access_translation.question('湖畔閱覽室'))
        self.assertEqual(engine.prompts, [])
        self.assertFalse(waiting['artifacts'])
        archive = create_backup(self.store.path, self.root / 'waiting.paibackup')['path']
        restore_backup(archive, self.root / 'replied')
        restored = Store(self.root / 'replied' / 'assistant.sqlite3')
        view = goal_replies.snapshot(restored, self.sid, gid)
        goal_replies.save(restored, self.sid, gid, '只受理使用申請。', expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine('{"phrase":"the entry start time"}')
        done = autonomy.run_goal(restored, self.sid, gid, engine)
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual([s['action']['tool'] for s in done['steps']], ['invalid', 'ask', 'write_artifact', 'deliver'])
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('入場開始時間', engine.prompts[0])
        for term in ('識別證編號', '湖畔閱覽室', '湖畔自修室'):
            self.assertNotIn(term, engine.prompts[0])
        proof = done['steps'][2]['observation'][prose_revision.MARK]['proposal']
        self.assertEqual(proof, {access_translation.CARRIED_TERM: {'step': 1, 'phrase': 'the entry start time'}})

        archive = create_backup(restored.path, self.root / 'final.paibackup')['path']
        restore_backup(archive, self.root / 'final')
        final = Store(self.root / 'final' / 'assistant.sqlite3')
        artifacts.rebuild(final, self.sid, gid)
        expected = (self.prefix + 'Check the badge number and the entry start time before you '
                    'open applications to use the lakeside reading room.\r\n附註 R-41。' + self.suffix)
        self.assertEqual((artifacts.directory(final, gid) / '申請公告.txt').read_bytes(), expected.encode())
        validate_database(control.path)
        with final.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.proposal.access_question_v2',0)
                WHERE goal_id=? AND sequence=2""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(final.path)

    def test_renamed_access_notice_retries_a_bad_first_translation_and_rechecks_a_changed_line(self):
        line = '核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。'
        second = '核對門票序號及展覽開始日期後，才可依本次定案開放河景小展間。'
        notes = [{'補充': '另存為「更正公告.txt」。'}, {'補充': '湖畔閱覽室已正式定案開放實際使用。'}]
        body = line + '\n' + second
        turn = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, '更正公告.txt', '第一行',
                                        body, (0, len(line)), notes, [])
        raw = {access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
                    'checks': ['the badge number', 'the entry start date']}}
        with self.assertRaises(ValueError):
            turn.model_proposal(json.dumps({access_translation.SCOPED_TERMS: raw}))
        proposal = turn.model_proposal(json.dumps(raw))
        self.assertEqual(proposal, {access_translation.SCOPED_TERMS: raw})
        _, error = turn.repair_failure(proposal)
        turn.prior.append({'action': {'tool': 'invalid'}, 'observation': {'error': error,
                           'error_phase': 'validation', prose_revision.MARK: turn.mark(proposal)}})
        self.assertEqual(turn.pending_repair(), 1)
        self.assertIn('入場開始時間', turn.delivery_prompt())
        fix = turn.model_proposal('{"phrase":"the entry start time"}')
        action, _ = turn.step(fix, replay=True)
        self.assertIn('before you open the lakeside reading room for actual use.', action['args']['content'])
        with self.assertRaises(ValueError):
            turn.step({access_translation.SCOPED_TERMS: {access_translation.CHECKED_TERMS: {
                'subject': 'the lakeside reading room', 'checks': ['the badge number', 'the entry start time']}}},
                replay=True)

        moved = replace(turn, position='最後一行', bounds=(len(line) + 1, len(body)),
                        notes=notes + [{'補充': '請用最後一行。'}])
        self.assertIsNone(moved.pending_repair())
        self.assertIn(second, moved.delivery_prompt())
        with self.assertRaises(ValueError):
            moved.step(fix, replay=True)

    def test_compound_withdrawal_and_filename_resume_from_the_same_saved_phrase(self):
        self.prefix = '\ufeff核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。 \t\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        self.issue('附註 R-41。')
        gid = self.create()

        def supplement(store, text):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, text, expected_fingerprint=view['fingerprint'])

        supplement(self.store, '湖畔閱覽室已正式定案開放實際使用。')
        bad = {access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
               'checks': ['the badge number', 'the entry start date']}}
        initial = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(json.dumps(bad)), max_steps=1)
        self.assertEqual(initial['steps'][0]['action']['tool'], 'invalid')
        frozen = create_backup(self.store.path, self.root / 'before.paibackup')['path']
        withdraw = '湖畔閱覽室本次定案已撤回'
        rename = '請另存為「新申請公告.txt」'
        draft = ('Check the badge number and the entry start time before you '
                 'open applications to use the lakeside reading room.')
        expected = (self.prefix + draft + '\r\n附註 R-41。' + self.suffix).encode()

        restore_backup(frozen, self.root / 'old')
        old = Store(self.root / 'old' / 'assistant.sqlite3')
        supplement(old, withdraw + '。' + rename)
        legacy = issued_text.prepare_editor
        with patch.object(issued_text, 'prepare_editor', side_effect=lambda *args: legacy(*args, compound=False)):
            result = autonomy.run_goal(old, self.sid, gid, ScriptedEngine('{"translation":"Open the room."}'))
        self.assertEqual(result['status'], 'report_ready')
        control = create_backup(old.path, self.root / 'old.paibackup')['path']
        restore_backup(control, self.root / 'old-restored')
        store = Store(self.root / 'old-restored' / 'assistant.sqlite3')
        artifacts.rebuild(store, self.sid, gid)
        self.assertIn(b'Open the room.', (artifacts.directory(store, gid) / '新公告.txt').read_bytes())

        variants = [(separator, pair) for separator in ('。', '；', '，', '\n')
                    for pair in ((withdraw, rename), (rename, withdraw))]
        for index, (separator, parts) in enumerate(variants):
            with self.subTest(separator=separator, first=parts[0]):
                folder = self.root / f'case-{index}'
                restore_backup(frozen, folder)
                store = Store(folder / 'assistant.sqlite3')
                supplement(store, separator.join(parts) + '。')
                engine = ScriptedEngine()
                waiting = autonomy.run_goal(store, self.sid, gid, engine)
                self.assertEqual(waiting['status'], 'needs_input')
                self.assertEqual(waiting['question'], access_translation.question('湖畔閱覽室'))
                self.assertFalse(waiting['artifacts'])
                self.assertFalse(engine.prompts)
                stamp = waiting['steps'][-1]['observation'][prose_revision.MARK]
                self.assertTrue(prose_revision.uses_compound_notes(stamp))
                archive = create_backup(store.path, folder / 'waiting.paibackup')['path']
                restore_backup(archive, folder / 'resumed')
                resumed = Store(folder / 'resumed' / 'assistant.sqlite3')
                view = goal_replies.snapshot(resumed, self.sid, gid)
                destination = '正式申請公告.txt' if index == 0 else '新申請公告.txt'
                answer = '只受理使用申請，另存為「正式申請公告.txt」。' if index == 0 else '只受理使用申請。'
                goal_replies.save(resumed, self.sid, gid, answer, expected_fingerprint=view['fingerprint'])
                engine = ScriptedEngine('{"phrase":"the entry start time"}')
                done = autonomy.run_goal(resumed, self.sid, gid, engine)
                self.assertEqual(done['status'], 'report_ready')
                self.assertEqual(len(engine.prompts), 1)
                self.assertIn('入場開始時間', engine.prompts[0])
                self.assertNotIn('識別證編號', engine.prompts[0])
                self.assertNotIn('湖畔閱覽室', engine.prompts[0])
                archive = create_backup(resumed.path, folder / 'done.paibackup')['path']
                restore_backup(archive, folder / 'final')
                final = Store(folder / 'final' / 'assistant.sqlite3')
                artifacts.rebuild(final, self.sid, gid)
                output = artifacts.directory(final, gid) / destination
                self.assertEqual(output.read_bytes(), expected)
                if index == 0:
                    with final.connect() as db:
                        db.execute("""UPDATE autonomous_steps SET observation_json=json_remove(
                            observation_json,'$.drafted_sentence_revision.translation_instructions')
                            WHERE goal_id=? AND sequence=3""", (gid,))
                    with self.assertRaises(ValueError):
                        validate_database(final.path)

    def test_compound_instructions_apply_only_exact_names_and_current_source(self):
        self.prefix = '\ufeff核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。 \t\r\n'
        last = '核對門票序號及展覽開始日期後，才可依本次定案開放河景小展間。'
        task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                '另存為「新公告.txt」。')
        pin = {'mode': prose_revision.TRANSLATION, 'name': '公告.txt'}
        body = self.prefix + last + self.suffix

        def prepare(*notes):
            guidance = [{'notes_start': i, 'steps_seen': 0, 'content': text} for i, text in enumerate(notes)]
            return prose_revision.prepare(task, pin, body, [], guidance, [])

        old = '湖畔閱覽室已正式定案開放實際使用。'
        moved = prepare(old, '請用最後一行；另存為「新展間.txt」；河景小展間已正式定案核准使用申請。')
        self.assertEqual(moved.translation_source(), last + '\t')
        self.assertEqual(moved.destination, '新展間.txt')
        self.assertEqual(moved.active_access().phase, 'approve')
        self.assertNotIn('湖畔閱覽室', moved.delivery_prompt())
        self.assertIn('展覽開始日期', moved.delivery_prompt())
        values = {access_translation.CHECKED_TERMS: {'subject': 'the riverside gallery',
                  'checks': ['the ticket serial number', 'the exhibition start date']}}
        written, _ = moved.step(moved.model_proposal(json.dumps(values)))
        self.assertTrue(written['args']['content'].startswith(body))
        self.assertIn('approve applications to use the riverside gallery', written['args']['content'])

        conflict = prepare(old, '另存為「甲.txt」，另存為「乙.txt」。')
        action, _ = conflict.step()
        self.assertIn('有效的 TXT 檔名', action['args']['question'])
        invalid = prepare(old, '湖畔閱覽室本次定案已撤回，另存為「申請，公告.txt」。')
        action, _ = invalid.step()
        self.assertIn('有效的 TXT 檔名', action['args']['question'])
        ambiguous = prepare(old, '請用第一行；請用最後一行；另存為「其他.txt」。')
        action, _ = ambiguous.step()
        self.assertIn('唯一的指定原文行', action['args']['question'])
        held = prepare(old, '先不要翻譯；另存為「其他.txt」。')
        action, _ = held.step()
        self.assertIn('暫緩', action['args']['question'])
        quoted = prepare(old, '示例是「另存為『其他.txt』」，只供參考。')
        self.assertEqual(quoted.destination, '新公告.txt')
        self.assertFalse(quoted.compound_notes)
        conditional = prepare(old, '如果湖畔閱覽室的定案已撤回，另存為「其他.txt」。')
        self.assertEqual(conditional.destination, '新公告.txt')
        self.assertFalse(conditional.compound_notes)
        kept = prepare(old, '保留全部中文，湖畔閱覽室本次定案已撤回，另存為「其他.txt」。')
        self.assertEqual(kept.destination, '其他.txt')
        self.assertIsNone(kept.active_access().phase)

    def test_exact_notice_rewrite_rechecks_fields_and_preserves_same_subject_approval(self):
        source = '核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。'
        revised = '核對臨時證條碼及預約開始日期後，才可依本次定案開放湖畔閱覽室。'
        self.prefix = '\ufeff \t' + source + ' \t\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        original = self.issue('附註 R-41。')
        gid = self.create()

        def add(store, content):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])

        add(self.store, '湖畔閱覽室已正式定案核准使用申請。')
        bad = {access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
               'checks': ['the badge number', 'the entry start date']}}
        before = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(json.dumps(bad)), max_steps=1)
        self.assertEqual(before['steps'][0]['action']['tool'], 'invalid')
        add(self.store, f'把原句改成「{revised}」；另存為「改寫公告.txt」。')
        archive = create_backup(self.store.path, self.root / 'before.paibackup')['path']
        restore_backup(archive, self.root / 'control')
        control = Store(self.root / 'control' / 'assistant.sqlite3')
        legacy = issued_text.prepare_editor
        with patch.object(issued_text, 'prepare_editor', side_effect=lambda *args: legacy(*args, rewrite=False)):
            old = autonomy.run_goal(control, self.sid, gid, ScriptedEngine('{"translation":"Old text."}'))
        self.assertEqual(old['status'], 'report_ready')
        validate_database(control.path)
        self.assertEqual((artifacts.directory(control, gid) / '改寫公告.txt').read_bytes(),
                         (self.prefix + 'Old text.\r\n附註 R-41。' + self.suffix).encode())

        values = {access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
                  'checks': ['the temporary pass barcode', 'the appointment start date']}}
        engine = ScriptedEngine(json.dumps(values))
        result = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        self.assertEqual(result['steps'][-1]['action']['tool'], 'write_artifact')
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('臨時證條碼', engine.prompts[0])
        self.assertIn('預約開始日期', engine.prompts[0])
        self.assertNotIn('入場開始時間', engine.prompts[0])
        self.assertNotIn('識別證編號', engine.prompts[0])
        proof = result['steps'][-1]['observation'][prose_revision.MARK]
        self.assertTrue(prose_revision.uses_rewrite_notes(proof))
        self.assertEqual(proof['selected'], revised)
        archive = create_backup(self.store.path, self.root / 'written.paibackup')['path']
        restore_backup(archive, self.root / 'written')
        restored = Store(self.root / 'written' / 'assistant.sqlite3')
        engine = ScriptedEngine()
        result = autonomy.run_goal(restored, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertFalse(engine.prompts)
        artifacts.rebuild(restored, self.sid, gid)
        expected = ('\ufeff \t' + revised + ' \t\r\nCheck the temporary pass barcode and the appointment start date '
                    'before you approve applications to use the lakeside reading room.\r\n附註 R-41。' + self.suffix)
        self.assertEqual((artifacts.directory(restored, gid) / '改寫公告.txt').read_bytes(), expected.encode())
        with restored.connect() as db:
            self.assertEqual(artifacts.saved_delivery(db, self.sid, original, '公告.txt')[1],
                             self.prefix + '附註 R-41。' + self.suffix)
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.selected','其他句子。') WHERE goal_id=? AND sequence=2""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_rewrite_requires_whole_line_and_new_subject_decision(self):
        self.prefix = '\ufeff核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。\r\n'
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「新公告.txt」。')
        self.issue('附註。')
        gid = self.create()
        for value in ('湖畔閱覽室已正式定案開放實際使用。', '把原句改成「門票。日期。」；另存為「新展間.txt」。'):
            view = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, value, expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine()
        waiting = autonomy.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(waiting['question'], prose_revision.REWRITE_QUESTION)
        self.assertFalse(engine.prompts)
        archive = create_backup(self.store.path, self.root / 'waiting.paibackup')['path']
        restore_backup(archive, self.root / 'resumed')
        resumed = Store(self.root / 'resumed' / 'assistant.sqlite3')
        line = '核對門票序號及展覽開始日期後，才可依本次定案開放河景小展間。'
        view = goal_replies.snapshot(resumed, self.sid, gid)
        goal_replies.save(resumed, self.sid, gid, line, expected_fingerprint=view['fingerprint'])
        waiting = autonomy.run_goal(resumed, self.sid, gid, engine)
        self.assertEqual(waiting['question'], access_translation.question('河景小展間'))
        self.assertFalse(waiting['artifacts'])
        self.assertFalse(engine.prompts)
        view = goal_replies.snapshot(resumed, self.sid, gid)
        goal_replies.save(resumed, self.sid, gid, '只受理使用申請。', expected_fingerprint=view['fingerprint'])
        values = {access_translation.CHECKED_TERMS: {'subject': 'the riverside gallery',
                  'checks': ['the ticket serial number', 'the exhibition start date']}}
        engine = ScriptedEngine(json.dumps(values))
        result = autonomy.run_goal(resumed, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertIn('門票序號', engine.prompts[0])
        self.assertNotIn('湖畔閱覽室', engine.prompts[0])
        expected = ('\ufeff' + line + '\r\nCheck the ticket serial number and the exhibition start date '
                    'before you open applications to use the riverside gallery.\r\n附註。' + self.suffix)
        artifacts.rebuild(resumed, self.sid, gid)
        self.assertEqual((artifacts.directory(resumed, gid) / '新展間.txt').read_bytes(), expected.encode())
        validate_database(resumed.path)

    def test_rewrite_distinguishes_old_withdrawal_same_subject_and_new_subject(self):
        body = '\ufeff核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。\r\n'
        task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                '另存為「新公告.txt」。')
        pin = {'mode': prose_revision.TRANSLATION, 'name': '公告.txt'}
        approval = {'補充': '湖畔閱覽室已正式定案核准使用申請。'}
        updated = '核對臨時證條碼及預約開始日期後，才可依本次定案開放湖畔閱覽室。'
        new_subject = '核對門票序號及展覽開始日期後，才可依本次定案開放河景小展間。'

        def prepare(line, *decisions):
            note = '；'.join((f'把原句改成「{line}」', *decisions, '另存為「新通知.txt」。'))
            return prose_revision.prepare_notes(task, pin, body, [approval, {'補充': note}], [],
                                                compound=True, rewrite=True)

        old_withdrawn = '湖畔閱覽室本次定案已撤回'
        retained = prepare(updated, old_withdrawn)
        self.assertIsNone(retained.active_access().phase)
        self.assertEqual(retained.step(retained.automatic_proposal())[0]['args']['question'],
                         access_translation.question('湖畔閱覽室'))
        adopted = prepare(new_subject, old_withdrawn, '河景小展間已正式定案核准使用申請')
        self.assertEqual(adopted.active_access().phase, 'approve')
        self.assertIn('門票序號', adopted.delivery_prompt())
        self.assertNotIn('湖畔閱覽室', adopted.delivery_prompt())
        waiting = prepare(new_subject, old_withdrawn)
        self.assertIsNone(waiting.active_access().phase)
        self.assertEqual(waiting.step(waiting.automatic_proposal())[0]['args']['question'],
                         access_translation.question('河景小展間'))
        incomplete = {'補充': '另存為「新通知.txt」；把原句改成「核對日期。'}
        waiting = prose_revision.prepare_notes(task, pin, body, [approval, incomplete], [], compound=True, rewrite=True)
        self.assertEqual(waiting.step()[0]['args']['question'], prose_revision.REWRITE_QUESTION)

    def test_update_delivered_bilingual_line_saves_both_versions_and_preserves_other_lines(self):
        source = '核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。'
        revised = '核對臨時證條碼及預約開始日期後，才可依本次定案開放湖畔閱覽室。'
        old_english = ('Check the badge number and the entry start time before you '
                       'approve applications to use the lakeside reading room.')
        new_english = ('Check the temporary pass barcode and the appointment start date before you '
                       'approve applications to use the lakeside reading room.')
        self.prefix = '\ufeff \t' + source + ' \t\r\n'
        tail = '附註。\r\n' + old_english
        self.issue(tail)
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「初版公告.txt」。')
        first = self.create()

        def add(store, gid, content):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])

        add(self.store, first, '湖畔閱覽室已正式定案核准使用申請。')
        initial = {access_translation.TERMS: {'subject': 'the lakeside reading room',
                   'checks': 'the badge number and the entry start time'}}
        result = autonomy.run_goal(self.store, self.sid, first, ScriptedEngine(json.dumps(initial)))
        self.assertEqual(result['status'], 'report_ready')
        first_bytes = (self.prefix + old_english + '\r\n' + tail + self.suffix).encode()
        self.assertEqual((artifacts.directory(self.store, first) / '初版公告.txt').read_bytes(), first_bytes)

        self.task = ('請用剛才交付的「初版公告.txt」。只更新第一行下方的英文。'
                     f'把原句改成「{revised}」。其他內容照舊。另存為「第二版公告.txt」。')
        Assistant(self.store, ScriptedEngine('會更新原有英譯。')).ask(self.sid, self.task)
        second = self.create()
        next_terms = {access_translation.TERMS: {'subject': 'the lakeside reading room',
                      'checks': 'the temporary pass barcode and the appointment start date'}}
        engine = ScriptedEngine(json.dumps(next_terms))
        draft = autonomy.run_goal(self.store, self.sid, second, engine, max_steps=1)
        self.assertEqual(draft['steps'][-1]['action']['tool'], 'write_artifact')
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('預約開始日期', engine.prompts[0])
        for old in ('入場開始時間', '識別證編號', old_english):
            self.assertNotIn(old, engine.prompts[0])

        archive = create_backup(self.store.path, self.root / 'written.paibackup')['path']
        restore_backup(archive, self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        off = ScriptedEngine()
        result = autonomy.run_goal(restored, self.sid, second, off)
        self.assertEqual(result['status'], 'report_ready')
        self.assertFalse(off.prompts)
        artifacts.rebuild(restored, self.sid, first)
        artifacts.rebuild(restored, self.sid, second)
        second_bytes = ('\ufeff \t' + revised + ' \t\r\n' + new_english + '\r\n' + tail + self.suffix).encode()
        self.assertEqual((artifacts.directory(restored, first) / '初版公告.txt').read_bytes(), first_bytes)
        self.assertEqual((artifacts.directory(restored, second) / '第二版公告.txt').read_bytes(), second_bytes)

        # The second delivery is itself a usable input, while the named first version remains selectable.
        followup = self.task.replace('初版公告', '第二版公告').replace('另存為「第二版公告', '另存為「第三版公告')
        followup = followup.replace(f'把原句改成「{revised}」。', '')
        third = autonomy.create_goal(restored, self.sid, followup, file_delivery=True, from_chat=True)
        outcome = autonomy.run_goal(restored, self.sid, third, ScriptedEngine(json.dumps(next_terms)))
        self.assertEqual(outcome['status'], 'report_ready')
        self.assertEqual((artifacts.directory(restored, third) / '第三版公告.txt').read_bytes(), second_bytes)
        with restored.connect() as db:
            self.assertEqual(issued_text.lookup(db, self.sid, self.task)['goal_id'], first)
        different = followup.replace('另存為', '把原句改成「核對門票序號及展覽開始日期後，才可依本次定案開放河景小展間。」。另存為')
        changed = autonomy.create_goal(restored, self.sid, different, file_delivery=True, from_chat=True)
        waiting = autonomy.run_goal(restored, self.sid, changed, off)
        self.assertEqual(waiting['question'], access_translation.question('河景小展間'))
        self.assertFalse(off.prompts)
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.confirmed_phase','use') WHERE goal_id=? AND sequence=2""", (second,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_update_bilingual_delivery_clarifies_unverified_english_or_line(self):
        self.prefix = '\ufeff請使用東門。\r\n'
        self.issue('入口處有人值班。')
        task = '請用剛才交付的「公告.txt」。只更新第一行下方的英文。另存為「更新公告.txt」。'
        missing = autonomy.create_goal(self.store, self.sid, task, file_delivery=True, from_chat=True)
        off = ScriptedEngine()
        result = autonomy.run_goal(self.store, self.sid, missing, off)
        self.assertEqual(result['status'], 'needs_input')
        self.assertIn('無法核對', result['question'])
        self.assertFalse(off.prompts)
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「初版公告.txt」。')
        first = self.create()
        autonomy.run_goal(self.store, self.sid, first, ScriptedEngine('{"translation":"Please use the east entrance."}'))
        wrong = task.replace('公告.txt', '初版公告.txt', 1).replace('第一行', '最後一行')
        gid = autonomy.create_goal(self.store, self.sid, wrong, file_delivery=True, from_chat=True)
        result = autonomy.run_goal(self.store, self.sid, gid, off)
        self.assertEqual(result['status'], 'needs_input')
        self.assertIn('已有英譯', result['question'])
        self.assertFalse(result['artifacts'])
        self.assertFalse(off.prompts)
        same = task.replace('「公告.txt」', '「初版公告.txt」').replace('更新公告.txt', '初版公告.txt')
        for request in (same, same.split('另存為')[0]):
            with self.subTest(request=request):
                gid = autonomy.create_goal(self.store, self.sid, request, file_delivery=True, from_chat=True)
                wait = autonomy.run_goal(self.store, self.sid, gid, off)
                self.assertIn('有效的 TXT 檔名', wait['question'])
                self.assertFalse(off.prompts)
        view = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, '另存為「更新公告.txt」。', expected_fingerprint=view['fingerprint'])
        updated = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine('{"translation":"Use the east gate."}'))
        self.assertEqual(updated['status'], 'report_ready')
        path = artifacts.directory(self.store, gid) / '更新公告.txt'
        expected = self.prefix + 'Use the east gate.\r\n入口處有人值班。' + self.suffix
        self.assertEqual(path.read_bytes(), expected.encode())
        validate_database(self.store.path)

    def test_update_bilingual_delivery_keeps_rewrite_and_phase_when_clarifying_line(self):
        self.prefix = '\ufeff核對識別證編號及入場開始時間後，才可依本次定案開放湖畔閱覽室。\r\n'
        self.issue('其他附註。')
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「第一版.txt」。')
        parent = self.create()
        view = goal_guidance.snapshot(self.store, self.sid, parent)
        goal_guidance.save(self.store, self.sid, parent, '湖畔閱覽室已正式定案核准使用申請。',
                           expected_fingerprint=view['fingerprint'])
        initial = {access_translation.TERMS: {'subject': 'the lakeside reading room',
                   'checks': 'the badge number and the entry start time'}}
        result = autonomy.run_goal(self.store, self.sid, parent, ScriptedEngine(json.dumps(initial)))
        self.assertEqual(result['status'], 'report_ready')
        original = (artifacts.directory(self.store, parent) / '第一版.txt').read_bytes()
        revised = '核對臨時證條碼及預約開始日期後，才可依本次定案開放湖畔閱覽室。'
        task = ('請用剛才交付的「第一版.txt」。只更新最後一行下方的英文。'
                f'把原句改成「{revised}」。其他內容照舊。')
        gid = autonomy.create_goal(self.store, self.sid, task, file_delivery=True, from_chat=True)
        frozen = create_backup(self.store.path, self.root / 'before.paibackup')['path']
        restore_backup(frozen, self.root / 'control')
        control = Store(self.root / 'control' / 'assistant.sqlite3')

        def answer(store, content, goal=gid):
            current = goal_replies.snapshot(store, self.sid, goal)
            goal_replies.save(store, self.sid, goal, content, expected_fingerprint=current['fingerprint'])

        off = ScriptedEngine()
        legacy = issued_text.prepare_editor
        with patch.object(issued_text, 'prepare_editor', side_effect=lambda *args: legacy(*args, pair_scope=False)):
            before = autonomy.run_goal(control, self.sid, gid, off)
            self.assertIn('已有英譯', before['question'])
            answer(control, '第一行。')
            before = autonomy.run_goal(control, self.sid, gid, off)
            self.assertIn('有效的 TXT 檔名', before['question'])
            answer(control, '另存為「第二版.txt」。')
            before = autonomy.run_goal(control, self.sid, gid, off)
        self.assertEqual(before['question'], access_translation.question('湖畔閱覽室'))
        validate_database(control.path)

        current = autonomy.run_goal(self.store, self.sid, gid, off)
        self.assertIn('已有英譯', current['question'])
        archive = create_backup(self.store.path, self.root / 'question.paibackup')['path']
        restore_backup(archive, self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        answer(restored, '第一行。')
        current = autonomy.run_goal(restored, self.sid, gid, off)
        self.assertIn('有效的 TXT 檔名', current['question'])
        self.assertFalse(off.prompts)
        answer(restored, '另存為「第二版.txt」。')
        phrases = {access_translation.TERMS: {'subject': 'the lakeside reading room',
                   'checks': 'the temporary pass barcode and the appointment start date'}}
        engine = ScriptedEngine(json.dumps(phrases))
        result = autonomy.run_goal(restored, self.sid, gid, engine)
        self.assertEqual([step['action']['tool'] for step in result['steps']], ['ask', 'ask', 'write_artifact', 'deliver'])
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('臨時證條碼', engine.prompts[0])
        self.assertNotIn('入場開始時間', engine.prompts[0])
        artifacts.rebuild(restored, self.sid, parent)
        artifacts.rebuild(restored, self.sid, gid)
        self.assertEqual((artifacts.directory(restored, parent) / '第一版.txt').read_bytes(), original)
        final = ('\ufeff' + revised + '\r\nCheck the temporary pass barcode and the appointment start date before you '
                 'approve applications to use the lakeside reading room.\r\n其他附註。' + self.suffix)
        self.assertEqual((artifacts.directory(restored, gid) / '第二版.txt').read_bytes(), final.encode())
        validate_database(restored.path)

        # Two invalid phrases keep the accepted barcode through both question types and restoration.
        retry_task = task.replace('最後一行', '第一行').replace('預約開始日期', '預約截止日期')
        retry_task += '另存為「修詞公告.txt」。'
        retry = autonomy.create_goal(restored, self.sid, retry_task, file_delivery=True, from_chat=True)
        bad = json.dumps({access_translation.CHECKED_TERMS: {'subject': '湖畔閱覽室',
                          'checks': ['the temporary pass barcode', 'the appointment start time']}})
        result = autonomy.run_goal(restored, self.sid, retry, ScriptedEngine(bad), max_steps=1)
        self.assertEqual(result['steps'][0]['action']['tool'], 'invalid')
        view = goal_guidance.snapshot(restored, self.sid, retry)
        goal_guidance.save(restored, self.sid, retry, '用最後一行；另存為「第一版.txt」。',
                           expected_fingerprint=view['fingerprint'])
        current = autonomy.run_goal(restored, self.sid, retry, off)
        self.assertEqual(current['question'], prose_revision.PAIR_LINE_QUESTION)
        answer(restored, '第一行。', retry)
        current = autonomy.run_goal(restored, self.sid, retry, off)
        self.assertEqual(current['question'], prose_revision.OUTPUT_QUESTION)
        answer(restored, '另存為「修詞公告.txt」。', retry)
        engine = ScriptedEngine('{"phrase":"the lakeside reading room"}')
        result = autonomy.run_goal(restored, self.sid, retry, engine, max_steps=1)
        self.assertEqual(result['steps'][-1]['action']['tool'], 'invalid')
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('湖畔閱覽室', engine.prompts[0])
        for field in ('臨時證條碼', '預約截止日期'):
            self.assertNotIn(field, engine.prompts[0])
        archive = create_backup(restored.path, self.root / 'one-term-left.paibackup')['path']
        restore_backup(archive, self.root / 'one-term-left')
        restored = Store(self.root / 'one-term-left' / 'assistant.sqlite3')
        engine = ScriptedEngine('{"phrase":"the appointment cutoff date"}')
        result = autonomy.run_goal(restored, self.sid, retry, engine)
        self.assertEqual([step['action']['tool'] for step in result['steps']],
                         ['invalid', 'ask', 'ask', 'invalid', 'write_artifact', 'deliver'])
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('預約截止日期', engine.prompts[0])
        for field in ('臨時證條碼', '湖畔閱覽室'):
            self.assertNotIn(field, engine.prompts[0])
        cutoff = final.replace('預約開始日期', '預約截止日期').replace('appointment start date', 'appointment cutoff date')
        self.assertEqual((artifacts.directory(restored, retry) / '修詞公告.txt').read_bytes(), cutoff.encode())
        validate_database(restored.path)
        with restored.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_remove(observation_json,
                '$.drafted_sentence_revision.paired_scope') WHERE goal_id=? AND sequence=2""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_update_bilingual_delivery_reuses_verified_draft_terms_after_phase_withdrawal(self):
        self.prefix = '\ufeff核對通行證條碼及預約開始日期後，才可依本次定案開放湖畔閱覽室。 \t\r\n'
        self.issue('維持此附註。')
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「第一版.txt」。')
        parent = self.create()

        def add(store, gid, content):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])

        add(self.store, parent, '湖畔閱覽室已正式定案核准使用申請。')
        terms = json.dumps({access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
                            'checks': ['the pass barcode', 'the appointment start date']}})
        result = autonomy.run_goal(self.store, self.sid, parent, ScriptedEngine(terms))
        self.assertEqual(result['status'], 'report_ready')
        task = ('請用剛才交付的「第一版.txt」。只更新第一行下方的英文。'
                '其他內容照舊。另存為「核准稿.txt」。')
        gid = autonomy.create_goal(self.store, self.sid, task, file_delivery=True, from_chat=True)
        draft = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(terms), max_steps=1)
        self.assertEqual(draft['steps'][-1]['action']['tool'], 'write_artifact')
        add(self.store, gid, '湖畔閱覽室本次定案已撤回，另存為「受理稿.txt」。')
        off = ScriptedEngine()
        waiting = autonomy.run_goal(self.store, self.sid, gid, off)
        self.assertEqual(waiting['question'], access_translation.question('湖畔閱覽室'))
        self.assertFalse(off.prompts)
        archive = create_backup(self.store.path, self.root / 'waiting.paibackup')['path']

        def resume(folder):
            restore_backup(archive, self.root / folder)
            store = Store(self.root / folder / 'assistant.sqlite3')
            view = goal_replies.snapshot(store, self.sid, gid)
            goal_replies.save(store, self.sid, gid, '只受理使用申請。', expected_fingerprint=view['fingerprint'])
            return store

        legacy = resume('legacy')
        model = ScriptedEngine(terms)
        with patch.object(prose_revision.Revision, 'verified_access_terms', return_value=None):
            self.assertEqual(autonomy.run_goal(legacy, self.sid, gid, model)['status'], 'report_ready')
        self.assertEqual(len(model.prompts), 1)

        revised = resume('revised')
        result = autonomy.run_goal(revised, self.sid, gid, off)
        self.assertEqual([step['action']['tool'] for step in result['steps']], ['write_artifact', 'ask', 'write_artifact', 'deliver'])
        self.assertEqual(result['steps'][2]['observation'][prose_revision.MARK]['proposal'],
                         {access_translation.REUSE_VERIFIED: 1})
        self.assertFalse(off.prompts)
        complete = create_backup(revised.path, self.root / 'complete.paibackup')['path']
        restore_backup(complete, self.root / 'complete')
        restored = Store(self.root / 'complete' / 'assistant.sqlite3')
        for goal in (parent, gid):
            artifacts.rebuild(restored, self.sid, goal)
        previous_english = ('Check the pass barcode and the appointment start date before you '
                            'approve applications to use the lakeside reading room.')
        expected = (self.prefix + previous_english + '\r\n維持此附註。' + self.suffix).encode()
        self.assertEqual((artifacts.directory(restored, parent) / '第一版.txt').read_bytes(), expected)
        self.assertEqual((artifacts.directory(restored, gid) / '核准稿.txt').read_bytes(), expected)
        current = expected.replace(b'approve applications', b'open applications')
        self.assertEqual((artifacts.directory(restored, gid) / '受理稿.txt').read_bytes(), current)
        self.assertEqual((artifacts.directory(legacy, gid) / '受理稿.txt').read_bytes(), current)

        changed = resume('changed')
        newer = '核對新證條碼及入場開始時間後，才可依本次定案開放湖畔閱覽室。'
        add(changed, gid, f'把原句改成「{newer}」。')
        values = json.dumps({access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
                             'checks': ['the new pass barcode', 'the entry start time']}})
        engine = ScriptedEngine(values)
        self.assertEqual(autonomy.run_goal(changed, self.sid, gid, engine)['status'], 'report_ready')
        self.assertEqual(len(engine.prompts), 1)
        self.assertIn('入場開始時間', engine.prompts[0])
        self.assertNotIn('預約開始日期', engine.prompts[0])
        with restored.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.proposal.access_verified_terms_v1',2)
                WHERE goal_id=? AND sequence=3""", (gid,))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_phase_changes_can_reuse_checked_phrases_from_delivered_versions(self):
        self.prefix = '\ufeff核對通行證條碼及預約開始日期後，才可依本次定案開放湖畔閱覽室。 \t\r\n'
        self.issue('維持此附註。')
        self.task = ('請用剛才交付的「公告.txt」。保留全部中文，只在第一行下方新增英文。'
                     '另存為「第一版.txt」。')
        parent = self.create()

        def add(store, gid, content):
            view = goal_guidance.snapshot(store, self.sid, gid)
            goal_guidance.save(store, self.sid, gid, content, expected_fingerprint=view['fingerprint'])

        keep = '可核對時沿用原有英譯片語。'

        def follow(store, source, dest, phase, *, retain=keep):
            task = (f'請用剛才交付的「{source}」。只更新第一行下方的英文。{retain}'
                    f'其他內容照舊。另存為「{dest}」。')
            gid = autonomy.create_goal(store, self.sid, task, file_delivery=True, from_chat=True)
            add(store, gid, '湖畔閱覽室本次定案已撤回。')
            self.assertEqual(autonomy.run_goal(store, self.sid, gid, ScriptedEngine())['question'],
                             access_translation.question('湖畔閱覽室'))
            view = goal_replies.snapshot(store, self.sid, gid)
            goal_replies.save(store, self.sid, gid, phase, expected_fingerprint=view['fingerprint'])
            return gid

        approval = '湖畔閱覽室已正式定案核准使用申請。'
        add(self.store, parent, approval)
        terms = json.dumps({access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
                            'checks': ['the pass barcode', 'the appointment start date']}})
        self.assertEqual(autonomy.run_goal(self.store, self.sid, parent, ScriptedEngine(terms))['status'], 'report_ready')
        first = (artifacts.directory(self.store, parent) / '第一版.txt').read_bytes()
        pending = follow(self.store, '第一版.txt', '受理版.txt', '只受理使用申請。')
        archive = create_backup(self.store.path, self.root / 'issued-pending.paibackup')['path']
        restore_backup(archive, self.root / 'issued-pending')
        store = Store(self.root / 'issued-pending' / 'assistant.sqlite3')
        engine = ScriptedEngine()
        result = autonomy.run_goal(store, self.sid, pending, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertFalse(engine.prompts)
        self.assertEqual([s['action']['tool'] for s in result['steps']], ['ask', 'write_artifact', 'deliver'])
        proof = result['steps'][1]['observation'][prose_revision.MARK]
        self.assertEqual(proof['proposal'], {access_translation.REUSE_ISSUED: proof['source']['step_id']})
        self.assertEqual((artifacts.directory(store, pending) / '受理版.txt').read_bytes(),
                         first.replace(b'approve applications', b'open applications'))

        chain = follow(store, '受理版.txt', '核准新稿.txt', '已正式核准使用申請。')
        result = autonomy.run_goal(store, self.sid, chain, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertFalse(engine.prompts)
        self.assertEqual((artifacts.directory(store, chain) / '核准新稿.txt').read_bytes(), first)

        fresh = follow(store, '第一版.txt', '重譯版.txt', '只受理使用申請。', retain='')
        model = ScriptedEngine(terms)
        self.assertEqual(autonomy.run_goal(store, self.sid, fresh, model)['status'], 'report_ready')
        self.assertEqual(len(model.prompts), 1)

        changed = follow(store, '第一版.txt', '新項目版.txt', '只受理使用申請。')
        revised = '核對新證條碼及入場開始時間後，才可依本次定案開放湖畔閱覽室。'
        add(store, changed, f'把原句改成「{revised}」。')
        values = json.dumps({access_translation.CHECKED_TERMS: {'subject': 'the lakeside reading room',
                             'checks': ['the new pass barcode', 'the entry start time']}})
        model = ScriptedEngine(values)
        self.assertEqual(autonomy.run_goal(store, self.sid, changed, model)['status'], 'report_ready')
        self.assertEqual(len(model.prompts), 1)
        self.assertIn('入場開始時間', model.prompts[0])
        self.assertNotIn('預約開始日期', model.prompts[0])

        complete = create_backup(store.path, self.root / 'issued-complete.paibackup')['path']
        restore_backup(complete, self.root / 'issued-complete')
        rebuilt = Store(self.root / 'issued-complete' / 'assistant.sqlite3')
        for goal in (parent, pending, chain):
            artifacts.rebuild(rebuilt, self.sid, goal)
        self.assertEqual((artifacts.directory(rebuilt, parent) / '第一版.txt').read_bytes(), first)
        self.assertEqual((artifacts.directory(rebuilt, chain) / '核准新稿.txt').read_bytes(), first)
        with rebuilt.connect() as db:
            db.execute("""UPDATE autonomous_steps SET observation_json=json_set(observation_json,
                '$.drafted_sentence_revision.proposal.access_issued_terms_v1',1)
                WHERE goal_id=? AND sequence=2""", (pending,))
        with self.assertRaises(ValueError):
            validate_database(rebuilt.path)

    def test_subject_only_repair_keeps_both_checks(self):
        source = '核對訪客證標籤及錄音開始時間後，才可依本次定案開放無障礙配音室。'
        notes = [{'補充': '無障礙配音室已正式定案開放實際使用。'}]
        turn = prose_revision.Revision('', {'mode': prose_revision.TRANSLATION}, '公告.txt', 1,
                                        source, (0, len(source)), notes, [])
        proposal = {'access_terms_v2': {'subject': 'the無障礙配音室',
                                        'checks': ['the visitor badge label', 'the recording start time']}}
        position, error = turn.repair_failure(proposal)
        self.assertEqual(position, 0)
        turn.prior.append({'action': {'tool': 'invalid'}, 'observation': {'error': error,
                           'error_phase': 'validation', prose_revision.MARK: turn.mark(proposal)}})
        self.assertIn('無障礙配音室', turn.delivery_prompt())
        self.assertNotIn('訪客證標籤', turn.delivery_prompt())
        selected = turn.model_proposal('{"phrase":"the accessible dubbing studio"}')
        action, _ = turn.step(selected)
        self.assertEqual(action['args']['content'], source + '\nCheck the visitor badge label and the recording start time '
                         'before you open the accessible dubbing studio for actual use.')

    def test_check_types_and_ambiguity(self):
        cases = (
            ('工作編號與可領時間', ['the work ID', 'the available pickup time'], ['the work ID', 'the pickup time']),
            ('展期結束時間及標籤', ['the exhibition closing time', 'the tag'], ['the exhibition start time', 'the tag']),
            ('領取日期及歸還時間', ['the pickup date', 'the return time'], ['the pickup time', 'the return time']),
            ('工作編號及可用時段', ['the work ID', 'the available slot'], ['the work ID', 'the available start time']),
        )
        for source, correct, wrong in cases:
            with self.subTest(source=source):
                bound = access_translation.AccessDecision('工作間', source, 'use')
                self.assertIn(' and ', bound.render({'access_terms_v2': {'subject': 'the workshop', 'checks': correct}}))
                with self.assertRaises(ValueError):
                    bound.render({'access_terms_v2': {'subject': 'the workshop', 'checks': wrong}})
        for source in ('記下編號後再次確認及時段', '編號及日期及時段', '「又和自助區」編號及日期',
                       '證件及無障礙使用方式', '入場時間及毋須核對書證編號'):
            self.assertIsNone(access_translation.check_pair(source))

    def test_binds_only_ambiguous_literal_pickup_and_keeps_other_wording(self):
        for source, corrected in (('可領時間', 'the available pickup time'),
                                  ('可取件時段', 'the available pickup window'),
                                  ('可領取日期', 'the available pickup date')):
            with self.subTest(source=source):
                draft = {'access_terms_v1': {'subject': 'the coat counter',
                                             'checks': 'the ticket code, and available time'}}
                fields = access_translation.check_pair(f'票券代號和{source}')
                actual = access_translation.bind_checks(draft, fields)
                self.assertEqual(actual['access_terms_v2'], {'subject': 'the coat counter',
                                                             'checks': ['the ticket code', corrected]})
        qualified = access_translation.check_pair('票券代號和樂器可領時間')
        proposal = access_translation.bind_checks(draft, qualified)
        self.assertEqual(proposal['access_terms_v2']['checks'][1], 'available time')
        bound = access_translation.AccessDecision('樂器櫃台','票券代號和樂器可領時間','approve')
        with self.assertRaises(ValueError):
            bound.render(proposal)

    def test_verify_source_again_after_model_and_respect_cancel(self):
        original = self.issue()
        gid = self.create()
        def remove_source():
            with self.store.connect() as db:
                db.execute('DELETE FROM autonomous_artifacts WHERE goal_id=? AND name=?', (original, '公告.txt'))
            return '{"replacement":"有進展時會再通知。"}'
        result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(remove_source))
        self.assertEqual(result['status'], 'needs_input')
        self.assertFalse(result['artifacts'])
        self.issue()
        gid = self.create()
        cancel = threading.Event()
        def stop():
            cancel.set()
            return '{"replacement":"將另行通知。"}'
        result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(stop), cancel=cancel)
        self.assertEqual(result['status'], 'paused')
        self.assertFalse(result['artifacts'])

    def test_positions_exclusions_and_formatting(self):
        for body, position, expected in (
                ('\ufeff  • 登記中。開放日稍後公告。\r\n', '第一句', '登記中。'),
                ('\ufeff  1. 登記中。開放日稍後公告。\r\n', '第一句', '登記中。'),
                ('已點收。「真的嗎？」只是引文。', '最後一句', '「真的嗎？」只是引文。'),
                ('第一行。\r\n\r\n 第二段有兩句。\r\n仍在同段。\t', '最後一段', '第二段有兩句。\r\n仍在同段。'),
                ('第一段。\r\n第二段。', '第一段', '第一段。')):
            left, right = prose_revision.span(body, position)
            self.assertEqual(body[left:right], expected)
        for task in ('如果可以，' + self.task, '他說「' + self.task + '」',
                     self.task.replace('最後一句太像已經確定', '不要改最後一句'),
                     self.task + '也改第一句。', self.task.replace('新公告.txt', '公告.txt')):
            self.assertIsNone(prose_revision.request(task))

    def test_paragraph_preserves_internal_layout_after_model_retry(self):
        self.issue('立刻到場。\t\r\n  現在就出發。')
        self.task = self.task.replace('最後一句', '最後一段').replace('前面照舊', '其他文字與換行照舊')
        gid = self.create()
        engine = ScriptedEngine('{"replacement":"等通知。"}', '{"replacement":"請留意公告。\\n有消息再通知您。"}')
        result = autonomy.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertIn('原來的 2 行', engine.prompts[-1])
        expected = '\ufeff甲區。  \r\n\r\n請留意公告。\t\r\n  有消息再通知您。\t\r\n'
        self.assertEqual((artifacts.directory(self.store, gid) / '新公告.txt').read_bytes(), expected.encode())
        validate_database(self.store.path)

    def test_new_guidance_after_a_write_delivers_only_the_renamed_revision(self):
        self.issue()
        gid = self.create()
        first = ScriptedEngine('{"replacement":"確認後會通知您。"}')
        autonomy.run_goal(self.store, self.sid, gid, first, max_steps=1)
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '現在已確認，可來登記。', expected_fingerprint=view['fingerprint'])
        pending = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine())
        self.assertEqual(pending['status'], 'needs_input')
        view = goal_replies.snapshot(self.store, self.sid, gid)
        goal_replies.save(self.store, self.sid, gid, '另存為「已確認.txt」。', expected_fingerprint=view['fingerprint'])
        result = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine('{"replacement":"已開放登記，歡迎您。"}'))
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][-1]['action']['args']['filenames'], ['已確認.txt'])
        validate_database(self.store.path)
