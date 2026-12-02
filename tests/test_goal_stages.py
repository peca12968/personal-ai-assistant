from assistant.goal_replies import snapshot as reply_snapshot
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from assistant import artifacts, goal_document_prompt, goal_guidance, goal_prerequisite_drafts, goal_reply_sources, goal_stage_files
from assistant import goal_delivery_recovery, goal_stage_approval_question
from assistant import autonomy as a
from assistant.answer_runs import LeaseBusy, lease
from assistant.autonomy_status import goal_context
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.store import Store
from test_autonomy import ScriptedEngine, action


class GoalStageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()

    def parent(self, report='方案甲的工作成果'):
        gid = a.create_goal(self.store, self.sid, '確認方案')
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('ask', question='採用哪一個方案？')))
        a.reply(self.store, self.sid, gid, '已確認採用方案甲。', expected_fingerprint=reply_snapshot(self.store, self.sid, gid)["fingerprint"])
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('finish', report=report)))
        return gid

    def attach(self, content):
        path = self.root / 'policy.txt'
        path.write_text(content, encoding='utf-8')
        return self.store.attach_document(self.sid, path)

    def test_short_stage_prompt_preserves_ordered_user_text_and_exact_source_receipts(self):
        reply = {'citation': '[補充#2]', 'ask_sequence': 2, 'question': '領件碼為何？', 'answer': '領件碼已核定為 TJ-70。'}
        update = {'citation': '[更正#1]', 'steps_seen': 2, 'content': '撤回本階段「領件碼」的核定。移到門口下層。'}
        source = {'filename': '前卷.md', 'citation': '[上一階段檔案#1]', 'content': '領件位置 [D6:L4]', 'sha256': 'a' * 64}
        notes = goal_reply_sources.note(reply['question'], reply['answer'])
        payload = {'objective': '查讀上一階段已交付的「前卷.md」。本階段「領件碼」重新核定後才可交付。',
                   'stage_prerequisites': True, 'previous_stage_files': [{'filename': source['filename'], 'available': True,
                                                                          'citation': source['citation']}],
                   'previous_stage': {'title': '歷史結案'}, 'file_delivery': True,
                   'documents': [{'document_id': 1, 'name': '原始目錄.txt', 'line_count': 1}],
                   'user_notes': [{'history': notes}, update], 'reply_sources': [reply],
                   'companion_profile': {}, 'document_prerequisites': {'confirmed': [], 'missing': [{'field': '「領件碼」',
                        'question': reply['question']}], 'hold_writes': False},
                   'steps_remaining_this_run': 3, 'max_total_steps': 32,
                   'engine_selection': {'model': 'Qwen3.8-27B', 'runs_on_this_computer': True},
                   'steps': [{'sequence': 1, 'action': json.loads(action('read_previous_file', filename=source['filename'])),
                              'observation': {'previous_file': source}},
                             {'sequence': 2, 'action': json.loads(action('ask', question=reply['question'], partial_result='未定。')),
                              'observation': {}}]}

        def evidence(value):
            return json.loads(goal_document_prompt.prompt(value).rsplit('目標與已觀察資料：\n', 1)[1])

        projected = evidence(payload)
        self.assertEqual(projected['user_notes'], [{key: reply[key] for key in ('citation', 'ask_sequence', 'answer')}, update])
        self.assertNotIn('reply_sources', projected)
        self.assertEqual(projected['steps'][0]['observation']['previous_file'], {
            'filename': source['filename'], 'citation': source['citation'], 'content': '領件位置 〈歷史引用 D6:L4〉'})
        self.assertEqual(projected['steps'][1]['action']['args']['partial_result'], '未定。')
        self.assertEqual(source['content'], '領件位置 [D6:L4]')
        unbound = {'history': '不可丟失的早期補充。' + notes}
        restored = evidence({**payload, 'user_notes': [unbound, update]})
        self.assertEqual(restored['user_notes'], [unbound, update])
        self.assertEqual(restored['reply_sources'], [reply])
        receipt_request = evidence({**payload, 'objective': payload['objective'] + '列出上一階段檔案的 SHA-256。'})
        self.assertEqual(receipt_request['steps'][0]['observation']['previous_file']['sha256'], source['sha256'])

    def test_verified_stage_question_preserves_independent_sources_and_replays_on_restore(self):
        from assistant import web_goals

        class NoModel:
            def answer(self, *_args, **_kwargs):
                raise AssertionError('已核對的待答不應呼叫模型。')

        sid = self.sid
        first = '請提供「封籤」的核定值（回覆「封籤已核定為…」）。'
        second = '請提供「入庫單」的核定值（回覆「入庫單已核定為…」）。'
        objective = ('整理冷藏物品交接。讀取上一階段已交付的「舊清冊.md」及「櫃位.json」。'
                     '本階段「封籤」及「入庫單」重新核定後才可交付。只交付「冷藏交接.json」。'
                     '欄位依序為「封籤」與「入庫單」與「庫區」及「點收人」。JSON 各欄直接填值。交付說明逐欄附來源。')
        for variant in ('unique', 'duplicate', 'numeric_alternate', 'quoted_alternate', 'extra_instruction'):
            with self.subTest(variant=variant):
                parent = a.create_goal(self.store, sid, '交付上次清冊。', file_delivery=True)
                roster = '點收人：陳雨'
                if variant in ('duplicate', 'numeric_alternate'):
                    roster += '\n庫區：北庫'
                elif variant == 'quoted_alternate':
                    roster += '\n> 庫區：北庫'
                location = '{"庫區":6}' if variant == 'numeric_alternate' else '{"庫區":"北庫"}'
                a.run_goal(self.store, sid, parent, ScriptedEngine(
                    action('write_artifact', filename='舊清冊.md', content=roster),
                    action('write_artifact', filename='櫃位.json', content=location),
                    action('deliver', filenames=['舊清冊.md', '櫃位.json'], report='已交付上批。')))
                gid = a.create_goal(self.store, sid, objective, parent_id=parent, file_delivery=True)
                a.run_goal(self.store, sid, gid, ScriptedEngine(action('read_previous_file', filename='舊清冊.md'),
                    action('read_previous_file', filename='櫃位.json'), action('ask', question=first)))
                reviewed = web_goals.read(self.store, sid, gid)
                a.reply(self.store, sid, gid, '0042', expected_fingerprint=reviewed['fingerprint'])
                if variant == 'extra_instruction':
                    reviewed = web_goals.read(self.store, sid, gid)
                    goal_guidance.save(self.store, sid, gid, '交付前另請我核對日期。', expected_fingerprint=reviewed['fingerprint'])
                fallback = ScriptedEngine(action('ask', question='請補上交付所需資料。'))
                waiting = a.run_goal(self.store, sid, gid, NoModel() if variant == 'unique' else fallback)
                step = waiting['steps'][-1]
                if variant != 'unique':
                    self.assertEqual(len(fallback.prompts), 1)
                    self.assertNotIn(goal_stage_approval_question.MARK, step['observation'])
                    continue
                self.assertEqual(step['action']['args']['question'], second)
                self.assertEqual(step['action']['args']['partial_result'],
                                 '封籤：0042 [補充#3]\n庫區：北庫 [上一階段檔案#2]\n點收人：陳雨 [上一階段檔案#1]')
                self.assertIn(goal_stage_approval_question.MARK, step['observation'])
                reviewed = web_goals.read(self.store, sid, gid)
                goal_guidance.save(self.store, sid, gid, '撤回本階段「封籤」的核定。', expected_fingerprint=reviewed['fingerprint'])
                reviewed = web_goals.read(self.store, sid, gid)
                a.reply(self.store, sid, gid, 'ND-51', expected_fingerprint=reviewed['fingerprint'])
                reopened = a.run_goal(self.store, sid, gid, NoModel())
                self.assertEqual(reopened['question'], first)
                self.assertEqual(reopened['steps'][-1]['action']['args']['partial_result'],
                                 '入庫單：ND-51 [補充#4]\n庫區：北庫 [上一階段檔案#2]\n點收人：陳雨 [上一階段檔案#1]')
                target = self.root / 'stage-question-restore'
                restore_backup(create_backup(self.store.path)['path'], target)
                copy = Store(target / 'assistant.sqlite3')
                self.assertEqual(web_goals.read(copy, sid, gid), web_goals.read(self.store, sid, gid))
                with copy.connect() as db:
                    db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, ?) '
                               'WHERE goal_id=? AND sequence=?', (f'$.{goal_stage_approval_question.MARK}.fields[0].value',
                                                                 '偽造值', gid, step['sequence']))
                with self.assertRaisesRegex(ValueError, '待核定問題或已核對欄位'):
                    validate_database(copy.path)

    def test_verified_stage_json_replays_interrupted_delivery_without_rewriting_drafts(self):
        from unittest.mock import patch
        from assistant import web_goals

        sid = self.sid
        parent = a.create_goal(self.store, sid, '封存前次印務點交。', file_delivery=True)
        a.run_goal(self.store, sid, parent, ScriptedEngine(
            action('write_artifact', filename='印務紀錄.md', content='點交員：方映'),
            action('write_artifact', filename='存放.json', content='{"分區":"北側三層"}'),
            action('deliver', filenames=['印務紀錄.md', '存放.json'], report='已交付。')))
        original = ('整理印務本批點交。讀取上一階段已交付的「印務紀錄.md」及「存放.json」。'
                    '本階段「印批碼」及「取件章」重新核定後才可交付。只交付「印務移交.json」。'
                    '欄位依序為「印批碼」與「取件章」與「點交員」及「分區」。JSON 各欄直接填值。交付說明逐欄附來源。')
        first = '請提供「印批碼」的核定值（回覆「印批碼已核定為…」）。'
        second = '請提供「取件章」的核定值（回覆「取件章已核定為…」）。'
        filename = '印務移交.json'
        mark = goal_stage_approval_question.DELIVERY_MARK

        def initialize(extra=''):
            gid = a.create_goal(self.store, sid, original + extra, file_delivery=True, parent_id=parent)
            a.run_goal(self.store, sid, gid, ScriptedEngine(
                action('read_previous_file', filename='印務紀錄.md'), action('read_previous_file', filename='存放.json'),
                action('ask', question=first)))
            reply(gid, '0012')
            step = a.run_goal(self.store, sid, gid, ScriptedEngine(action('ask', question=second)))
            self.assertEqual(step['question'], second)
            reply(gid, 'PH-70')
            return gid

        def reply(gid, message):
            view = web_goals.read(self.store, sid, gid)
            a.reply(self.store, sid, gid, message, expected_fingerprint=view['fingerprint'])

        gid = initialize()
        goal_guidance.save(self.store, sid, gid, '撤回本階段「印批碼」的核定。',
                           expected_fingerprint=web_goals.read(self.store, sid, gid)['fingerprint'])
        waiting = a.run_goal(self.store, sid, gid, ScriptedEngine())
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual(waiting['question'], first)
        self.assertEqual(web_goals.read(self.store, sid, gid)['files'], [])
        reply(gid, '0034')
        record = {'印批碼':'0034', '取件章':'PH-70', '點交員':'方映', '分區':'北側三層'}
        content = json.dumps(record, ensure_ascii=False, indent=2)
        staging = ScriptedEngine()
        written = a.run_goal(self.store, sid, gid, staging, max_steps=1)
        self.assertEqual(written['status'], 'paused')
        self.assertIn(mark, written['steps'][-1]['observation'])
        self.assertEqual(staging.prompts, [])
        with patch.object(artifacts, 'materialize', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            a.run_goal(self.store, sid, gid, None)
        held = web_goals.read(self.store, sid, gid)
        self.assertTrue(held['delivery_retry'])
        self.assertEqual(held['files'], [])
        restored = self.root / 'json-interrupted'
        restore_backup(create_backup(self.store.path)['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        hold = web_goals.read(copy, sid, gid)
        final = a.run_goal(copy, sid, gid, None, delivery_retry=hold['delivery_retry'], expected_fingerprint=hold['fingerprint'])
        self.assertEqual(final['status'], 'report_ready')
        self.assertIn(mark, final['steps'][-1]['observation'])
        self.assertEqual(final['steps'][-1]['action']['args']['report'],
                         '印批碼：0034 [補充#5]；取件章：PH-70 [補充#4]；點交員：方映 [上一階段檔案#1]；分區：北側三層 [上一階段檔案#2]')
        file, = web_goals.read(copy, sid, gid)['files']
        self.assertEqual(web_goals.download(copy, sid, gid, filename, file['sha256'])['content'], content)
        validate_database(copy.path)
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, ?) '
                       'WHERE goal_id=? AND sequence=?', (f'$.{mark}.fields[0].citation', '[補充#3]', gid, final['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '保存的本階段 JSON'):
            validate_database(copy.path)

        ambiguous = initialize('交付前另請我核對頁碼。')
        fallback = ScriptedEngine(action('ask', question='要核對哪一頁？'))
        open_goal = a.run_goal(self.store, sid, ambiguous, fallback)
        self.assertEqual(open_goal['question'], '要核對哪一頁？')
        self.assertEqual(len(fallback.prompts), 1)

        conflict = initialize()
        old_draft = '{"獨立舊稿":"保留"}'
        artifacts.write(self.store, conflict, filename, old_draft)
        safe_draft = content.replace('"0034"', '"0012"')
        fallback = ScriptedEngine(action('write_artifact', filename=filename, content=safe_draft),
                                  action('ask', question='請提供可另存的檔名。'))
        blocked = a.run_goal(self.store, sid, conflict, fallback)
        self.assertEqual(blocked['question'], '請提供可另存的檔名。')
        self.assertEqual([row['action']['tool'] for row in blocked['steps'][-2:]], ['invalid', 'ask'])
        self.assertEqual((artifacts.directory(self.store, conflict) / filename).read_bytes(), old_draft.encode('utf-8'))

    def test_child_delivery_requires_a_new_stage_confirmation_without_losing_other_parent_evidence(self):
        from assistant import web_goals

        sid = self.sid
        did = self.attach('定位碼已核定為 AM-42。\n搬運人為李月。')
        parent = a.create_goal(self.store, sid, '上一階段成果。', file_delivery=True)
        earlier = a.run_goal(self.store, sid, parent, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=2),
            action('write_artifact', filename='原交接.md', content=f'定位碼：AM-42 [D{did}:L1]\n搬運人：李月 [D{did}:L2]'),
            action('deliver', filenames=['原交接.md'], report='已交付上一階段。')))
        goal = a.create_goal(self.store, sid, '讀取上一階段已交付的「原交接.md」。'
                             '本階段「定位碼」重新核定後才可交付。只交付「新交接.md」。',
                             file_delivery=True, parent_id=parent)
        question = '請提供「定位碼」的核定值（回覆「定位碼已核定為…」）。'
        attempted = ScriptedEngine(action('read_previous_file', filename='原交接.md'),
            action('write_artifact', filename='新交接.md', content='定位碼：AM-42 [上一階段檔案#1]'),
            action('deliver', filenames=['新交接.md'], report='直接交付。'), action('ask', question=question))
        attempted.describe = lambda: {'model': 'Qwen3.8-27B', 'runs_on_this_computer': True}
        waiting = a.run_goal(self.store, sid, goal, attempted)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual([step['action']['tool'] for step in waiting['steps']], ['read_previous_file', 'invalid', 'invalid', 'ask'])
        payload = json.loads(attempted.prompts[1].rsplit('目標與已觀察資料：\n', 1)[1])
        self.assertIn('搬運人：李月', payload['steps'][0]['observation']['previous_file']['content'])
        self.assertIn(f'〈歷史引用 D{did}:L2〉', payload['steps'][0]['observation']['previous_file']['content'])
        self.assertIn(f'[D{did}:L2]', waiting['steps'][0]['observation']['previous_file']['content'])
        self.assertNotIn('previous_stage', payload)
        view = web_goals.read(self.store, sid, goal)
        self.assertEqual(view['previous_stage']['files'], ['原交接.md'])
        self.assertFalse(view['stage_confirmation']['confirmed'])
        self.assertEqual(view['stage_confirmation']['missing'], [{'field': '「定位碼」', 'question': question}])
        a.reply(self.store, sid, goal, '本階段定位碼已正式核定為 LK-10。', expected_fingerprint=view['fingerprint'])
        final = a.run_goal(self.store, sid, goal, ScriptedEngine(
            action('write_artifact', filename='新交接.md', content='定位碼：AM-42 [補充#4]'),
            action('write_artifact', filename='新交接.md', content='定位碼：LK-10 [補充#4]\n搬運人：李月 [上一階段檔案#1]'),
            action('deliver', filenames=['新交接.md'], report='已交付新一階段。')))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(final['steps'][-3]['action']['tool'], 'invalid')
        self.assertEqual(a.get_goal(self.store, sid, parent), earlier)
        current = web_goals.read(self.store, sid, goal)
        self.assertEqual(current['stage_confirmation']['confirmed'], [{'field': '「定位碼」', 'value': 'LK-10', 'citation': '[補充#4]'}])
        restored = self.root / 'new-stage-restored'
        restore_backup(create_backup(self.store.path)['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        restored_view = web_goals.read(copy, sid, goal)
        disk, = restored_view['delivery_recovery']
        self.assertEqual((disk['name'], disk['status']), ('新交接.md', 'missing'))
        goal_delivery_recovery.recover(copy, sid, goal, disk['name'], restored_view['fingerprint'], disk['ticket'])
        self.assertEqual(web_goals.read(copy, sid, goal), current)
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, ?) '
                       'WHERE goal_id=? AND sequence=?', (f'$.{goal_prerequisite_drafts.STAGE_RECEIPT}[0].value',
                                                         'AM-42', goal, final['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '本階段核定值'):
            validate_database(copy.path)

    def test_stage_confirmation_json_keeps_field_order_and_literal_codes_after_two_replies(self):
        from assistant import web_goals

        sid = self.sid
        parent = self.parent()
        gid = a.create_goal(self.store, sid, '本階段「封籤」及「放行碼」重新核定後才可交付。'
                            '只交付「進場.json」。欄位依序為「封籤」與「放行碼」及「地點」。',
                            file_delivery=True, parent_id=parent)
        a.run_goal(self.store, sid, gid, ScriptedEngine(action('ask', question='本階段封籤為何？')))
        view = web_goals.read(self.store, sid, gid)
        a.reply(self.store, sid, gid, '本階段封籤已核定為 0042。', expected_fingerprint=view['fingerprint'])
        partial = web_goals.read(self.store, sid, gid)['stage_confirmation']
        self.assertEqual(partial['confirmed'][0]['value'], '0042')
        self.assertEqual([row['field'] for row in partial['missing']], ['「放行碼」'])
        waiting = a.run_goal(self.store, sid, gid, ScriptedEngine(
            action('deliver', filenames=['進場.json'], report='先交付。'), action('ask', question='本階段放行碼為何？')))
        self.assertIn('仍需核定「放行碼」', waiting['steps'][-2]['observation']['error'])
        view = web_goals.read(self.store, sid, gid)
        a.reply(self.store, sid, gid, '本階段放行碼已核定為 ND-51。', expected_fingerprint=view['fingerprint'])
        view = web_goals.read(self.store, sid, gid)
        goal_guidance.save(self.store, sid, gid, '交付清單將「進場.json」改為「定稿.json」。', expected_fingerprint=view['fingerprint'])
        invalid = ('{"封籤":"0042","地點":"北門"}', '{"放行碼":"ND-51","封籤":"0042","地點":"北門"}',
                   '{"封籤":42,"放行碼":"ND-51","地點":"北門"}', '{"封籤":"0042","放行碼":{"值":"ND-51"},"地點":"北門"}')
        content = '{"封籤":"0042","放行碼":"ND-51","地點":"北門"}'
        final = a.run_goal(self.store, sid, gid, ScriptedEngine(
            *(action('write_artifact', filename='定稿.json', content=wrong) for wrong in invalid),
            action('write_artifact', filename='定稿.json', content=content),
            action('deliver', filenames=['定稿.json'], report='兩項已核定。')), max_steps=6)
        self.assertEqual([step['action']['tool'] for step in final['steps'][-6:]], ['invalid'] * 4 + ['write_artifact', 'deliver'])
        self.assertEqual(final['status'], 'report_ready')
        receipt = final['steps'][-1]['observation']['fresh_stage_json_layout_v1']
        self.assertEqual(receipt, {'filename': '定稿.json', 'fields': ['封籤', '放行碼', '地點']})
        copy_dir = self.root / 'confirmed-json-copy'
        restore_backup(create_backup(self.store.path)['path'], copy_dir)
        copy = Store(copy_dir / 'assistant.sqlite3')
        self.assertEqual(artifacts._record(copy, gid, '定稿.json')['content'], content)
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, ?) '
                       'WHERE goal_id=? AND sequence=?', ('$.fresh_stage_json_layout_v1.fields[1]', '地區', gid, final['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '本階段 JSON 欄位'):
            validate_database(copy.path)

    def test_scoped_stage_withdrawal_reopens_only_its_field_and_blocks_old_json(self):
        from assistant import web_goals

        sid = self.sid
        parent = self.parent()
        gid = a.create_goal(self.store, sid, '本階段「船運章」及「入庫單」重新核定後才可交付。'
                            '只交付「港區接收.json」。欄位依序為「船運章」與「入庫單」及「碼頭」。',
                            file_delivery=True, parent_id=parent)
        first = '請提供「船運章」的核定值（回覆「船運章已核定為…」）。'
        second = '請提供「入庫單」的核定值（回覆「入庫單已核定為…」）。'

        def view():
            return web_goals.read(self.store, sid, gid)

        def reply(answer):
            a.reply(self.store, sid, gid, answer, expected_fingerprint=view()['fingerprint'])

        def guide(content):
            goal_guidance.save(self.store, sid, gid, content, expected_fingerprint=view()['fingerprint'])

        a.run_goal(self.store, sid, gid, ScriptedEngine(action('ask', question=first)))
        reply('0042')
        a.run_goal(self.store, sid, gid, ScriptedEngine(action(
            'ask', question=second, partial_result='船運章：0042 [補充#1]')))
        old_view = view()
        guide('撤回上一階段「船運章」的核定。引文『撤回本階段「船運章」的核定』。')
        self.assertEqual(view()['stage_confirmation']['confirmed'], old_view['stage_confirmation']['confirmed'])
        stale = view()['fingerprint']
        guide('撤回本階段「船運章」的核定。')
        self.assertEqual(view()['question'], second)
        self.assertIn('歷史', view()['partial']['label'])
        self.assertEqual(view()['stage_confirmation']['confirmed'], [])
        from assistant.goal_replies import StaleReply
        with self.assertRaises(StaleReply):
            a.reply(self.store, sid, gid, 'WH-86', expected_fingerprint=stale)
        reply('WH-86')
        state = view()['stage_confirmation']
        self.assertEqual(state['confirmed'], [{'field': '「入庫單」', 'value': 'WH-86', 'citation': '[補充#2]'}])
        self.assertEqual(state['missing'], [{'field': '「船運章」', 'question': first}])
        filename = '港區接收.json'
        stale_content = '{"船運章":"0042","入庫單":"WH-86","碼頭":"北碼頭"}'
        attempted = a.run_goal(self.store, sid, gid, ScriptedEngine(
            action('write_artifact', filename=filename, content=stale_content),
            action('deliver', filenames=[filename], report='沿用舊章。'),
            action('ask', question=first, partial_result='入庫單：WH-86 [補充#2]')))
        self.assertEqual([row['action']['tool'] for row in attempted['steps'][-3:]], ['invalid', 'invalid', 'ask'])
        self.assertIn('仍需核定「船運章」', attempted['steps'][-2]['observation']['error'])
        self.assertEqual(view()['files'], [])
        reply('0050')
        content = '{"船運章":"0050","入庫單":"WH-86","碼頭":"北碼頭"}'
        final = a.run_goal(self.store, sid, gid, ScriptedEngine(
            action('write_artifact', filename=filename, content=content),
            action('deliver', filenames=[filename], report='船運章 0050 [補充#5]；入庫單 WH-86 [補充#2]。')))
        self.assertEqual(final['status'], 'report_ready')
        restored = self.root / 'withdrawal-restored'
        restore_backup(create_backup(self.store.path)['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        restored_view = web_goals.read(copy, sid, gid)
        disk, = restored_view['delivery_recovery']
        self.assertEqual((disk['name'], disk['status']), (filename, 'missing'))
        goal_delivery_recovery.recover(copy, sid, gid, disk['name'], restored_view['fingerprint'], disk['ticket'])
        self.assertEqual(web_goals.read(copy, sid, gid), view())
        self.assertEqual(artifacts._record(copy, gid, filename)['content'], content)
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, ?) '
                       'WHERE goal_id=? AND sequence=?', (f'$.{goal_prerequisite_drafts.STAGE_RECEIPT}[0].value',
                                                         '0042', gid, final['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '本階段核定值'):
            validate_database(copy.path)

    def test_delivered_field_revision_publishes_only_the_selected_change(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp
        from unittest.mock import patch

        parent = a.create_goal(self.store, self.sid, '交付母表', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename='清點原件.csv', content='地點,數量\n北門,2.40\n'),
            action('deliver', filenames=['清點原件.csv'], report='原件已交付。')))
        base = a.create_goal(self.store, self.sid,
            '讀取上一階段交付的「清點原件.csv」。交付「清點.json」，欄位依序為「地點」和「數量」。交付說明逐欄附來源。',
            parent_id=parent, file_delivery=True)
        original = '{\n  "地點" : "北門",\n  "數量" : 2.40\n}\n'
        completed = a.run_goal(self.store, self.sid, base, ScriptedEngine(
            action('read_previous_file', filename='清點原件.csv'),
            action('write_artifact', filename='清點.json', content=original),
            action('deliver', filenames=['清點.json'], report='清點已交付。')))
        self.assertEqual(completed['status'], 'report_ready')
        view = web_goals.read(self.store, self.sid, base)
        app = ChatApp(self.store, controlled=True)
        request = {'sid': self.sid, 'goal': base, 'fingerprint': view['fingerprint'], 'field': '地點',
                   'filename': '清點新版.csv', 'content': '\ufeff地點,數量\r\n南門,999\r\n', 'output': '清點-新版.json'}
        for invalid in (dict(request, fingerprint='0' * 64), dict(request, sid=self.store.new_session()),
                        dict(request, field='品名'), dict(request, content='地點\n南門\n西門\n'),
                        dict(request, output='清點.JSON'), dict(request, field='數量', content='數量\n無\n')):
            with self.assertRaises(ValueError):
                app.dispatch('revise-stage-field', invalid)
        self.assertEqual(len(a.goals(self.store, self.sid)), 2)

        draft = app.dispatch('revise-stage-field', request)
        child = draft['goal']
        self.assertEqual(draft['status'], 'pending')
        self.assertEqual(draft['field_revision']['retained'], ['數量'])
        self.assertEqual(app.dispatch('revise-stage-field', request)['goal'], child)
        with self.assertRaises(ValueError):
            app.dispatch('revise-stage-field', dict(request, content='地點\n西門\n'))
        self.assertEqual(web_goals.read(self.store, self.sid, base)['field_revision_child']['goal'], child)

        with patch.object(artifacts, 'deliver', side_effect=OSError('simulated interruption')):
            with self.assertRaises(OSError):
                a.run_goal(self.store, self.sid, child, ScriptedEngine(), expected_fingerprint=draft['fingerprint'])
        self.assertEqual(a.get_goal(self.store, self.sid, child)['status'], 'pending')
        self.assertEqual(a.get_goal(self.store, self.sid, base), completed)
        pending_dir = self.root / 'pending-restored'
        restore_backup(create_backup(self.store.path)['path'], pending_dir)
        from_backup = self._finish_field_revision(ChatApp(Store(pending_dir / 'assistant.sqlite3'), controlled=True), child)
        complete = self._finish_field_revision(app, child)
        self.assertEqual(from_backup['files'], complete['files'])
        self.assertEqual(app.mode, 'off')
        self.assertEqual(complete['status'], 'report_ready')
        self.assertEqual(complete['field_revision']['before']['value'], '北門')
        self.assertEqual(complete['field_revision']['after']['value'], '南門')
        self.assertEqual(web_goals.download(self.store, self.sid, child, '清點-新版.json',
            complete['files'][0]['sha256'])['content'], original.replace('北門', '南門'))
        self.assertEqual(web_goals.download(self.store, self.sid, base, '清點.json',
            view['files'][0]['sha256'])['content'], original)

        next_draft = app.dispatch('revise-stage-field', dict(request, goal=child, fingerprint=complete['fingerprint'],
            field='數量', filename='盤點.csv', content='數量,地點\n3.50,東門\n', output='清點-再版.json'))
        final = self._finish_field_revision(app, next_draft['goal'])
        copy_dir = self.root / 'revision-restored'
        restore_backup(create_backup(self.store.path)['path'], copy_dir)
        restored = Store(copy_dir / 'assistant.sqlite3')
        self.assertEqual(web_goals.download(restored, self.sid, final['goal'], '清點-再版.json',
            final['files'][0]['sha256'])['content'], original.replace('北門', '南門').replace('2.40', '3.50'))
        self.assertEqual(web_goals.read(restored, self.sid, final['goal'])['field_revision'], final['field_revision'])
        with restored.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json,"
                       "'$.stage_field_revision_result_v1.fields[0].filename','錯檔.csv') WHERE goal_id=? AND sequence=3",
                       (final['goal'],))
        with self.assertRaisesRegex(ValueError, '修正版'):
            validate_database(restored.path)

    def test_multiple_selected_fields_need_complete_typed_sources_before_saving(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        parent = a.create_goal(self.store, self.sid, '交付樣本', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename='複核原件.csv', content='庫位,份數,標示\n東庫,2,true\n'),
            action('deliver', filenames=['複核原件.csv'], report='已交付複核原件。')))
        base = a.create_goal(self.store, self.sid,
            '讀取上一階段交付的「複核原件.csv」。交付「複核.json」，欄位依序為「庫位」、「份數」和「標示」。交付說明逐欄附來源。',
            parent_id=parent, file_delivery=True)
        original = '{\n  "庫位" : "東庫",\n  "份數" : 2,\n  "標示" : true\n}\n'
        a.run_goal(self.store,self.sid,base,ScriptedEngine(
            action('read_previous_file',filename='複核原件.csv'),
            action('write_artifact',filename='複核.json',content=original),
            action('deliver',filenames=['複核.json'],report='已交付複核。')))
        view = web_goals.read(self.store, self.sid, base)
        app = ChatApp(self.store, controlled=True)
        self.addCleanup(app.close)
        request = {'sid': self.sid, 'goal': base, 'fingerprint': view['fingerprint'],
                   'fields': ['標示', '庫位'], 'filename': '複核新版.csv',
                   'content': '標示,份數,庫位\nfalse,99,西庫\n', 'output': '複核新版.json'}
        for invalid, detail in (
            (dict(request, content='庫位\n西庫\n'), '還缺 「標示」'),
            (dict(request, content='庫位,標示\n西庫,可能\n'), '「標示」的新版值'),
            (dict(request, fields=['庫位','庫位']), '只選一次'),
            (dict(request, fields=['庫位','日期']), '原交付已有來源'),
        ):
            with self.assertRaisesRegex(ValueError, detail):
                app.dispatch('revise-stage-field', invalid)
            self.assertIsNone(web_goals.read(self.store, self.sid, base)['field_revision_child'])
        draft = app.dispatch('revise-stage-field',request)
        self.assertEqual(app.dispatch('revise-stage-field',dict(request,fields=['庫位','標示']))['goal'],draft['goal'])

        pending_path = self.root / 'multiple-fields-pending'
        restore_backup(create_backup(self.store.path)['path'], pending_path)
        restored_app = ChatApp(Store(pending_path/'assistant.sqlite3'), controlled=True)
        self.addCleanup(restored_app.close)
        finished = self._finish_field_revision(restored_app, draft['goal'])
        file = finished['files'][0]
        changed = web_goals.download(restored_app.store,self.sid,draft['goal'],file['name'],file['sha256'])['content']
        self.assertEqual(changed, original.replace('東庫','西庫').replace('true','false'))
        self.assertEqual(finished['field_revision']['retained'], ['份數'])
        self.assertEqual([change['field'] for change in finished['field_revision']['changes']], ['庫位','標示'])
        followup = app.dispatch('revise-stage-field', dict(request, fields=['庫位','標示']))
        self.assertEqual(followup['goal'], draft['goal'])
        original_file = view['files'][0]
        self.assertEqual(web_goals.download(restored_app.store,self.sid,base,original_file['name'],
                                           original_file['sha256'])['content'], original)
        with restored_app.store.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json,"
                       "'$.stage_field_revision_request_v2.fields[0]', '份數') WHERE goal_id=? AND sequence=1",
                       (finished['goal'],))
        with self.assertRaisesRegex(ValueError, '修正版'):
            validate_database(restored_app.store.path)

    def test_pending_field_source_replacement_replays_and_keeps_reserved_files(self):
        from unittest.mock import patch
        from assistant import goal_stage_field_revisions as revisions, web_goals
        from assistant.html_chat import ChatApp

        intake = a.create_goal(self.store, self.sid, '交付原始複核表', file_delivery=True)
        a.run_goal(self.store, self.sid, intake, ScriptedEngine(
            action('write_artifact', filename='複核原表.csv', content='櫃位,件數\n東櫃,2\n'),
            action('deliver', filenames=['複核原表.csv'], report='已交付原表。')))
        base = a.create_goal(self.store, self.sid,
            '讀取上一階段交付的「複核原表.csv」。交付「複核基線.json」，欄位依序為「櫃位」和「件數」。交付說明逐欄附來源。',
            parent_id=intake, file_delivery=True)
        original = '{\n  "櫃位" : "東櫃",\n  "件數" : 2\n}\n'
        a.run_goal(self.store, self.sid, base, ScriptedEngine(
            action('read_previous_file', filename='複核原表.csv'),
            action('write_artifact', filename='複核基線.json', content=original),
            action('deliver', filenames=['複核基線.json'], report='已交付基線。')))
        app = ChatApp(self.store, controlled=True)
        self.addCleanup(app.close)
        before = web_goals.read(self.store, self.sid, base)
        request = {'sid': self.sid, 'goal': base, 'fingerprint': before['fingerprint'], 'field': '櫃位',
                   'filename': '暫收.csv', 'content': '櫃位\n南櫃\n', 'output': '核對後交付.json'}
        draft = app.dispatch('revise-stage-field', request)
        gid = draft['goal']
        initial = {'sid': self.sid, 'goal': gid, 'fingerprint': draft['fingerprint'], 'expected_model': None}
        edit = dict(request, goal=gid, fingerprint=draft['fingerprint'], replace_pending=True,
                    filename='確認.csv', content='櫃位\n北櫃\n')
        with lease(self.store, gid), self.assertRaises(LeaseBusy):
            app.dispatch('revise-stage-field', edit)
        self.assertEqual(draft['field_revision_options']['selected'], ['櫃位'])
        correct = app.dispatch('revise-stage-field', edit)
        self.assertEqual(correct['steps'], 2)
        self.assertNotEqual(correct['fingerprint'], initial['fingerprint'])
        with self.assertRaisesRegex(ValueError, '已變更'):
            app.dispatch('run-goal', initial)
        with self.assertRaisesRegex(ValueError, '已變更'):
            app.dispatch('revise-stage-field', edit)
        with patch.object(artifacts, 'deliver', side_effect=OSError('interrupted after writing')):
            with self.assertRaises(OSError):
                a.run_goal(self.store, self.sid, gid, ScriptedEngine(), expected_fingerprint=correct['fingerprint'])

        saved_file = artifacts._record(self.store, gid, request['output'])
        self.assertEqual(saved_file['content'], original.replace('東櫃', '北櫃'))
        current = web_goals.read(self.store, self.sid, gid)
        replacement = dict(edit, fingerprint=current['fingerprint'], content='櫃位\n外側架\n')
        with self.assertRaisesRegex(ValueError, '新的 JSON 檔名'):
            app.dispatch('revise-stage-field', replacement)
        latest = app.dispatch('revise-stage-field', dict(replacement, output='核對後另存.json'))
        self.assertEqual(latest['steps'], 3)
        pending = self.root / 'pending-replacement-restored'
        restore_backup(create_backup(self.store.path)['path'], pending)
        restored_app = ChatApp(Store(pending/'assistant.sqlite3'), controlled=True)
        self.addCleanup(restored_app.close)
        finished = self._finish_field_revision(restored_app, gid)
        self.assertEqual(finished['steps'], 5)
        self.assertIsNone(finished['field_revision_options'] and finished['field_revision_options'].get('pending'))
        file, = finished['files']
        self.assertEqual(file['name'], '核對後另存.json')
        self.assertEqual(web_goals.download(restored_app.store, self.sid, gid, file['name'], file['sha256'])['content'],
                         original.replace('東櫃', '外側架'))
        self.assertEqual(artifacts._record(restored_app.store, gid, request['output'])['content'], saved_file['content'])
        with self.assertRaisesRegex(ValueError, '已變更'):
            restored_app.dispatch('revise-stage-field', dict(replacement, fingerprint=finished['fingerprint']))
        with restored_app.store.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, ?) '
                       'WHERE goal_id=? AND sequence=3',
                       ('$.%s.request_sha256' % revisions.REPLACEMENT, '0'*64, gid))
        with self.assertRaisesRegex(ValueError, '修正版'):
            validate_database(restored_app.store.path)

    def test_multi_source_revision_keeps_selected_sources_and_rejects_duplicate_binding(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        parent = a.create_goal(self.store, self.sid, '交付查驗原件', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename='查驗.csv', content='櫃位,件數,單價\n北架,2,3.500\n'),
            action('deliver', filenames=['查驗.csv'], report='已交付原件。')))
        base = a.create_goal(self.store, self.sid,
            '讀取上一階段交付的「查驗.csv」。交付「查驗.json」，欄位依序為「櫃位」、「件數」和「單價」。交付說明逐欄附來源。',
            parent_id=parent, file_delivery=True)
        original = '{\n  "櫃位": "北架",\n  "件數": 2,\n  "單價": 3.500\n}\n'
        a.run_goal(self.store, self.sid, base, ScriptedEngine(
            action('read_previous_file', filename='查驗.csv'),
            action('write_artifact', filename='查驗.json', content=original),
            action('deliver', filenames=['查驗.json'], report='已核對。')))
        app = ChatApp(self.store, controlled=True)
        self.addCleanup(app.close)
        first = {'fields': ['櫃位'], 'filename': '倉庫查驗.csv', 'content': '櫃位,件數\n南架,99\n'}
        second = {'fields': ['件數'], 'filename': '盤點.csv', 'content': '櫃位,件數\n忽略這欄,7\n'}
        view = web_goals.read(self.store, self.sid, base)
        request = {'sid': self.sid, 'goal': base, 'fingerprint': view['fingerprint'],
                   'output': '查驗修正版.json', 'sources': [first, second]}
        with self.assertRaisesRegex(ValueError, '只能指定一份'):
            app.dispatch('revise-stage-field', dict(request, sources=[first, dict(second, fields=['櫃位'])]))
        self.assertIsNone(web_goals.read(self.store, self.sid, base)['field_revision_child'])
        prepared = app.dispatch('revise-stage-field', request)
        self.assertEqual(app.dispatch('revise-stage-field', dict(request, sources=[second, first]))['goal'],
                         prepared['goal'])
        self.assertEqual([(item['field'], item['after']['filename'], item['after']['citation'])
                          for item in prepared['field_revision']['changes']],
                         [('櫃位', '倉庫查驗.csv', '[修正版來源#1]'), ('件數', '盤點.csv', '[修正版來源#2]')])
        later = self.root / 'multi-source-restored'
        restore_backup(create_backup(self.store.path)['path'], later)
        restored = ChatApp(Store(later / 'assistant.sqlite3'), controlled=True)
        self.addCleanup(restored.close)
        complete = self._finish_field_revision(restored, prepared['goal'])
        published, = complete['files']
        payload = web_goals.download(restored.store, self.sid, complete['goal'], published['name'], published['sha256'])
        self.assertEqual(payload['content'], original.replace('北架', '南架').replace('"件數": 2', '"件數": 7'))
        self.assertEqual(complete['field_revision']['retained'], ['單價'])
        with restored.store.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json, ?, ?) "
                       "WHERE goal_id=? AND sequence=1",
                       ('$.stage_field_revision_request_v3.sources[1].content', second['content'].replace('7', '8'),
                        complete['goal']))
        with self.assertRaisesRegex(ValueError, '修正版'):
            validate_database(restored.store.path)

    def _finish_field_revision(self, app, goal):
        import time
        from assistant import web_goals

        view = web_goals.read(app.store, self.sid, goal)
        job = app.dispatch('run-goal', {'sid': self.sid, 'goal': goal, 'fingerprint': view['fingerprint'],
                                        'expected_model': None})
        self.assertTrue(job['local_lookup'])
        for _ in range(200):
            if not (state := app.status()).get('running'):
                self.assertFalse(state.get('error'), state)
                return web_goals.read(app.store, self.sid, goal)
            time.sleep(.025)
        self.fail('Local field revision did not finish')

    def test_web_stage_carries_the_selected_csv_and_checks_a_stale_selection(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        def previous(objective, value):
            gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
            body = f'品項,貼紙碼\n布袋,{value}\n'
            complete = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename='點交.csv', content=body),
                action('deliver', filenames=['點交.csv'], report=objective)))
            self.assertEqual(complete['status'], 'report_ready')
            return gid

        parent = previous('上一階段定案', 'F96')
        other = previous('同名檔案的演練', 'X82')
        app = ChatApp(self.store, controlled=True)
        view = web_goals.read(self.store, self.sid, parent)
        self.assertTrue(view['stage_eligible'])
        selection = {'goal': parent, 'fingerprint': view['fingerprint']}
        payload = {'sid': self.sid, 'objective': '請查讀上一階段交付的「點交.csv」。交付「複核.json」。',
                   'file_delivery': True, 'parent_stage': selection}
        with self.assertRaisesRegex(ValueError, '此對話'):
            app.dispatch('create-goal', {**payload, 'sid': self.store.new_session()})
        with self.assertRaisesRegex(ValueError, '已變更'):
            app.dispatch('create-goal', {**payload, 'parent_stage': {**selection, 'goal': other}})
        self.assertEqual(len(a.goals(self.store, self.sid)), 2)

        gid = app.dispatch('create-goal', payload)['goal']
        self.assertEqual(app.mode, 'off')
        self.assertEqual(web_goals.read(self.store, self.sid, gid)['previous_stage']['goal'], parent)
        engine = ScriptedEngine(action('read_previous_file', filename='點交.csv'),
                               action('write_artifact', filename='複核.json', content='{"貼紙碼":"F96"}'),
                               action('deliver', filenames=['複核.json'], report='貼紙碼 F96 [上一階段檔案#1]'))
        result = a.run_goal(self.store, self.sid, gid, engine, max_steps=3)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][0]['observation']['previous_file']['parent_goal_id'], parent)
        self.assertIn('布袋,F96', result['steps'][0]['observation']['previous_file']['content'])
        self.assertIn('布袋,F96', engine.prompts[1])
        self.assertNotIn('X82', engine.prompts[1])
        validate_database(self.store.path)

    def test_previous_stage_download_is_pinned_to_its_receipt_with_same_named_outputs(self):
        from assistant import web_goals

        filename = '點交.csv'

        def publish(title, label, *, parent=None):
            objective = f'{title}，交付「{filename}」。'
            gid = a.create_goal(self.store, self.sid, objective, file_delivery=True, parent_id=parent)
            text = f'品項,貼紙碼\n布袋,{label}\n'
            result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                action('write_artifact', filename=filename, content=text),
                action('deliver', filenames=[filename], report=title)))
            self.assertEqual(result['status'], 'report_ready')
            return gid, text, web_goals.read(self.store, self.sid, gid)['files'][0]

        parent, original, old = publish('前階段核定', 'F96')
        _, _, other = publish('另一份同名交付', 'X82')
        self.store.import_document_bytes(self.sid, '本階段補充.txt', '補充本階段的作業說明。'.encode('utf8'))
        child, revised, current = publish('本階段修正版', 'N24', parent=parent)
        view = web_goals.read(self.store, self.sid, child)
        self.assertEqual(view['previous_stage']['file_receipts'], [old])
        self.assertEqual(view['files'], [current])
        history = web_goals.download(self.store, self.sid, child, filename, old['sha256'], previous_stage=True)
        self.assertEqual(history, {**old, 'content': original})
        self.assertEqual(web_goals.download(self.store, self.sid, child, filename, current['sha256'])['content'], revised)
        with self.assertRaises(goal_guidance.StaleGuidance):
            web_goals.download(self.store, self.sid, parent, filename, old['sha256'])
        for entry in (current, other):
            with self.assertRaises(goal_guidance.StaleGuidance):
                web_goals.download(self.store, self.sid, child, filename, entry['sha256'], previous_stage=True)
        with self.assertRaises(goal_guidance.StaleGuidance):
            web_goals.download(self.store, self.store.new_session(), child, filename, old['sha256'], previous_stage=True)

        restored = self.root / 'previous-delivery-restored'
        restore_backup(create_backup(self.store.path)['path'], restored)
        clone = Store(restored / 'assistant.sqlite3')
        self.assertEqual(web_goals.download(clone, self.sid, child, filename, old['sha256'], previous_stage=True), history)
        with clone.connect() as db:
            db.execute('UPDATE autonomous_artifacts SET content=? WHERE goal_id=? AND file_key=?',
                       (original.replace('F96', 'ZZ7'), parent, filename.casefold()))
        with self.assertRaisesRegex(ValueError, '指紋不一致'):
            web_goals.download(clone, self.sid, child, filename, old['sha256'], previous_stage=True)

    def test_stage_upload_closes_one_missing_file_and_retains_the_prior_read(self):
        from assistant import web_goals
        from assistant.goal_guidance import StaleGuidance
        from assistant.html_chat import ChatApp

        name, missing = '檢核.csv', '定稿.CSV'
        parent = a.create_goal(self.store, self.sid, '前一階段', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename=name, content='批次,封條\n早班,A8\n'),
            action('deliver', filenames=[name], report='已交付檢核表。')))
        gid = a.create_goal(self.store, self.sid,
            f'請查讀上一階段交付的「{name}」與「{missing}」。交付「清冊.json」，欄位依序為「封條」和「地點」。',
            parent_id=parent, file_delivery=True)
        waiting = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read_previous_file', filename=name),
            action('ask', question=f'請補上「{missing}」的完整內容。', partial_result='封條 A8 [上一階段檔案#1]')))
        self.assertEqual(waiting['status'], 'needs_input')
        view = web_goals.read(self.store, self.sid, gid)
        self.assertEqual(view['stage_file_supplement'], missing)
        app = ChatApp(self.store, controlled=True)
        payload = {'sid': self.sid, 'goal': gid, 'fingerprint': view['fingerprint'], 'filename': missing,
                   'content': '批次,地點\n早班,南閘\n'}
        for wrong in (dict(payload, filename=name), dict(payload, content='欄,列\n少一格')):
            with self.assertRaises(ValueError):
                app.dispatch('supplement-stage-file', wrong)
        self.assertEqual(a.get_goal(self.store, self.sid, gid)['steps'], waiting['steps'])

        updated = app.dispatch('supplement-stage-file', payload)
        self.assertEqual(updated['status'], 'paused')
        self.assertIsNone(updated['stage_file_supplement'])
        self.assertEqual(self.store.documents(self.sid), [])
        self.assertEqual(app.mode, 'off')
        with self.assertRaises(StaleGuidance):
            app.dispatch('supplement-stage-file', payload)
        backup = create_backup(self.store.path)
        restored = self.root / 'stage-restored'
        restore_backup(backup['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        write = action('write_artifact', filename='清冊.json', content='{"早班":{"封條":"A8","地點":"南閘"}}')
        final = a.run_goal(copy, self.sid, gid, ScriptedEngine(
            '```json\n' + write + '\n```',
            action('deliver', filenames=['清冊.json'], report='封條 [上一階段檔案#1]，地點 [本階段補件#3]。')))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(final['steps'][:2], waiting['steps'])
        self.assertEqual(artifacts._record(copy, gid, '清冊.json')['content'], '{"封條":"A8","地點":"南閘"}')
        proof = final['steps'][-1]['observation']['previous_file_citations']
        self.assertEqual(proof[0]['parent_goal_id'], parent)
        self.assertEqual(proof[1]['supplement_goal_id'], gid)
        self.assertEqual(proof[1]['question_step'], 2)
        validate_database(copy.path)
        with copy.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json, "
                       "'$.previous_file.content', ?) WHERE goal_id=? AND sequence=3",
                       ('批次,地點\n早班,西閘\n', gid))
        with self.assertRaisesRegex(ValueError, '補件與目前缺檔問題'):
            validate_database(copy.path)

    def test_stage_field_delivery_waits_for_named_files_even_if_all_values_are_known(self):
        from assistant import web_goals

        parent = a.create_goal(self.store, self.sid, '核定總表', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename='總表.csv', content='盤數,封條\n12,S-4\n'),
            action('deliver', filenames=['總表.csv'], report='總表已交付。')))
        gid = a.create_goal(self.store, self.sid,
            '請查讀上一階段交付的「總表.csv」、「庫位.csv」和「簽收.csv」。'
            '交付「清冊.json」，欄位依序為「盤數」和「封條」。交付說明逐欄附來源。',
            parent_id=parent, file_delivery=True)
        proposal = action('write_artifact', filename='清冊.json', content='{"盤數":12,"封條":"S-4"}')
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read_previous_file', filename='總表.csv'), proposal))
        first = web_goals.read(self.store, self.sid, gid)
        self.assertEqual(first['stage_file_supplement'], '庫位.csv')
        self.assertIn('S-4', first['partial']['text'])
        self.assertFalse(first['files'])

        goal_stage_files.upload(self.store, self.sid, gid, first['fingerprint'], '庫位.csv', '庫位\n北庫\n')
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(proposal))
        second = web_goals.read(self.store, self.sid, gid)
        self.assertEqual(second['stage_file_supplement'], '簽收.csv')
        self.assertEqual(second['partial']['text'], first['partial']['text'])
        self.assertFalse(second['files'])

        goal_stage_files.upload(self.store, self.sid, gid, second['fingerprint'], '簽收.csv', '簽收\n已覆核\n')
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            proposal, action('deliver', filenames=['清冊.json'], report='已交付。')))
        final = web_goals.read(self.store, self.sid, gid)
        self.assertEqual(final['status'], 'report_ready')
        validate_database(self.store.path)

    def test_stage_field_delivery_preserves_the_independent_read_when_one_source_is_withdrawn(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        primary, pending, replacement = '原件.csv', '補件.csv', '新定稿.csv'
        parent = a.create_goal(self.store, self.sid, '交付兩份來源', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename=primary, content='批次,封條\n早班,A8\n'),
            action('write_artifact', filename=replacement, content='批次,地點\n早班,新北閘\n'),
            action('deliver', filenames=[primary, replacement], report='已交付原資料。')))
        objective = (f'請查讀上一階段交付的「{primary}」與「{pending}」。'
                     '交付「清冊.json」，欄位依序為「封條」和「地點」。交付說明逐欄附來源。')
        gid = a.create_goal(self.store, self.sid, objective, parent_id=parent, file_delivery=True)
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read_previous_file', filename=primary),
            action('ask', question=f'請補上「{pending}」的完整內容。')))
        view = web_goals.read(self.store, self.sid, gid)
        goal_stage_files.upload(self.store, self.sid, gid, view['fingerprint'], pending, '批次,地點\n早班,南門\n')
        upload_done = web_goals.read(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, f'不要再讀取上一階段交付的「{pending}」。',
                           expected_fingerprint=upload_done['fingerprint'])
        stale = action('write_artifact', filename='清冊.json', content='{"封條":"A8","地點":"南門"}')
        stopped = a.run_goal(self.store, self.sid, gid, ScriptedEngine(stale), max_steps=1)
        self.assertEqual(stopped['status'], 'needs_input')
        self.assertEqual(stopped['question'], '請提供「地點」仍適用的來源。')
        self.assertFalse(stopped['artifacts'])
        view = web_goals.read(self.store, self.sid, gid)
        self.assertIn('[上一階段檔案#1]', view['partial']['text'])
        self.assertNotIn('南門', view['partial']['text'])

        app = ChatApp(self.store, controlled=True)
        app.dispatch('reply-goal', {'sid': self.sid, 'goal': gid, 'fingerprint': view['fingerprint'],
                                   'answer': f'請查讀上一階段交付的「{replacement}」。'})
        final = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            stale, action('write_artifact', filename='清冊.json', content='{"封條":"A8","地點":"新北閘"}'),
            action('deliver', filenames=['清冊.json'], report='兩欄都見 [上一階段檔案#1]。')), max_steps=3)
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(final['steps'][:4], stopped['steps'])
        self.assertEqual(final['steps'][4]['action']['args']['filename'], replacement)
        self.assertIn(f'「封條」＝"A8" · 「{primary}」 [上一階段檔案#1]', final['result'])
        self.assertIn(f'「地點」＝"新北閘" · 「{replacement}」 [上一階段檔案#5]', final['result'])
        validate_database(self.store.path)
        with self.store.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json, "
                       "'$.stage_field_sources_v1.fields[0].filename', ?) WHERE goal_id=? AND sequence=7",
                       (replacement, gid))
        with self.assertRaisesRegex(ValueError, '保存的逐欄核對'):
            validate_database(self.store.path)

    def test_stage_type_revision_retains_verified_source_and_untouched_number_bytes(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        source = '接點.csv'
        parent = a.create_goal(self.store, self.sid, '登錄接點表', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename=source, content='偏差,上限\n0,1.2500\n'),
            action('deliver', filenames=[source], report='已交付原表。')))
        gid = a.create_goal(self.store, self.sid, f'查讀上一階段交付的「{source}」。'
                           '交付「接點.json」，欄位依序為「偏差」和「上限」。交付說明逐欄附來源。',
                           parent_id=parent, file_delivery=True)
        content = '{ "偏差" : "0", "上限" : 12500e-4 }'
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('read_previous_file', filename=source),
            action('write_artifact', filename='接點.json', content=content),
            action('deliver', filenames=['接點.json'], report='已交付。')))
        old = web_goals.read(self.store, self.sid, gid)
        draft = ChatApp(self.store, controlled=True).dispatch('revise-stage-field', {
            'sid': self.sid, 'goal': gid, 'fingerprint': old['fingerprint'], 'output': '接點修正.json',
            'types': {'偏差': 'number'},
        })
        result = a.run_goal(self.store, self.sid, draft['goal'], ScriptedEngine())
        self.assertEqual(result['status'], 'report_ready')
        proof = result['steps'][-1]['observation']['stage_field_revision_result_v1']
        self.assertEqual(proof['types'], {'偏差': 'number'})
        self.assertEqual([row['filename'] for row in proof['fields']], [source, source])
        self.assertEqual(artifacts._record(self.store, draft['goal'], '接點修正.json')['content'],
                         '{ "偏差" : 0, "上限" : 12500e-4 }')
        self.assertEqual(artifacts._record(self.store, gid, '接點.json')['content'], content)
        validate_database(self.store.path)

    def test_typed_stage_json_renders_exact_number_and_string_from_the_sources(self):
        from assistant import web_goals

        original, extra = '校準.csv', '銘牌.csv'
        parent = a.create_goal(self.store, self.sid, '登錄校準結果', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename=original, content='偏差\n-0\n'),
            action('deliver', filenames=[original], report='已交付校準表。')))
        gid = a.create_goal(self.store, self.sid, f'讀取上一階段交付的「{original}」和「{extra}」。'
                            '交付「校準.json」，欄位依序為「偏差」和「代號」。交付說明逐欄附來源。'
                            '「偏差」須為 JSON 數字。「代號」須為 JSON 字串。',
                            parent_id=parent, file_delivery=True)
        engine = ScriptedEngine()
        a.run_goal(self.store, self.sid, gid, engine)
        pending = web_goals.read(self.store, self.sid, gid)
        self.assertEqual(pending['stage_file_supplement'], extra)
        goal_stage_files.upload(self.store, self.sid, gid, pending['fingerprint'], extra, '代號\n007\n')
        result = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(engine.prompts, [])
        proof = result['steps'][-1]['observation']['stage_field_sources_v1']
        self.assertEqual(proof['types'], {'偏差': 'number', '代號': 'string'})
        self.assertEqual(artifacts._record(self.store, gid, '校準.json')['content'], '{"偏差":-0,"代號":"007"}')
        validate_database(self.store.path)

    def test_blank_stage_field_does_not_hide_the_real_source_conflict(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        original, extra = '校驗.csv', '接點.csv'
        parent = a.create_goal(self.store, self.sid, '校驗完成', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename=original, content='扭矩,閘位\n0,北閘\n'),
            action('deliver', filenames=[original], report='已交付校驗表。')))
        gid = a.create_goal(self.store, self.sid, f'請查讀上一階段交付的「{original}」和「{extra}」。'
                            '交付「合規.json」，欄位依序為「扭矩」和「閘位」。交付說明逐欄附來源。',
                            parent_id=parent, file_delivery=True)
        draft = action('write_artifact', filename='合規.json', content='{"扭矩":0,"閘位":"南閘"}')
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('read_previous_file', filename=original), draft))
        pending = web_goals.read(self.store, self.sid, gid)
        goal_stage_files.upload(self.store, self.sid, gid, pending['fingerprint'], extra, '扭矩,閘位\n ,南閘\n')
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(draft))
        question = web_goals.read(self.store, self.sid, gid)
        self.assertTrue(question['question'].startswith('要採用哪一份來源核對「閘位」'))
        self.assertIn('「扭矩」＝"0"', question['partial']['text'])
        self.assertFalse(question['files'])

        app = ChatApp(self.store, controlled=True)
        app.dispatch('reply-goal', {'sid': self.sid, 'goal': gid, 'fingerprint': question['fingerprint'],
                                   'answer': f'「閘位」採用「{extra}」。'})
        completed = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            draft, action('deliver', filenames=['合規.json'], report='交付合規資料。')))
        self.assertEqual(completed['status'], 'report_ready')
        proof = completed['steps'][-1]['observation']['stage_field_sources_v1']['fields']
        self.assertEqual([row['filename'] for row in proof], [original, extra])
        validate_database(self.store.path)

    def test_equal_stage_fields_can_choose_and_revoke_independent_sources(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        names = ['輪班原件.csv', '輪班補件.csv']
        parent = a.create_goal(self.store, self.sid, '早班清冊', file_delivery=True)
        csv = '批次,封條,地點\n早班,A8,北閘\n'
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename=names[0], content=csv),
            action('deliver', filenames=[names[0]], report='已交付。')))
        goal = a.create_goal(self.store, self.sid, f'請查讀上一階段交付的「{names[0]}」與「{names[1]}」。'
                             '交付「清冊.json」，欄位依序為「封條」和「地點」。交付說明逐欄附來源。',
                             parent_id=parent, file_delivery=True)
        a.run_goal(self.store, self.sid, goal, ScriptedEngine(
            action('read_previous_file', filename=names[0]), action('ask', question=f'請補上「{names[1]}」的完整內容。')))
        waiting = web_goals.read(self.store, self.sid, goal)
        goal_stage_files.upload(self.store, self.sid, goal, waiting['fingerprint'], names[1], csv)
        draft = action('write_artifact', filename='清冊.json', content='{"封條":"A8","地點":"北閘"}')
        a.run_goal(self.store, self.sid, goal, ScriptedEngine(draft), max_steps=1)

        def reply(store, view, value):
            return ChatApp(store, controlled=True).dispatch('reply-goal', {'sid': self.sid, 'goal': goal,
                'fingerprint': view['fingerprint'], 'answer': value})

        first = web_goals.read(self.store, self.sid, goal)
        self.assertIn('核對「封條」', first['question'])
        with self.assertRaisesRegex(ValueError, '來源選擇'):
            reply(self.store, first, f'「地點」採用「{names[1]}」。')
        second = reply(self.store, first, f'採用「{names[1]}」。')
        self.assertIn('核對「地點」', second['question'])
        self.assertEqual(second['stage_field_choices'], [{'field': '封條', 'filename': names[1]}])
        with self.assertRaisesRegex(ValueError, '已變更'):
            reply(self.store, first, f'採用「{names[0]}」。')
        saved = reply(self.store, second, names[0])
        self.assertEqual(saved['status'], 'paused')
        self.assertEqual(len(saved['stage_field_choices']), 2)

        backup = create_backup(self.store.path)
        restore_backup(backup['path'], self.root/'restored-field-choices')
        store = Store(self.root/'restored-field-choices/assistant.sqlite3')
        saved = web_goals.read(store, self.sid, goal)
        revoked = reply(store, saved, '撤回「封條」的來源選擇。')
        self.assertIn('核對「封條」', revoked['question'])
        self.assertIn('地點', revoked['partial']['text'])
        self.assertNotIn('封條', revoked['partial']['text'])
        self.assertEqual(revoked['stage_field_choices'], [{'field': '地點', 'filename': names[0]}])
        ready = reply(store, revoked, f'「封條」採用「{names[0]}」。')
        result = a.run_goal(store, self.sid, goal, ScriptedEngine(draft,
            action('deliver', filenames=['清冊.json'], report='已交付。')), max_steps=2)
        self.assertEqual(ready['status'], 'paused')
        self.assertEqual(result['status'], 'report_ready')
        proof = result['steps'][-1]['observation']['stage_field_sources_v1']
        self.assertEqual([row['filename'] for row in proof['fields']], [names[0], names[0]])
        self.assertEqual([step['action']['tool'] for step in result['steps']].count('read_previous_file'), 1)
        validate_database(store.path)
        with store.connect() as db:
            db.execute("UPDATE autonomous_steps SET observation_json=json_set(observation_json, "
                       "'$.stage_field_source_event_v1.anchor', 999) WHERE goal_id=? AND sequence=5", (goal,))
        with self.assertRaisesRegex(ValueError, '來源選擇'):
            validate_database(store.path)

    def test_handoff_is_explicit_immutable_and_keeps_evidence_roles(self):
        parent = self.parent()
        before = a.get_goal(self.store, self.sid, parent)
        ordinary = a.create_goal(self.store, self.sid, '計算費用')
        self.assertIsNone(a.get_goal(self.store, self.sid, ordinary)['previous_stage'])
        child = a.create_goal(self.store, self.sid, '沿用已選方案計算費用', parent_id=parent)
        result = a.get_goal(self.store, self.sid, child)
        self.assertEqual(result['status'], 'pending')
        self.assertEqual(result['steps'], [])
        previous = result['previous_stage']
        self.assertEqual(previous['report'], before['result'])
        self.assertIn('已確認採用方案甲', previous['user_notes'])
        self.assertEqual(previous['recorded_status'], 'report_ready')
        self.assertEqual(a.get_goal(self.store, self.sid, parent), before)
        a.update(self.store, parent, 'report_ready', result='後來的不同內容')
        self.assertEqual(a.get_goal(Store(self.store.path), self.sid, child)['previous_stage'], previous)

    def test_ancestor_tools_are_not_copied_and_citations_require_fresh_read(self):
        did = self.attach('每月120元')
        parent = a.create_goal(self.store, self.sid, '比較方案')
        self.store.remember('PRIVATE_TOOL_ONLY', 'preference')
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(action('recall', query='偏好'),
            action('read', document_id=did, start_line=1, end_line=1),
            action('finish', report=f'每月120元[D{did}:L1]')))
        child = a.create_goal(self.store, self.sid, '沿用方案計算年費', parent_id=parent)
        engine = ScriptedEngine(action('finish', report=f'年費1440元[D{did}:L1]'),
            action('read', document_id=did, start_line=1, end_line=1),
            action('calculate', operation='product', values=['120', '12']),
            action('finish', report=f'年費1440元[D{did}:L1]'))
        result = a.run_goal(self.store, self.sid, child, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['steps'][0]['action']['tool'], 'invalid')
        self.assertNotIn('PRIVATE_TOOL_ONLY', '\n'.join(engine.prompts))
        payload = json.loads(engine.prompts[0].split('目標與已觀察資料：\n')[1])
        self.assertEqual(payload['steps'], [])
        self.assertEqual(payload['documents'][0]['line_count'], 1)
        self.assertNotIn('steps', payload['previous_stage'])

    def delivered_parent(self):
        parent = a.create_goal(self.store, self.sid, '交付當期排程。', file_delivery=True)
        done = a.run_goal(self.store,self.sid,parent,ScriptedEngine(
            action('write_artifact',filename='booking.json',content='{"room":"青杉間","participants":["研秋"]}'),
            action('write_artifact',filename='draft.txt',content='未交付的內部草稿'),
            action('deliver',filenames=['booking.json'],report='已交付 booking.json。'),
        ),max_steps=3)
        self.assertEqual(done['status'],'report_ready')
        return parent

    def test_explicit_prior_file_read_uses_delivered_bytes_and_survives_restore(self):
        parent = self.delivered_parent()
        original = artifacts.directory(self.store,parent)/'booking.json'
        original.write_text('{"room":"本機另改","participants":["誤用"]}',encoding='utf-8')
        child = a.create_goal(self.store,self.sid,
                              '正式改期。用上一階段實際交付的 booking.json 內的participants 和 room。',
                              parent_id=parent)
        unauthorized = ScriptedEngine(
            action('read_previous_file',filename='draft.txt'),
            action('ask',question='請重新匯入 booking.json。'),
        )
        paused = a.run_goal(self.store,self.sid,child,unauthorized,max_steps=2)
        self.assertEqual(paused['status'],'paused')
        rejected, read = paused['steps']
        self.assertEqual(rejected['action']['tool'],'invalid')
        self.assertEqual(read['action']['tool'],'read_previous_file')
        saved = read['observation']['previous_file']
        self.assertEqual(saved['content'],'{"room":"青杉間","participants":["研秋"]}')
        self.assertEqual(saved['parent_goal_id'],parent)
        self.assertEqual(saved['delivery_sequence'],3)
        self.assertEqual(read['observation']['previous_file_recovery'],{'before_tool':'ask'})
        self.assertNotIn('未交付的內部草稿','\n'.join(unauthorized.prompts))
        self.assertNotIn('青杉間',unauthorized.prompts[0])
        self.assertIn('本機另改',original.read_text(encoding='utf-8'))

        backup = create_backup(self.store.path,self.root/'prior-read.paibackup')
        restore_backup(backup['path'],self.root/'prior-restored')
        restored = Store(self.root/'prior-restored'/'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored,self.sid,child),paused)
        engine = ScriptedEngine(action('finish',report='場地青杉間，研秋參加。[上一階段檔案#2]'))
        result = a.run_goal(restored,self.sid,child,engine,max_steps=1)
        self.assertEqual(result['status'],'report_ready')
        self.assertIn('青杉間',engine.prompts[0])
        self.assertNotIn('本機另改',engine.prompts[0])
        self.assertEqual(result['steps'][-1]['observation']['previous_file_citations'][0]['sha256'],saved['sha256'])
        validate_database(restored.path)
        with restored.connect() as db:
            changed = {**read['observation'],'previous_file':{**saved,'content':'換成不同內容'}}
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=2',
                       (json.dumps(changed,ensure_ascii=False),child))
        with self.assertRaisesRegex(ValueError,'上一階段檔案查讀'):
            validate_database(restored.path)

    def test_prior_file_scope_excludes_inherited_quotes_and_non_delivered_files(self):
        parent = self.delivered_parent()
        for objective, ancestor in (
            ('請核對排程摘要。',parent),
            ('範例：「請用上一階段實際交付的 booking.json」。只核對摘要。',parent),
            ('是否能讀上一階段已交付的 booking.json？',parent),
            ('若可行，請讀上一階段已交付的 booking.json。',parent),
            ('請用上一階段實際交付的 booking.json。',None),
        ):
            with self.subTest(objective=objective,ancestor=ancestor):
                child = a.create_goal(self.store,self.sid,objective,parent_id=ancestor)
                engine = ScriptedEngine(action('read_previous_file',filename='booking.json'))
                result = a.run_goal(self.store,self.sid,child,engine,max_steps=1)
                self.assertEqual(result['steps'][0]['action']['tool'],'invalid')
                self.assertNotIn('previous_stage_files',engine.prompts[0])
                self.assertNotIn('青杉間',engine.prompts[0])
        child = a.create_goal(self.store,self.sid,'請讀取上一階段已交付的「draft.txt」。',parent_id=parent)
        engine = ScriptedEngine(action('ask',question='請提供正式稿。'))
        result = a.run_goal(self.store,self.sid,child,engine,max_steps=1)
        self.assertEqual(result['status'],'needs_input')
        self.assertNotIn('未交付的內部草稿',engine.prompts[0])

    def test_one_request_reads_multiple_deliveries_and_preserves_each_source_on_restore(self):
        parent = a.create_goal(self.store,self.sid,'交付本批資料。',file_delivery=True)
        a.run_goal(self.store,self.sid,parent,ScriptedEngine(
            action('write_artifact',filename='names.json',content='{"驗收人":"庭嵐"}'),
            action('write_artifact',filename='點交與查驗.md',content='本批交付方式：雙人核簽。'),
            action('write_artifact',filename='secret.txt',content='未交付草稿'),
            action('deliver',filenames=['names.json','點交與查驗.md'],report='已交付本批資料。'),
        ),max_steps=4)
        child = a.create_goal(self.store,self.sid,'請查讀上一階段已交付的「names.json」和「點交與查驗.md」。',parent_id=parent)
        engine = ScriptedEngine(action('ask',question='請重匯兩份檔案。'),action('ask',question='還缺哪個檔案？'))
        paused = a.run_goal(self.store,self.sid,child,engine,max_steps=2)
        self.assertEqual(paused['status'],'paused')
        reads = [step['observation']['previous_file'] for step in paused['steps']]
        self.assertEqual([read['filename'] for read in reads],['names.json','點交與查驗.md'])
        catalog = json.loads(engine.prompts[0].split('目標與已觀察資料：\n')[1])['previous_stage_files']
        self.assertEqual(catalog,[
            {'available':True,'filename':'names.json'},{'available':True,'filename':'點交與查驗.md'},
        ])
        self.assertNotIn('未交付草稿','\n'.join(engine.prompts))
        backup = create_backup(self.store.path,self.root/'combined.paibackup')
        restore_backup(backup['path'],self.root/'combined-restored')
        restored = Store(self.root/'combined-restored'/'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored,self.sid,child),paused)
        view = goal_guidance.snapshot(restored,self.sid,child)
        goal_guidance.save(restored,self.sid,child,'不用再查讀上一階段已交付的點交與查驗.md。交付方式改成封盒。',
                           expected_fingerprint=view['fingerprint'])
        continue_engine = ScriptedEngine(
            action('finish',report='兩欄照舊。[上一階段檔案#2]'),
            action('finish',report='驗收人庭嵐。[上一階段檔案#1]\n交付方式封盒。[更正#1]'),
        )
        result = a.run_goal(restored,self.sid,child,continue_engine,max_steps=2)
        self.assertEqual(result['steps'][2]['action']['tool'],'invalid')
        self.assertEqual(result['status'],'report_ready')
        self.assertNotIn('雙人核簽','\n'.join(continue_engine.prompts))
        self.assertIn('庭嵐',continue_engine.prompts[0])
        proof = result['steps'][-1]['observation']['previous_file_citations']
        self.assertEqual([citation['filename'] for citation in proof],['names.json'])
        validate_database(restored.path)

    def test_stage_file_lists_require_definite_valid_filenames_and_preserve_embedded_joiners(self):
        for join in ('、','，',',','與','和','及','以及','跟'):
            with self.subTest(join=join):
                objective = f'用上一階段已交付的「甲和乙.md」{join}`新 名單.json` 內的欄位。'
                self.assertEqual(list(goal_stage_files.requested(objective,[],[],1)),['甲和乙.md','新 名單.json'])
        for tail in (
            'A.md 或 B.md',
            'A.md 和',
            'A.md 和 .\\B.md',
            'A.md 和 NUL.txt',
            'A.md 和 （其他可用文件）',
        ):
            with self.subTest(tail=tail):
                self.assertEqual(goal_stage_files.requested('請讀上一階段已交付的 '+tail+'。',[],[],1),{})
        objective = '用上一階段已交付的 A.md、B.md 與 C.md。'
        guidance = [{'notes_start':3,'steps_seen':1,'content':'本階段請勿再讀上一階段已交付的 A.md 和 B.md。'}]
        self.assertEqual(list(goal_stage_files.requested(objective,[],guidance,1)),['a.md','b.md','c.md'])
        self.assertEqual(list(goal_stage_files.requested(objective,[],guidance,2)),['c.md'])

    def test_saved_user_guidance_can_revoke_and_restore_previous_file_read_scope(self):
        parent = self.delivered_parent()
        child = a.create_goal(self.store,self.sid,'請讀取上一階段已交付的「booking.json」。',parent_id=parent)
        read_engine = ScriptedEngine(action('read_previous_file',filename='booking.json'))
        a.run_goal(self.store,self.sid,child,read_engine,max_steps=1)
        view = goal_guidance.snapshot(self.store,self.sid,child)
        goal_guidance.save(self.store,self.sid,child,'這次請勿再讀取上一階段已交付的 booking.json。',
                           expected_fingerprint=view['fingerprint'])
        engine = ScriptedEngine(
            action('finish',report='引用舊檔。[上一階段檔案#1]'),
            action('ask',question='請問目前場地為何？'),
        )
        result = a.run_goal(self.store,self.sid,child,engine,max_steps=2)
        self.assertEqual(result['steps'][1]['action']['tool'],'invalid')
        self.assertNotIn('青杉間','\n'.join(engine.prompts))
        self.assertEqual(result['status'],'needs_input')
        a.reply(self.store,self.sid,child,'請用上一階段已交付的 booking.json 的資料。',
                expected_fingerprint=reply_snapshot(self.store,self.sid,child)['fingerprint'])
        result = a.run_goal(self.store,self.sid,child,ScriptedEngine(
            action('finish',report='場地為青杉間。[上一階段檔案#1]'),
        ),max_steps=1)
        self.assertEqual(result['status'],'report_ready')
        validate_database(self.store.path)

    def test_current_source_changes_are_marked_and_removed_sources_stay_unavailable(self):
        did = self.attach('舊費用120元')
        parent = self.parent()
        self.attach('新費用150元')
        child = a.create_goal(self.store, self.sid, '依目前文件重算', parent_id=parent)
        self.assertFalse(a.get_goal(self.store, self.sid, child)['previous_stage']['sources_match_current'])
        result = a.run_goal(self.store, self.sid, child, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=1)), max_steps=1)
        self.assertIn('150元', result['steps'][0]['observation']['excerpts'][0]['text'])
        self.store.detach_document(self.sid, did)
        detached = a.create_goal(self.store, self.sid, '再核對', parent_id=parent)
        result = a.run_goal(self.store, self.sid, detached, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=1)), max_steps=1)
        self.assertEqual(result['sources'], [])
        self.assertEqual(result['steps'][0]['observation']['requested_ranges'][0]['status'], 'document_not_attached')

    def test_withdrawn_stage_question_is_hidden_but_its_user_reply_remains_available(self):
        parent = self.delivered_parent()
        child = a.create_goal(self.store, self.sid,
            '請讀取上一階段已交付的「booking.json」。核對本次集合資訊。', parent_id=parent)
        question = '前次場地青杉間 [上一階段檔案#1]，請提供本次集合地點？'
        waiting = a.run_goal(self.store, self.sid, child, ScriptedEngine(
            action('read_previous_file', filename='booking.json'), action('ask', question=question)))
        self.assertEqual(waiting['status'], 'needs_input')
        reply = '本次集合地點已確認為北門警衛室。'
        a.reply(self.store, self.sid, child, reply,
                expected_fingerprint=reply_snapshot(self.store, self.sid, child)['fingerprint'])
        view = goal_guidance.snapshot(self.store, self.sid, child)
        guidance = '交付文字用繁體中文。'
        goal_guidance.save(self.store, self.sid, child, guidance, expected_fingerprint=view['fingerprint'])
        current_question = '請確認本次集合時間？'
        a.run_goal(self.store, self.sid, child, ScriptedEngine(action('ask', question=current_question)))
        a.reply(self.store, self.sid, child, '上午九點集合。',
                expected_fingerprint=reply_snapshot(self.store, self.sid, child)['fingerprint'])
        view = goal_guidance.snapshot(self.store, self.sid, child)
        goal_guidance.save(self.store, self.sid, child,
                           '不用再讀上一階段已交付的「booking.json」。',
                           expected_fingerprint=view['fingerprint'])
        backup = create_backup(self.store.path)
        restored = self.root / 'restored-reply-scope'
        restore_backup(backup['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        engine = ScriptedEngine(action('finish', report='北門警衛室。[補充#2] 上午九點集合。[補充#3]'))
        result = a.run_goal(copy, self.sid, child, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertNotIn('青杉間', engine.prompts[0])
        self.assertIn(reply, engine.prompts[0])
        self.assertIn(guidance, engine.prompts[0])
        self.assertIn(current_question, engine.prompts[0])
        self.assertEqual([row['question'] for row in result['reply_sources']], [question, current_question])
        validate_database(copy.path)

    def test_withdrawn_stage_source_does_not_keep_its_cited_draft_current(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        parent = a.create_goal(self.store, self.sid, '交付兩份查驗來源。', file_delivery=True)
        a.run_goal(self.store, self.sid, parent, ScriptedEngine(
            action('write_artifact', filename='封條.md', content='封條碼：W42-GARNET-93'),
            action('write_artifact', filename='路線.md', content='路線碼：R73-CEDAR-29'),
            action('deliver', filenames=['封條.md', '路線.md'], report='已交付兩份來源。')))
        child = a.create_goal(self.store, self.sid,
            '請查讀上一階段已交付的「封條.md」和「路線.md」。整理交接檔案。',
            parent_id=parent, file_delivery=True)
        withdrawn, retained = '封條草稿.md', '路線草稿.md'
        draft = '封條 W42-GARNET-93。[上一階段檔案#1]'
        current = '路線 R73-CEDAR-29。[上一階段檔案#2]'
        before = a.run_goal(self.store, self.sid, child, ScriptedEngine(
            action('read_previous_file', filename='封條.md'),
            action('read_previous_file', filename='路線.md'),
            action('write_artifact', filename=withdrawn, content=draft),
            action('write_artifact', filename=retained, content=current)), max_steps=4)
        self.assertEqual(before['status'], 'paused')
        observed = [step['observation'].get('previous_file_citations') for step in before['steps']]
        self.assertEqual([step['action']['tool'] for step in before['steps']],
                         ['read_previous_file', 'read_previous_file', 'write_artifact', 'write_artifact'], before['steps'])
        self.assertEqual(observed[2][0]['filename'], '封條.md')
        view = web_goals.read(self.store, self.sid, child)
        self.assertEqual(view['previous_stage']['active_files'], ['封條.md', '路線.md'])
        app = ChatApp(self.store, controlled=True)
        updated = app.dispatch('reply-goal', {'sid': self.sid, 'goal': child, 'fingerprint': view['fingerprint'],
                               'work_guidance': True, 'answer': '本階段不用再讀上一階段已交付的「封條.md」。'})
        self.assertEqual(updated['previous_stage']['active_files'], ['路線.md'])
        self.assertEqual(updated['previous_stage']['file_receipts'], view['previous_stage']['file_receipts'])
        self.assertEqual(app.mode, 'off')
        backup = create_backup(self.store.path)
        restored = self.root / 'source-withdrawn'
        restore_backup(backup['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        self.assertEqual(web_goals.read(copy, self.sid, child)['previous_stage']['active_files'], ['路線.md'])
        engine = ScriptedEngine(
            action('deliver', filenames=[withdrawn], report='將草稿正式交付。'),
            action('write_artifact', filename='改名封條.md', content=draft),
            action('deliver', filenames=[retained], report='已交付現行路線。[上一階段檔案#2]'))
        result = a.run_goal(copy, self.sid, child, engine, max_steps=3)
        with self.subTest('prompt'):
            self.assertNotIn('W42-GARNET-93', '\n'.join(engine.prompts))
            self.assertIn('R73-CEDAR-29', engine.prompts[0])
        with self.subTest('delivery'):
            self.assertEqual([step['action']['tool'] for step in result['steps'][4:]],
                             ['invalid', 'invalid', 'deliver'])
            self.assertEqual(result['status'], 'report_ready')
            self.assertEqual(result['steps'][-1]['action']['args']['filenames'], [retained])
            self.assertEqual({row['name'] for row in result['artifacts']}, {withdrawn, retained})
        self.assertEqual(artifacts._record(copy, child, withdrawn)['content'], draft)
        self.assertEqual(result['steps'][:4], before['steps'])
        validate_database(copy.path)

    def test_withdrawn_stage_source_reopens_its_pending_question_for_recheck(self):
        from assistant import web_goals
        from assistant.html_chat import ChatApp

        parent = self.delivered_parent()
        prior = '請確認是否仍在青杉間集合 [上一階段檔案#1]？'
        independent = '請確認本次集合時間？'
        app = ChatApp(self.store, controlled=True)
        children = []
        for question, expected in ((prior, 'paused'), (independent, 'needs_input')):
            with self.subTest(question=question):
                child = a.create_goal(self.store, self.sid,
                    '請讀取上一階段已交付的「booking.json」。整理本次集合資訊。',
                    parent_id=parent, file_delivery=True)
                children.append(child)
                original = a.run_goal(self.store, self.sid, child, ScriptedEngine(
                    action('read_previous_file', filename='booking.json'),
                    action('ask', question=question, partial_result='舊場地青杉間 [上一階段檔案#1]。')))
                self.assertEqual(original['status'], 'needs_input')
                view = web_goals.read(self.store, self.sid, child)
                after = app.dispatch('reply-goal', {'sid':self.sid,'goal':child,'fingerprint':view['fingerprint'],
                    'work_guidance':True,'answer':'本階段不用再讀上一階段已交付的「booking.json」。'})
                self.assertEqual(after['status'], expected)
                self.assertEqual(after['question'], question if expected=='needs_input' else '')
                self.assertEqual(after['can_reply'], expected=='needs_input')
                self.assertEqual(a.get_goal(self.store, self.sid, child)['steps'], original['steps'])
        self.assertEqual(app.mode, 'off')
        backup = create_backup(self.store.path)
        restored = self.root / 'withdrawn-question'
        restore_backup(backup['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        self.assertEqual(web_goals.read(copy, self.sid, children[1])['question'], independent)
        engine = ScriptedEngine(action('ask', question='請提供本次集合地點？'))
        reopened = a.run_goal(copy, self.sid, children[0], engine, max_steps=1)
        self.assertEqual(reopened['question'], '請提供本次集合地點？')
        self.assertNotIn('青杉間', engine.prompts[0])
        validate_database(copy.path)

    def test_unfinished_wrong_session_and_active_parent_do_not_create_children(self):
        pending = a.create_goal(self.store, self.sid, '尚未完成')
        parent = self.parent()
        before = a.goals(self.store, self.sid)
        with self.assertRaises(ValueError):
            a.create_goal(self.store, self.sid, '不能跳過', parent_id=pending)
        with self.assertRaises(ValueError):
            a.create_goal(self.store, self.store.new_session(), '不同對話', parent_id=parent)
        with lease(self.store, parent), self.assertRaises(LeaseBusy):
            a.create_goal(self.store, self.sid, '仍被持有', parent_id=parent)
        self.assertEqual(a.goals(self.store, self.sid), before)

    def test_handoff_insert_failure_rolls_back_child_goal(self):
        parent = self.parent()
        with self.store.connect() as db:
            db.execute("CREATE TRIGGER reject_handoff BEFORE INSERT ON autonomous_handoffs BEGIN SELECT RAISE(ABORT, 'test refusal'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            a.create_goal(self.store, self.sid, '不應留下半份新目標', parent_id=parent)
        self.assertEqual(len(a.goals(self.store, self.sid)), 1)
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM autonomous_handoffs').fetchone()[0], 0)

    def test_backup_roundtrip_and_v019_migration_preserve_existing_goals(self):
        parent = self.parent()
        child = a.create_goal(self.store, self.sid, '下一階段', parent_id=parent)
        original = a.get_goal(self.store, self.sid, child)
        backup = create_backup(self.store.path)
        target = self.root / 'restored'
        restore_backup(backup['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, child), original)
        with restored.connect() as db:
            db.execute('DROP TABLE autonomous_handoffs')
        self.assertNotIn('autonomous_handoffs', validate_database(restored.path))
        legacy = create_backup(restored.path)
        restore_backup(legacy['path'], self.root / 'legacy')
        upgraded = Store(self.root / 'legacy' / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(upgraded, self.sid, parent)['result'], '方案甲的工作成果')
        self.assertIsNone(a.get_goal(upgraded, self.sid, child)['previous_stage'])

    def test_backup_rejects_cross_session_links(self):
        parent = self.parent()
        other = a.create_goal(self.store, self.store.new_session(), '另一個對話')
        with self.store.connect() as db:
            db.execute('INSERT INTO autonomous_handoffs(goal_id,parent_goal_id,context_json) VALUES(?,?,?)', (other, parent, '{}'))
        with self.assertRaisesRegex(ValueError, '同一對話'):
            validate_database(self.store.path)

    def test_only_immediate_stage_is_carried_and_chat_has_relationship_not_content(self):
        parent = self.parent('FIRST_STAGE_PRIVATE_REPORT')
        child = a.create_goal(self.store, self.sid, '第二階段', parent_id=parent)
        a.run_goal(self.store, self.sid, child, ScriptedEngine(action('finish', report='SECOND_STAGE_REPORT')))
        grandchild = a.create_goal(self.store, self.sid, '第三階段', parent_id=child)
        previous = a.get_goal(self.store, self.sid, grandchild)['previous_stage']
        self.assertNotIn('FIRST_STAGE_PRIVATE_REPORT', json.dumps(previous))
        self.assertEqual(previous['report'], 'SECOND_STAGE_REPORT')
        context = goal_context(self.store, self.sid)
        self.assertEqual(context['goals'][0]['parent_goal_id'], child)
        self.assertNotIn('SECOND_STAGE_REPORT', json.dumps(context))

    def test_cli_creates_followup_without_model_and_rejects_invalid_combination(self):
        parent = self.parent()
        base = [sys.executable, '-m', 'assistant', '--data-dir', str(self.root), '--session', self.sid]
        result = subprocess.run([*base, '--new-goal', '計算年費', '--from-goal', parent], capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['previous_stage']['parent_goal_id'], parent)
        result = subprocess.run([*base, '--goal-status', parent, '--from-goal', parent], capture_output=True)
        self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
