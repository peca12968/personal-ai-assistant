from assistant.goal_replies import snapshot as reply_snapshot
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from assistant import autonomy as a
from assistant.answer_runs import LeaseBusy, lease
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import EngineError
from assistant.store import Store
from assistant.autonomy_status import goal_context


def action(tool, **args):
    return json.dumps({'tool': tool, 'args': args, 'note': '執行必要步驟'}, ensure_ascii=False)


class ScriptedEngine:
    def __init__(self, *answers):
        self.answers = iter(answers)
        self.prompts = []

    def answer(self, prompt, cancel=None):
        self.prompts.append(prompt)
        value = next(self.answers)
        return value() if callable(value) else value


class AutonomyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()

    def goal(self, objective='整理文件並完成可用成果'):
        return a.create_goal(self.store, self.sid, objective)

    def attach(self, content, sid=None, name='note.txt'):
        path = self.root / name
        path.write_text(content, encoding='utf-8')
        return self.store.attach_document(sid or self.sid, path)

    def test_tool_loop_uses_observations_and_persists_report(self):
        did = self.attach('方案甲費用120元\n方案乙費用80元\n保留30天')
        gid = self.goal()
        report = f'合計200元。[D{did}:L1-L2]'
        engine = ScriptedEngine(action('search', query='費用'),
            action('read', document_id=did, start_line=1, end_line=3),
            action('calculate', operation='sum', values=['120', '80']), action('finish', report=report))
        result = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(result['result'], report)
        self.assertIn('保留30天', engine.prompts[2])
        self.assertIn('"exact": "200"', engine.prompts[3])
        self.assertEqual(result['steps'][-1]['observation']['citation_checks'][0]['range_valid'], True)
        self.assertEqual(a.get_goal(Store(self.store.path), self.sid, gid), result)
        self.assertEqual(a.run_goal(self.store, self.sid, gid, None), result)

    def test_local_document_prompt_retains_current_answer_and_exact_prior_observations(self):
        did = self.attach('本批領取規則\n箱數以使用者補答為準。\n取件口為北窗。')
        gid = self.goal('核對本批箱數和取件口，附上直接來源。')
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=3), action('ask', question='本批有幾箱？')))
        a.reply(self.store, self.sid, gid, '原估六箱，本批正式改為四箱。',
                expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        expected = f'箱數四箱 [補充#2]\n取件口北窗 [D{did}:L3]'
        engine = ScriptedEngine('```json\n' + action('finish', report=expected) + '\n```')
        engine.describe = lambda: {'model': 'Qwen3.8-27B', 'runs_on_this_computer': True}
        current = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(current['result'], expected)
        self.assertEqual(current['steps'][:2], before['steps'])
        prompt = engine.prompts[0]
        payload = json.loads(prompt.rsplit('目標與已觀察資料：\n', 1)[1])
        self.assertIn('取件口為北窗。', payload['steps'][0]['observation']['excerpts'][0]['text'])
        self.assertEqual(payload['reply_sources'][0]['answer'], '原估六箱，本批正式改為四箱。')
        self.assertNotIn('sha256', payload['steps'][0]['observation']['excerpts'][0])
        self.assertNotIn('compare_documents:', prompt)
        validate_database(self.store.path)

    def test_compact_local_file_action_still_enforces_the_delivery_manifest(self):
        did = self.attach('本批識別碼為 SQ-11。')
        gid = a.create_goal(self.store, self.sid, '核對已匯入資料。只交付「明細.json」及「通知.md」。', file_delivery=True)
        code = f'{{"代碼":"SQ-11","來源":"[D{did}:L1]"}}'
        notice = f'本批代碼 SQ-11 [D{did}:L1]\n原行 [D{did}:L1]\n'
        engine = ScriptedEngine(action('read', document_id=did, start_line=1, end_line=1),
            action('write_artifact', filename='明細.json', content=code),
            action('write_artifact', filename='通知.md', content=notice),
            action('deliver', filenames=['明細.json'], report='只交一份。'),
            action('deliver', filenames=['明細.json', '通知.md'], report='清單齊備。'))
        engine.describe = lambda: {'model': 'Qwen3.8-27B', 'runs_on_this_computer': True}
        result = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(result['status'], 'report_ready')
        self.assertIn('交付清單缺少', result['steps'][3]['observation']['error'])
        payload = json.loads(engine.prompts[0].rsplit('目標與已觀察資料：\n', 1)[1])
        self.assertEqual(payload['delivery_manifest']['filenames'], ['明細.json', '通知.md'])
        self.assertIn('檔案交付使用 write_artifact', engine.prompts[0])
        delivery_payload = json.loads(engine.prompts[3].rsplit('目標與已觀察資料：\n', 1)[1])
        draft = delivery_payload['steps'][2]
        self.assertEqual(draft['action']['args']['content'], notice)
        self.assertEqual(draft['observation']['citation_checks'], [{'citation': f'[D{did}:L1]', 'range_valid': True}])
        self.assertEqual(draft['observation']['artifact'], {'name': '通知.md', 'size_bytes': len(notice.encode())})
        self.assertEqual(len(result['steps'][2]['observation']['citation_checks']), 2)
        validate_database(self.store.path)

    def test_file_prerequisites_recheck_mixed_replies_before_writing_or_publishing(self):
        did = self.attach('封簽碼已核定為 ZZ-72。\n接收人為陳安。')
        gid = a.create_goal(self.store, self.sid, '「工單」與「封簽碼」核定後才可交付。'
                            '只交付「通知.md」及「核對.json」。保留其他資料，等兩項核定再寫檔。', file_delivery=True)
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=2), action('ask', question='工單是什麼？')))
        self.assertEqual(before['status'], 'needs_input')
        a.reply(self.store, self.sid, gid, '工單已核定為 PK-18。撤回「封簽碼」的核定。有人提議 ZQ-12。',
                expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        names = ['通知.md', '核對.json']
        question = '請提供「封簽碼」的核定值（回覆「封簽碼已核定為…」）。'
        proposed = ScriptedEngine(action('write_artifact', filename=names[0], content='ZZ-72'),
            action('deliver', filenames=names, report='直接交付。'), action('ask', question=question))
        proposed.describe = lambda: {'model': 'Qwen3.8-27B', 'runs_on_this_computer': True}
        waiting = a.run_goal(self.store, self.sid, gid, proposed)
        self.assertEqual((waiting['status'], waiting['artifacts']), ('needs_input', []))
        for step in waiting['steps'][2:4]:
            self.assertEqual(step['action']['tool'], 'invalid')
            self.assertIn('仍需核定「封簽碼」', step['observation']['error'])
        payload = json.loads(proposed.prompts[0].rsplit('目標與已觀察資料：\n', 1)[1])
        self.assertEqual(payload['document_prerequisites']['confirmed'],
                         [{'field': '「工單」', 'value': 'PK-18', 'citation': '[補充#2]'}])
        self.assertEqual(payload['document_prerequisites']['missing'], [{'field': '「封簽碼」', 'question': question}])
        a.reply(self.store, self.sid, gid, '還沒核准。', expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        pending = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=names[0], content='還沒核准'), action('ask', question=question)))
        self.assertEqual((pending['status'], pending['artifacts']), ('needs_input', []))
        self.assertIn('仍需核定「封簽碼」', pending['steps'][-2]['observation']['error'])
        a.reply(self.store, self.sid, gid, 'QC-37', expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        done = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=names[0], content='QC-37'),
            action('write_artifact', filename=names[1], content='{"封簽碼":"QC-37"}'),
            action('deliver', filenames=names, report='兩項條件均已核定。')))
        self.assertEqual(done['status'], 'report_ready')
        validate_database(self.store.path)

    def test_file_prerequisite_accepts_only_one_named_alternative_before_delivery(self):
        first = self.attach('「石港主案」的「收存碼」尚未核定。\n「石港主案備件」的「收存碼」已核定為 AX-21。')
        second = self.attach('「石港備援」的「授收碼」尚未核定。\n接件說明是放入內櫃。')
        filename = '收存通知.md'
        objective = ('須等「石港主案」的「收存碼」或「石港備援」的「授收碼」任一項核定後才可交付。'
                     '等上述條件核定後再寫檔。只交付「收存通知.md」。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        ask = '請提供「石港主案」的「收存碼」或「石港備援」的「授收碼」任一項的核定值。'
        stopped = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=first, start_line=1, end_line=2),
            action('read', document_id=second, start_line=1, end_line=2),
            action('write_artifact', filename=filename, content='尚未通過'),
            action('deliver', filenames=[filename], report='提前交件。'),
            action('ask', question=ask)))
        self.assertEqual(stopped['status'], 'needs_input')
        self.assertEqual(stopped['artifacts'], [])
        for step in stopped['steps'][2:4]:
            self.assertEqual(step['action']['tool'], 'invalid')
            self.assertIn('任一項', step['observation']['error'])
        self.assertEqual(stopped['steps'][-1]['action']['args']['question'], ask)
        a.reply(self.store, self.sid, gid, '「石港備援」的「授收碼」已核定為 BK-61。',
                expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        content = '備援授收碼 BK-61，放入內櫃。'
        done = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=filename, content=content),
            action('deliver', filenames=[filename], report='以備援核定交件。')))
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual(done['artifacts'][0]['name'], filename)
        delivery = done['steps'][-1]
        marker = a.goal_prerequisite_drafts.ALTERNATIVE_RECEIPT
        receipt, = delivery['observation'][marker]
        self.assertEqual(receipt, {
            'choices': ['「石港主案」的「收存碼」', '「石港備援」的「授收碼」'],
            'confirmed': [{'field': '「石港備援」的「授收碼」', 'value': 'BK-61', 'citation': '[補充#5]'}]})
        restored = self.root / 'alternative-prerequisites'
        restore_backup(create_backup(self.store.path)['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), done)
        with copy.connect() as db:
            saved, = db.execute('SELECT content FROM autonomous_artifacts WHERE goal_id=? AND name=?',
                                (gid, filename)).fetchone()
            self.assertEqual(saved.encode('utf-8'), content.encode('utf-8'))
            receipt['confirmed'][0]['field'] = receipt['choices'][0]
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(delivery['observation'], ensure_ascii=False), gid, delivery['sequence']))
        with self.assertRaisesRegex(ValueError, '任選核定條件'):
            validate_database(copy.path)

    def test_file_prerequisite_already_satisfied_group_leaves_only_the_independent_question(self):
        form = self.attach('「北廳正式件」的「核准號」已核定為 NF-12。\n「北廳正式件」的「領取碼」尚未核定。',
                           name='展場核准單.txt')
        alternative = self.attach('「北廳備案」的「放行號」尚未核定。', name='備案放行單.txt')
        filename = '領取單.md'
        gid = a.create_goal(self.store, self.sid,
                            '「北廳正式件」的「核准號」或「北廳備案」的「放行號」任一確認後才可交付。'
                            '「北廳正式件」的「領取碼」核定後才可交付。只交付「領取單.md」。',
                            file_delivery=True)
        question = '請提供「北廳正式件」的「領取碼」的核定值（回覆『「北廳正式件」的「領取碼」已核定為…』）。'
        draft = f'核准號 NF-12 [D{form}:L1]'
        proposed = ScriptedEngine(action('read', document_id=form, start_line=1, end_line=2),
            action('read', document_id=alternative, start_line=1, end_line=1),
            action('write_artifact', filename=filename, content=draft),
            action('deliver', filenames=[filename], report='先交件。'), action('ask', question=question))
        waiting = a.run_goal(self.store, self.sid, gid, proposed)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertIn('仍需核定「北廳正式件」的「領取碼」', waiting['steps'][-2]['observation']['error'])
        payload = json.loads(proposed.prompts[-1].rsplit('目標與已觀察資料：\n', 1)[1])['document_prerequisites']
        self.assertEqual(payload['missing'], [{'field': '「北廳正式件」的「領取碼」', 'question': question}])
        self.assertEqual(payload['alternatives'][0]['confirmed'],
                         [{'field': '「北廳正式件」的「核准號」', 'value': 'NF-12', 'citation': f'[D{form}:L1]'}])
        a.reply(self.store, self.sid, gid, 'PK-62',
                expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        content = draft + '\n領取碼 PK-62 [補充#5]'
        delivered = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=filename, content=content),
            action('deliver', filenames=[filename], report='交付領取單。')))
        self.assertEqual(delivered['status'], 'report_ready')
        validate_database(self.store.path)

    def test_explicit_approval_layout_checks_order_and_replays_original_proposal(self):
        main = self.attach('「北井藏件」的「核准號」尚未核定。', name='藏件簿.txt')
        reserve = self.attach('「南門備件」的「寄存號」已核定為 WM-14。\n'
                              '「南門備件」的「移交號」已核定為 SP-22。', name='備件簿.txt')
        filename = '移交通知.txt'
        gid = a.create_goal(self.store, self.sid,
            '核對藏件簿和備件簿。須等「北井藏件」的「核准號」或「南門備件」的「寄存號」任一項核定後才可交付。'
            '「南門備件」的「移交號」核定後才可交付。只交付「移交通知.txt」。'
            '檔案僅兩行，用「來源引用｜值｜完整對象」逐行呈現，第一行寫移交號，第二行寫已核定的任選條件。',
            file_delivery=True)
        proposal = f'[D{reserve}:L2]｜SP-22｜「南門備件」的「移交號」\n[D{reserve}:L1]｜WM-14｜「南門備件」的「寄存號」'
        expected = f'[D{reserve}:L2]｜SP-22｜南門備件\n[D{reserve}:L1]｜WM-14｜南門備件'
        malformed = proposal.replace(f'[D{reserve}:L2]', f'[D{main}:L1]')
        engine = ScriptedEngine(
            action('write_artifact', filename=filename, content=malformed),
            action('write_artifact', filename=filename, content=proposal),
            action('deliver', filenames=[filename], report='移交通知完成。'))
        done = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in done['steps']],
                         ['read_ranges', 'invalid', 'write_artifact', 'deliver'])
        self.assertIn('完整對象、值及直接來源', done['steps'][1]['observation']['error'])
        marker = a.goal_prerequisite_layout.RECEIPT
        written = done['steps'][2]
        self.assertEqual(written['action']['args']['content'], expected)
        self.assertEqual(written['observation'][marker], {'proposal': proposal})
        self.assertEqual(done['steps'][3]['observation'][marker]['sha256'],
                         done['artifacts'][0]['sha256'])
        backup = create_backup(self.store.path)
        target = self.root / 'restored-layout'
        restore_backup(backup['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), done)
        written['observation'][marker]['proposal'] = malformed
        with restored.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(written['observation'], ensure_ascii=False), gid, written['sequence']))
        with self.assertRaisesRegex(ValueError, '核定檔格式'):
            validate_database(restored.path)


    def test_renamed_approval_layout_tracks_retired_rows_and_preserves_equal_independent_code(self):
        from assistant import goal_guidance

        first_doc = self.attach('「碧灣正件」的「接收碼」已核定為 RC-33。', name='碧灣單.txt')
        second_doc = self.attach('「松浦備件」的「點交碼」已核定為 SD-52。\n'
                                  '「松浦備件」的「封箱碼」已核定為 RC-33。', name='松浦單.txt')
        draft, revised = '設備接收稿.txt', '設備接收定稿.txt'
        gid = a.create_goal(self.store, self.sid,
            '核對碧灣單和松浦單。須等「碧灣正件」的「接收碼」或「松浦備件」的「點交碼」任一核定後才可交付。'
            '「松浦備件」的「封箱碼」核定後才可交付。只交付「設備接收稿.txt」。'
            '檔案僅兩行，用「來源引用｜值｜完整對象」逐行呈現，第一行寫已核定的任選條件，第二行寫封箱碼。',
            file_delivery=True)
        old_row = f'[D{first_doc}:L1]｜RC-33｜碧灣正件'
        retained = f'[D{second_doc}:L2]｜RC-33｜松浦備件'
        old = old_row + '\n' + retained
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=draft, content=old)), max_steps=2)
        self.assertEqual(before['status'], 'paused')
        self.assertEqual(before['artifacts'][0]['name'], draft)
        change = f'撤回「碧灣正件」的「接收碼」的核定。交付清單將「{draft}」改為「{revised}」。'
        snapshot = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, change, expected_fingerprint=snapshot['fingerprint'])
        new_row = f'[D{second_doc}:L1]｜SD-52｜松浦備件'
        corrected = new_row + '\n' + retained
        proposal = corrected.replace('｜松浦備件\n', '｜「松浦備件」的「點交碼」\n')
        finish = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=revised, content=old),
            action('write_artifact', filename=revised, content=proposal),
            action('deliver', filenames=[revised], report='接收定稿完成。')), max_steps=3)
        self.assertEqual([step['action']['tool'] for step in finish['steps']],
                         ['read_ranges', 'write_artifact', 'invalid', 'write_artifact', 'deliver'])
        self.assertIn('含已撤回的核定欄位', finish['steps'][2]['observation']['error'])
        self.assertEqual(finish['status'], 'report_ready')
        self.assertEqual(finish['steps'][3]['action']['args']['content'], corrected)
        self.assertEqual(finish['steps'][1]['action']['args']['content'], old)
        archived = create_backup(self.store.path)
        restored = self.root / 'restored-renamed-approval'
        restore_backup(archived['path'], restored)
        copy = Store(restored/'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), finish)
        delivery = finish['steps'][-1]
        marker = a.goal_prerequisite_drafts.REVISED_RECEIPT
        proof, = delivery['observation'][marker]
        self.assertEqual(proof['fields'], ['「碧灣正件」的「接收碼」'])
        proof['fields'] = ['「松浦備件」的「封箱碼」']
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(delivery['observation'], ensure_ascii=False), gid, delivery['sequence']))
        with self.assertRaisesRegex(ValueError, '草稿核定版本'):
            validate_database(copy.path)

    def test_file_approval_ordered_reconfirmation_replaces_source_but_conflicting_records_wait(self):
        from assistant import goal_guidance

        first = self.attach('「柳泉冷盒」的「收貨碼」已核定為 KD-31。', name='冷盒簿.txt')
        second = self.attach('「漆河備件」的「轉運碼」尚未核定。\n'
                             '「漆河備件」的「封條碼」已核定為 KD-31。', name='備件簿.txt')
        draft, revised = '冷盒草稿.txt', '冷盒定稿.txt'
        objective = ('核對冷盒簿和備件簿。須等「柳泉冷盒」的「收貨碼」或「漆河備件」的「轉運碼」任一核定後才可交付。'
                     '「漆河備件」的「封條碼」核定後才可交付。等上述條件核定後再寫檔。只交付「冷盒草稿.txt」。'
                     '檔案僅兩行，用「來源引用｜值｜完整對象」逐行呈現，第一行寫已核定的任選條件，第二行寫封條碼。')
        retained = f'[D{second}:L2]｜KD-31｜漆河備件'
        old = f'[D{first}:L1]｜KD-31｜柳泉冷盒\n' + retained
        current = '[更正#1]｜KD-31｜柳泉冷盒\n' + retained
        rename = f'交付清單將「{draft}」改為「{revised}」。'
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=draft, content=old)), max_steps=2)
        self.assertEqual(before['status'], 'paused')
        note = '先撤回「柳泉冷盒」的「收貨碼」的核定，再正式核定「柳泉冷盒」的「收貨碼」為 KD-31。' + rename
        goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=goal_guidance.snapshot(
            self.store, self.sid, gid)['fingerprint'])
        done = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=revised, content=old),
            action('write_artifact', filename=revised, content=current),
            action('deliver', filenames=[revised], report='交付已重新核定的冷盒。')))
        self.assertEqual([step['action']['tool'] for step in done['steps']],
                         ['read_ranges', 'write_artifact', 'invalid', 'write_artifact', 'deliver'])
        self.assertEqual(done['steps'][-2]['action']['args']['content'], current)
        self.assertEqual(done['status'], 'report_ready')
        archive = create_backup(self.store.path)
        restored = self.root / 'restored-ordered-approval'
        restore_backup(archive['path'], restored)
        copy = Store(restored/'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), done)
        delivery = done['steps'][-1]
        receipt, = delivery['observation'][a.goal_document_prerequisites.ORDERED_RECEIPT]
        self.assertEqual((receipt['field'], receipt['values'], receipt['citation']),
                         ('「柳泉冷盒」的「收貨碼」', ['KD-31'], '[更正#1]'))
        receipt['offsets'][1] += 1
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(delivery['observation'], ensure_ascii=False), gid, delivery['sequence']))
        with self.assertRaisesRegex(ValueError, '依序撤回與重新核定'):
            validate_database(copy.path)

        # The same field with two concurrently stated values has no selected value.
        other = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        conflict = '「漆河備件」的「封條碼」已核定為 KD-31。「漆河備件」的「封條碼」已核定為 BH-17。'
        prepared = a.run_goal(self.store, self.sid, other, ScriptedEngine(
            action('write_artifact', filename=draft, content=old)), max_steps=2)
        self.assertEqual(prepared['status'], 'paused')
        goal_guidance.save(self.store, self.sid, other, conflict, expected_fingerprint=goal_guidance.snapshot(
            self.store, self.sid, other)['fingerprint'])
        question = '請提供「漆河備件」的「封條碼」的核定值（回覆『「漆河備件」的「封條碼」已核定為…』）。'
        proposed = ScriptedEngine(action('deliver', filenames=[draft], report='交付。'), action('ask', question=question))
        waiting = a.run_goal(self.store, self.sid, other, proposed)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual(waiting['question'], '「漆河備件」的「封條碼」有兩筆核定。請選第一個「KD-31」或第二個「BH-17」。')
        payload = json.loads(proposed.prompts[-1].rsplit('目標與已觀察資料：\n', 1)[1])['document_prerequisites']
        self.assertEqual(payload['missing'], [{'field': '「漆河備件」的「封條碼」', 'question': question}])
        validate_database(self.store.path)

    def test_file_approval_one_note_can_reconfirm_two_independent_rows(self):
        from assistant import goal_guidance

        first = self.attach('「南溪護匣」的「交接碼」已核定為 XK-16。', name='護匣簿.txt')
        second = self.attach('「青牆備匣」的「收件碼」尚未核定。\n'
                             '「青牆備匣」的「交接碼」已核定為 XK-16。', name='備匣簿.txt')
        objective = ('核對護匣簿和備匣簿。須等「南溪護匣」的「交接碼」或「青牆備匣」的「收件碼」任一核定後才可交付。'
                     '「青牆備匣」的「交接碼」核定後才可交付。等上述條件核定後再寫檔。只交付「護匣原稿.txt」。'
                     '檔案僅兩行，用「來源引用｜值｜完整對象」逐行呈現，第一行寫已核定的任選條件，第二行寫交接碼。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        old = f'[D{first}:L1]｜XK-16｜南溪護匣\n[D{second}:L2]｜XK-16｜青牆備匣'
        original = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='護匣原稿.txt', content=old)), max_steps=2)
        self.assertEqual(original['status'], 'paused')
        note = ('先撤回「南溪護匣」的「交接碼」的核定，再正式核定「南溪護匣」的「交接碼」為 XK-16。'
                '先撤回「青牆備匣」的「交接碼」的核定，接著正式核定「青牆備匣」的「交接碼」為 VR-58。'
                '交付清單將「護匣原稿.txt」改為「護匣定稿.txt」。')
        goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=goal_guidance.snapshot(
            self.store, self.sid, gid)['fingerprint'])
        expected = '[更正#1]｜XK-16｜南溪護匣\n[更正#1]｜VR-58｜青牆備匣'
        engine = ScriptedEngine(
            action('write_artifact', filename='護匣定稿.txt', content=old),
            action('write_artifact', filename='護匣定稿.txt', content=expected),
            action('deliver', filenames=['護匣定稿.txt'], report='依同一則補充分別更新兩列。'))
        done = a.run_goal(self.store, self.sid, gid, engine, max_steps=3)
        payload = json.loads(engine.prompts[0].rsplit('目標與已觀察資料：\n', 1)[1])['document_prerequisites']
        self.assertEqual(payload['confirmed'], [
            {'field': '「青牆備匣」的「交接碼」', 'value': 'VR-58', 'citation': '[更正#1]'},
            {'field': '「南溪護匣」的「交接碼」', 'value': 'XK-16', 'citation': '[更正#1]'},
        ])
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual([step['action']['tool'] for step in done['steps']],
                         ['read_ranges', 'write_artifact', 'invalid', 'write_artifact', 'deliver'])
        self.assertEqual(done['steps'][-2]['action']['args']['content'], expected)
        self.assertEqual(done['steps'][1]['action']['args']['content'], old)

        archive = create_backup(self.store.path)
        restored = self.root / 'restored-multiple-approvals'
        restore_backup(archive['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), done)
        delivery = done['steps'][-1]
        marker = a.goal_document_prerequisites.MULTI_ORDERED_RECEIPT
        first_order, second_order = delivery['observation'][marker]
        first_order['offsets'], second_order['offsets'] = second_order['offsets'], first_order['offsets']
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(delivery['observation'], ensure_ascii=False), gid, delivery['sequence']))
        with self.assertRaisesRegex(ValueError, '依序撤回與重新核定'):
            validate_database(copy.path)

    def test_unscoped_approval_withdrawal_blocks_delivery_until_the_exact_subject_is_named(self):
        from assistant import goal_guidance
        from assistant.goal_prerequisite_scope import RESOLUTION_MARK

        first = self.attach('「南溪護匣」的「交接碼」已核定為 XK-16。', name='護匣簿.txt')
        second = self.attach('「青牆備匣」的「收件碼」尚未核定。\n'
                             '「青牆備匣」的「交接碼」已核定為 XK-16。', name='備匣簿.txt')
        objective = ('核對護匣簿和備匣簿。須等「南溪護匣」的「交接碼」或「青牆備匣」的「收件碼」任一核定後才可交付。'
                     '「青牆備匣」的「交接碼」核定後才可交付。等上述條件核定後再寫檔。只交付「護匣原稿.txt」。'
                     '檔案僅兩行，用「來源引用｜值｜完整對象」逐行呈現，第一行寫已核定的任選條件，第二行寫交接碼。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        old = f'[D{first}:L1]｜XK-16｜南溪護匣\n[D{second}:L2]｜XK-16｜青牆備匣'
        original = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='護匣原稿.txt', content=old)), max_steps=2)
        self.assertEqual(original['status'], 'paused')
        note = '先撤回交接碼的核定，再照剛才確認的 VR-58。交付清單將「護匣原稿.txt」改為「護匣定稿.txt」。'
        goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=goal_guidance.snapshot(
            self.store, self.sid, gid)['fingerprint'])
        waiting = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='護匣定稿.txt', content=old),
            action('deliver', filenames=['護匣定稿.txt'], report='沿用原稿。')))
        question = '你要撤回哪個對象的「交接碼」核定？請回覆完整名稱「青牆備匣」或「南溪護匣」。'
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual(waiting['question'], question)
        self.assertEqual(waiting['artifacts'], original['artifacts'])
        archive = create_backup(self.store.path)
        restored = self.root / 'restored-pending-approval-scope'
        restore_backup(archive['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), waiting)

        def reply(text):
            a.reply(copy, self.sid, gid, text, expected_fingerprint=reply_snapshot(copy, self.sid, gid)['fingerprint'])

        reply('備匣。')
        still_waiting = a.run_goal(copy, self.sid, gid, ScriptedEngine())
        self.assertEqual(still_waiting['question'], question)
        reply('「青牆備匣」。')
        field_question = '請提供「青牆備匣」的「交接碼」的核定值（回覆『「青牆備匣」的「交接碼」已核定為…』）。'
        asks = ScriptedEngine(action('ask', question=field_question))
        scoped = a.run_goal(copy, self.sid, gid, asks)
        self.assertEqual(scoped['question'], field_question)
        payload = json.loads(asks.prompts[0].rsplit('目標與已觀察資料：\n', 1)[1])['document_prerequisites']
        self.assertEqual(payload['confirmed'], [
            {'field': '「南溪護匣」的「交接碼」', 'value': 'XK-16', 'citation': f'[D{first}:L1]'},
        ])
        reply('VR-58')
        expected = f'[D{first}:L1]｜XK-16｜南溪護匣\n[補充#{scoped["steps"][-1]["sequence"]}]｜VR-58｜青牆備匣'
        done = a.run_goal(copy, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='護匣定稿.txt', content=old),
            action('write_artifact', filename='護匣定稿.txt', content=expected),
            action('deliver', filenames=['護匣定稿.txt'], report='已核對並交付。')))
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual(done['steps'][-2]['action']['args']['content'], expected)
        self.assertEqual(done['steps'][-3]['action']['tool'], 'invalid')
        validate_database(copy.path)
        observation = done['steps'][-1]['observation']
        resolution, = observation[RESOLUTION_MARK]
        resolution['selected'] = '「南溪護匣」的「交接碼」'
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, done['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '撤回對象的保存選擇'):
            validate_database(copy.path)

    def test_unscoped_approval_includes_the_second_subject_from_a_verified_named_attachment(self):
        from assistant import goal_guidance
        from assistant.goal_prerequisite_scope import QUESTION_MARK

        main = self.attach('「正面扶手」的「裝配碼」已核定為 BS-17。', name='扶手登錄.txt')
        side = self.attach('「隔板副件」的「裝配碼」已核定為 BS-17。', name='隔板登錄.txt')
        objective = ('先核對扶手登錄及隔板登錄。「正面扶手」的「裝配碼」核定後才可交付。'
                     '只交付「扶手原稿.json」。依原值及來源整理裝配碼。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        old = json.dumps({'「正面扶手」的「裝配碼」': {'值': 'BS-17', '來源': f'[D{main}:L1]'}}, ensure_ascii=False)
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=main, start_line=1, end_line=1),
            action('write_artifact', filename='扶手原稿.json', content=old)), max_steps=2)
        self.assertEqual(before['status'], 'paused')
        note = '撤回「裝配碼」的確認。交付清單將「扶手原稿.json」改為「扶手定稿.json」。'
        goal_guidance.save(self.store, self.sid, gid, note,
                           expected_fingerprint=goal_guidance.snapshot(self.store, self.sid, gid)['fingerprint'])
        waiting = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='扶手定稿.json', content=old),
            action('deliver', filenames=['扶手定稿.json'], report='依原稿交件。')))
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual(waiting['question'], '你要撤回哪個對象的「裝配碼」核定？請回覆完整名稱「正面扶手」或「隔板副件」。')
        self.assertEqual(waiting['steps'][-2]['observation']['excerpts'][0]['document_id'], side)
        proof = waiting['steps'][-1]['observation'][QUESTION_MARK]
        self.assertEqual(proof['document_candidates'],
                         [{'field': '「隔板副件」的「裝配碼」', 'citations': [f'[D{side}:L1]']}])
        archive = create_backup(self.store.path)
        restored = self.root / 'restored-document-scope'
        restore_backup(archive['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        a.reply(copy, self.sid, gid, '隔板副件。', expected_fingerprint=reply_snapshot(copy, self.sid, gid)['fingerprint'])
        done = a.run_goal(copy, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='扶手定稿.json', content=old),
            action('deliver', filenames=['扶手定稿.json'], report='只交付正面扶手。')))
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual(done['steps'][-2]['action']['args']['content'], old)
        late = restored / '隔板登錄.md'
        late.write_text('「外場隔板」的「裝配碼」已核定為 MX-52。', encoding='utf-8')
        copy.attach_document(self.sid, late)
        validate_database(copy.path)

    def test_unscoped_approval_uses_the_only_current_subject_after_checking_named_sources(self):
        from assistant import goal_guidance
        from assistant.goal_prerequisite_scope import AUTO_MARK

        main = self.attach('「山牆卡座」的「配合碼」已核定為 VJ-21。', name='卡座簿.txt')
        historical = self.attach('舊案引述「「廊口支架」的「配合碼」已核定為 VJ-21」。', name='往來簿.txt')
        other = self.attach('「外場夾盒」的「配合碼」已核定為 VJ-21。', name='他案簿.txt')
        field = '「山牆卡座」的「配合碼」'
        objective = ('核對卡座簿及往來簿。' + field + '核定後才可交付。'
                     '所有欄位核定後再寫檔。只交付「卡座原稿.json」。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        def render(value, citation):
            return json.dumps({field: {'值': value, '來源': citation}}, ensure_ascii=False)

        old = render('VJ-21', f'[D{main}:L1]')
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=main, start_line=1, end_line=1),
            action('read', document_id=other, start_line=1, end_line=1),
            action('write_artifact', filename='卡座原稿.json', content=old)), max_steps=3)
        self.assertEqual(before['status'], 'paused')
        goal_guidance.save(self.store, self.sid, gid,
                           '撤回配合碼的核定。交付清單將「卡座原稿.json」改為「卡座定稿.json」。',
                           expected_fingerprint=goal_guidance.snapshot(self.store, self.sid, gid)['fingerprint'])
        question = f'請提供{field}的核定值（回覆『{field}已核定為…』）。'
        waiting = a.run_goal(self.store, self.sid, gid, ScriptedEngine())
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertEqual(waiting['question'], question)
        self.assertEqual(waiting['steps'][-2]['observation']['excerpts'][0]['document_id'], historical)
        receipt, = waiting['steps'][-1]['observation'][AUTO_MARK]
        self.assertEqual((receipt['selected'], receipt['citations']), (field, [f'[D{main}:L1]']))
        a.reply(self.store, self.sid, gid, 'TG-42',
                expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        current = render('TG-42', f'[補充#{waiting["steps"][-1]["sequence"]}]')
        done = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='卡座定稿.json', content=current),
            action('deliver', filenames=['卡座定稿.json'], report='依新核定交付。')))
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual(done['steps'][-2]['action']['args']['content'], current)
        self.attach('「新案卡座」的「配合碼」已核定為 BK-49。', name='卡座簿.md')
        archived = create_backup(self.store.path)
        restored = self.root / 'restored-unique-document-scope'
        restore_backup(archived['path'], restored)
        self.assertEqual(a.get_goal(Store(restored / 'assistant.sqlite3'), self.sid, gid), done)

    def test_successive_unscoped_withdrawals_respect_the_saved_attachment_decision(self):
        from assistant import goal_guidance
        from assistant.goal_prerequisite_scope import AUTO_MARK, QUESTION_MARK

        primary = '「橋面擋塊」的「定位碼」'
        secondary = '「斜角支座」的「定位碼」'
        did = self.attach(primary + '已核定為 JB-40。', name='橋面讀值.txt')
        self.attach(secondary + '已核定為 JB-40。', name='支座讀值.txt')
        original = '定位原稿.json'
        intermediate = '定位暫稿.json'
        final = '定位定稿.json'
        objective = ('先核對橋面讀值和支座讀值。' + primary + '核定後才可交付。'
                     '所有欄位核定後再寫檔。只交付「定位原稿.json」。')
        scope_question = '你要撤回哪個對象的「定位碼」核定？請回覆完整名稱「橋面擋塊」或「斜角支座」。'
        value_question = f'請提供{primary}的核定值（回覆『{primary}已核定為…』）。'

        def render(value, citation):
            return json.dumps({primary: {'值': value, '來源': citation}}, ensure_ascii=False)

        old = render('JB-40', f'[D{did}:L1]')
        for reapproval in ('', secondary + '已正式核定為 HM-82。'):
            with self.subTest(reapproval=bool(reapproval)):
                gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
                before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                    action('read', document_id=did, start_line=1, end_line=1),
                    action('write_artifact', filename=original, content=old)), max_steps=2)
                self.assertEqual(before['status'], 'paused')

                def guide(note):
                    goal_guidance.save(self.store, self.sid, gid, note,
                                       expected_fingerprint=goal_guidance.snapshot(self.store, self.sid, gid)['fingerprint'])

                def reply(text):
                    a.reply(self.store, self.sid, gid, text, expected_fingerprint=reply_snapshot(
                        self.store, self.sid, gid)['fingerprint'])

                guide(f'先撤回定位碼的核定。交付清單將「{original}」改為「{intermediate}」。')
                waiting = a.run_goal(self.store, self.sid, gid, ScriptedEngine())
                self.assertEqual(waiting['question'], scope_question)
                reply('斜角支座。')
                prepared = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
                    action('write_artifact', filename=intermediate, content=old)), max_steps=1)
                self.assertEqual(prepared['status'], 'paused')
                if reapproval:
                    guide(reapproval)
                guide(f'撤回「定位碼」的確認。交付清單將「{intermediate}」改為「{final}」。')
                question_engine = ScriptedEngine(action('ask', question=value_question))
                pending = a.run_goal(self.store, self.sid, gid, question_engine)
                self.assertEqual(len(question_engine.prompts), 0)
                if reapproval:
                    self.assertEqual(pending['question'], scope_question)
                    proof = pending['steps'][-1]['observation'][QUESTION_MARK]
                    self.assertEqual(proof['document_candidates'], [{'field': secondary, 'citations': ['[更正#2]']}])
                    reply(primary + '已正式核定為 LH-91。')
                else:
                    self.assertEqual(pending['question'], value_question)
                    proof, = pending['steps'][-1]['observation'][AUTO_MARK]
                    self.assertEqual(proof['selected'], primary)
                    reply('LH-91')
                answer = render('LH-91', f'[補充#{pending["steps"][-1]["sequence"]}]')
                delivery_engine = ScriptedEngine(
                    action('write_artifact', filename=final, content=old),
                    action('write_artifact', filename=final, content=answer),
                    action('deliver', filenames=[final], report='依最新核定交付。'))
                delivery_engine.describe = lambda: {'model': 'Qwen3.8-27B', 'runs_on_this_computer': True}
                done = a.run_goal(self.store, self.sid, gid, delivery_engine)
                guide = delivery_engine.prompts[0].split('目標與已觀察資料：', 1)[0]
                self.assertNotIn('calculate_expression: {', guide)
                self.assertIn('calculate_expression: {', delivery_engine.prompts[1].split('目標與已觀察資料：', 1)[0])
                prompt = delivery_engine.prompts[0].rsplit('目標與已觀察資料：\n', 1)[1]
                visible = json.loads(prompt)
                self.assertNotIn('document_prerequisite_scope_resolution_v1', prompt)
                self.assertEqual(visible['scope_replies'][0]['selected'], secondary)
                self.assertEqual(visible['scope_replies'][0]['reply'], '[補充#4]')
                self.assertEqual(visible['document_prerequisites']['confirmed'], [
                    {'field': primary, 'value': 'LH-91', 'citation': f'[補充#{pending["steps"][-1]["sequence"]}]'},
                ])
                self.assertNotIn('reply_sources', visible)
                self.assertTrue(any(row.get('answer') == '斜角支座。' for row in visible['user_notes']))
                self.assertEqual(done['status'], 'report_ready')
                self.assertEqual(done['steps'][-2]['action']['args']['content'], answer)
                self.assertEqual(done['steps'][-3]['action']['tool'], 'invalid')
                archived = create_backup(self.store.path, destination=self.root / ('with-reapproval' if reapproval else 'withdrawn'))
                restored = self.root / ('restored-reapproved' if reapproval else 'restored-withdrawn')
                restore_backup(archived['path'], restored)
                self.assertEqual(a.get_goal(Store(restored / 'assistant.sqlite3'), self.sid, gid), done)

    def test_explicit_current_approval_json_is_written_delivered_and_replayed_without_an_engine(self):
        from assistant import goal_prerequisite_json, web_goals

        first = '「東側標靶」的「覆核碼」'
        second = '「西側標靶」的「覆核碼」'
        one = self.attach(first + '已核定為 BA-33。', name='東側核定簿.txt')
        two = self.attach(second + '已核定為 BA-33。', name='西側核定簿.txt')
        objective = ('先核對東側核定簿及西側核定簿。' + first + '與' + second + '核定後才可交付。'
                     '所有欄位核定後再寫檔。只交付「標靶覆核.json」。'
                     'JSON 只含兩個欄位' + second + '及' + first + '，用完整名稱當鍵，欄內使用「來源」與「值」。'
                     '輸出緊湊的一行，無結尾換行。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        read = ScriptedEngine(action('read_ranges', ranges=[
            {'document_id': doc, 'start_line': 1, 'end_line': 1} for doc in (one, two)
        ]))
        self.assertEqual(a.run_goal(self.store, self.sid, gid, read, max_steps=1)['status'], 'paused')
        engine = ScriptedEngine()
        staged = a.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        self.assertEqual(staged['status'], 'paused')
        self.assertEqual(staged['steps'][-1]['action']['tool'], 'write_artifact')
        saved = create_backup(self.store.path)
        resume = self.root / 'restored-approval-json-before-delivery'
        restore_backup(saved['path'], resume)
        resumed = Store(resume / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(resumed, self.sid, gid), staged)
        done = a.run_goal(resumed, self.sid, gid, engine)
        expected = json.dumps({second: {'來源': f'[D{two}:L1]', '值': 'BA-33'},
                               first: {'來源': f'[D{one}:L1]', '值': 'BA-33'}},
                              ensure_ascii=False, separators=(',', ':'))
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual([row['action']['tool'] for row in done['steps']], ['read_ranges', 'write_artifact', 'deliver'])
        self.assertEqual(done['steps'][1]['action']['args']['content'], expected)
        self.assertEqual(len(engine.prompts), 0)
        archive = create_backup(resumed.path)
        dst = self.root / 'restored-direct-approval-json'
        restore_backup(archive['path'], dst)
        copy = Store(dst / 'assistant.sqlite3')
        item, = done['artifacts']
        self.assertEqual(web_goals.download(copy, self.sid, gid, item['name'], item['sha256'])['content'], expected)
        self.assertEqual(a.get_goal(copy, self.sid, gid), done)
        delivery = done['steps'][-1]
        proof = delivery['observation'][goal_prerequisite_json.MARK]
        proof['fields'][0]['citation'] = f'[D{one}:L1]'
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(delivery['observation'], ensure_ascii=False), gid, delivery['sequence']))
        with self.assertRaisesRegex(ValueError, '保存的核定 JSON'):
            validate_database(copy.path)

    def test_approval_json_in_separate_clauses_retains_an_independent_rows_original_citation(self):
        from assistant import goal_guidance, goal_prerequisite_json, web_goals

        chosen = '「潮位指尺」的「報驗碼」'
        retained = '「潮位指尺備件」的「報驗碼」'
        before_id = self.attach(chosen + '已核定為 PW-56。', name='指尺核定表.txt')
        other_id = self.attach(retained + '已核定為 PW-56。', name='備指尺核定表.txt')
        initial, final = '報驗原稿.json', '報驗定稿.json'
        objective = ('先核對指尺核定表與備指尺核定表。' + chosen + '與' + retained + '核定後才可交付。'
                     f'只交付「{initial}」。JSON 只列兩個欄位：{retained}及{chosen}。'
                     '以完整欄位名稱為鍵。每欄先放「來源」，再放「值」。使用單行緊湊 JSON，檔尾不要換行。')
        old = json.dumps({retained: {'來源': f'[D{other_id}:L1]', '值': 'PW-56'},
                          chosen: {'來源': f'[D{before_id}:L1]', '值': 'PW-56'}}, ensure_ascii=False, separators=(',', ':'))
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        began = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read_ranges', ranges=[{'document_id': did, 'start_line': 1, 'end_line': 1}
                                          for did in (before_id, other_id)]),
            action('write_artifact', filename=initial, content=old)), max_steps=2)
        self.assertEqual(began['status'], 'paused')
        goal_guidance.save(self.store, self.sid, gid,
                           chosen + f'已正式核定為 MJ-68。交付清單將「{initial}」改為「{final}」。',
                           expected_fingerprint=goal_guidance.snapshot(self.store, self.sid, gid)['fingerprint'])
        engine = ScriptedEngine()
        done = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(done['status'], 'report_ready')
        self.assertFalse(engine.prompts)
        proof = done['steps'][-1]['observation'][goal_prerequisite_json.MARK]
        self.assertEqual(proof['fields'], [
            {'field': retained, 'value': 'PW-56', 'citation': f'[D{other_id}:L1]'},
            {'field': chosen, 'value': 'MJ-68', 'citation': '[更正#1]'},
        ])
        expected = json.dumps({retained: {'來源': f'[D{other_id}:L1]', '值': 'PW-56'},
                               chosen: {'來源': '[更正#1]', '值': 'MJ-68'}}, ensure_ascii=False, separators=(',', ':'))
        backup = create_backup(self.store.path)
        dst = self.root / 'restored-approval-variant'
        restore_backup(backup['path'], dst)
        copy = Store(dst / 'assistant.sqlite3')
        self.assertEqual(web_goals.download(copy, self.sid, gid, final, proof['sha256'])['content'], expected)
        self.assertEqual(a.get_goal(copy, self.sid, gid), done)
        delivery = done['steps'][-1]
        observation = delivery['observation']
        observation[goal_prerequisite_json.LEGACY_MARK] = observation.pop(goal_prerequisite_json.MARK)
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, delivery['sequence']))
        with self.assertRaisesRegex(ValueError, '保存的核定 JSON'):
            validate_database(copy.path)

    def test_approval_json_custom_members_preserve_literal_keys_and_explicit_roles(self):
        from assistant import goal_prerequisite_json, web_goals

        field = '「灰峰展櫃」的「封條碼」'
        did = self.attach(field + '已核定為 RT-54。', name='展櫃核定冊.txt')
        name = '展櫃定案.json'
        objective = ('先核對展櫃核定冊。' + field + '核定後才可交付。'
                     f'只交付「{name}」。JSON 只列一個欄位：{field}。以完整欄位名稱為鍵。'
                     '每欄依序使用「值」存直接引用與「 原值.Code 」存值。使用單行緊湊 JSON，檔尾不要換行。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        read = ScriptedEngine(action('read_ranges', ranges=[
            {'document_id': did, 'start_line': 1, 'end_line': 1},
        ]))
        self.assertEqual(a.run_goal(self.store, self.sid, gid, read, max_steps=1)['status'], 'paused')
        engine = ScriptedEngine()
        done = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(done['status'], 'report_ready')
        self.assertFalse(engine.prompts)
        backup = create_backup(self.store.path)
        dst = self.root / 'restored-approval-custom-members'
        restore_backup(backup['path'], dst)
        copy = Store(dst / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), done)
        file, = done['artifacts']
        data = web_goals.download(copy, self.sid, gid, name, file['sha256'])['content']
        self.assertEqual(data, f'{{"{field}":{{"值":"[D{did}:L1]"," 原值.Code ":"RT-54"}}}}')
        delivery = done['steps'][-1]
        observation = delivery['observation']
        observation[goal_prerequisite_json.MARK]['member_roles'].reverse()
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, delivery['sequence']))
        with self.assertRaisesRegex(ValueError, '保存的核定 JSON'):
            validate_database(copy.path)

    def test_file_approval_choice_is_bound_to_the_saved_offer_and_can_resume_delivery(self):
        from assistant import goal_guidance

        one = self.attach('「碧巖主盒」的「放行碼」已核定為 LS-42。', name='主盒冊.txt')
        two = self.attach('「金崗備盒」的「簽收碼」尚未核定。\n'
                          '「金崗備盒」的「封口碼」已核定為 LS-42。', name='備盒冊.txt')
        draft, final = '盒件草稿.txt', '盒件定稿.txt'
        objective = ('核對主盒冊和備盒冊。待「碧巖主盒」的「放行碼」或「金崗備盒」的「簽收碼」任一項核定後才可交付。'
                     '「金崗備盒」的「封口碼」核定後才可交付。等上述條件核定後再寫檔。只交付「盒件草稿.txt」。'
                     '檔案僅兩行，用「來源引用｜值｜完整對象」逐行呈現，第一行寫已核定的任選條件，第二行寫封口碼。')
        gid = a.create_goal(self.store, self.sid, objective, file_delivery=True)
        original_row = f'[D{one}:L1]｜LS-42｜碧巖主盒'
        original = original_row + f'\n[D{two}:L2]｜LS-42｜金崗備盒'
        before = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=draft, content=original)), max_steps=2)
        self.assertEqual(before['status'], 'paused')
        note = ('「金崗備盒」的「封口碼」已核定為 LS-42。「金崗備盒」的「封口碼」已核定為 ZT-16。'
                f'交付清單將「{draft}」改為「{final}」。')
        goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=goal_guidance.snapshot(
            self.store, self.sid, gid)['fingerprint'])
        generic = '請提供「金崗備盒」的「封口碼」的核定值（回覆『「金崗備盒」的「封口碼」已核定為…』）。'
        expected = '「金崗備盒」的「封口碼」有兩筆核定。請選第一個「LS-42」或第二個「ZT-16」。'
        waiting = a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('ask', question=generic)))
        self.assertEqual(waiting['question'], expected)
        reversed_note = '「金崗備盒」的「封口碼」已核定為 ZT-16。「金崗備盒」的「封口碼」已核定為 LS-42。'
        goal_guidance.save(self.store, self.sid, gid, reversed_note, expected_fingerprint=goal_guidance.snapshot(
            self.store, self.sid, gid)['fingerprint'])
        a.reply(self.store, self.sid, gid, '我選第二個。', expected_fingerprint=reply_snapshot(
            self.store, self.sid, gid)['fingerprint'])
        refreshed = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=[final], report='嘗試交件。'), action('ask', question=generic)))
        expected = '「金崗備盒」的「封口碼」有兩筆核定。請選第一個「ZT-16」或第二個「LS-42」。'
        self.assertEqual(refreshed['question'], expected)
        self.assertEqual(refreshed['steps'][-2]['action']['tool'], 'invalid')
        a.reply(self.store, self.sid, gid, '就照剛才。', expected_fingerprint=reply_snapshot(
            self.store, self.sid, gid)['fingerprint'])
        repeated = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=final, content=original),
            action('ask', question=generic)))
        self.assertEqual(repeated['question'], expected)
        self.assertEqual(repeated['steps'][-2]['action']['tool'], 'invalid')
        ask_step = repeated['steps'][-1]['sequence']
        a.reply(self.store, self.sid, gid, '我選第一個。', expected_fingerprint=reply_snapshot(
            self.store, self.sid, gid)['fingerprint'])
        final_bytes = original_row + f'\n[補充#{ask_step}]｜ZT-16｜金崗備盒'
        planned = ScriptedEngine(action('write_artifact', filename=final, content=original),
                                 action('write_artifact', filename=final, content=final_bytes),
                                 action('deliver', filenames=[final], report='依補答交付。'))
        done = a.run_goal(self.store, self.sid, gid, planned)
        payload = json.loads(planned.prompts[0].rsplit('目標與已觀察資料：\n', 1)[1])['document_prerequisites']
        self.assertFalse(payload['hold_writes'])
        self.assertEqual(payload['missing'], [])
        self.assertEqual(done['status'], 'report_ready')
        self.assertEqual(done['steps'][-2]['action']['args']['content'], final_bytes)
        self.assertEqual(done['steps'][1]['action']['args']['content'], original)
        archived = create_backup(self.store.path)
        restored = self.root / 'restored-approval-choice'
        restore_backup(archived['path'], restored)
        copy = Store(restored/'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), done)
        choices = done['steps'][-1]['observation'][a.goal_document_prerequisites.CHOICE_REPLIES]
        self.assertEqual([row['choice'] for row in choices], [None, None, {'value': 'ZT-16', 'sources': ['[更正#2]']}])
        self.assertTrue(choices[0]['expired'])
        offered = repeated['steps'][-1]['observation']
        offered[a.goal_document_prerequisites.CHOICE_OFFER]['options'].reverse()
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(offered, ensure_ascii=False), gid, ask_step))
        with self.assertRaisesRegex(ValueError, '競爭核定的保存提問'):
            validate_database(copy.path)

    def test_named_prerequisite_sources_are_read_before_asking_the_model(self):
        main = self.attach('「霧港展件」的「入庫碼」尚未核定。', name='入庫紀錄.txt')
        spare = self.attach('「鹽灘備件」的「點收碼」已確認為 AL-41。', name='點收單.txt')
        self.attach('「鹽灘備件」的「點收碼」已確認為 ZZ-99。', name='點收單舊件.txt')
        notice = '展件通知.txt'
        goal = a.create_goal(self.store, self.sid,
            '先核對「入庫紀錄.txt」和點收單。須等「霧港展件」的「入庫碼」或「鹽灘備件」的「點收碼」任一核定後才可交付。'
            '等上述條件核定後再寫檔。只交付「展件通知.txt」。', file_delivery=True)
        engine = ScriptedEngine(action('write_artifact', filename=notice, content=f'鹽灘備件｜AL-41｜[D{spare}:L1]'),
                                action('deliver', filenames=[notice], report='點收單的核定已適用。'))
        done = a.run_goal(self.store, self.sid, goal, engine)
        self.assertEqual((done['status'], len(engine.prompts)), ('report_ready', 2))
        first = done['steps'][0]
        self.assertEqual(first['action']['tool'], 'read_ranges')
        self.assertEqual([row['document_id'] for row in first['observation']['excerpts']], [main, spare])
        payload = json.loads(engine.prompts[0].rsplit('目標與已觀察資料：\n', 1)[1])
        self.assertEqual(payload['document_prerequisites']['missing'], [])
        self.assertEqual(payload['document_prerequisites']['confirmed'],
                         [{'field': '「鹽灘備件」的「點收碼」', 'value': 'AL-41', 'citation': f'[D{spare}:L1]'}])
        validate_database(self.store.path)

    def test_file_prerequisite_does_not_take_a_different_subjects_confirmation(self):
        did = self.attach('「演練件」的「核准碼」已核定為 SB-84。')
        gid = a.create_goal(self.store, self.sid, '「正式件」的「核准碼」核定後才可交付。'
                            '先寫準備事項草稿，請交付「正式件.md」。', file_delivery=True)
        filename = '正式件.md'
        draft = '準備事項已完成。'
        result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=1),
            action('write_artifact', filename=filename, content=draft),
            action('deliver', filenames=[filename], report='交付正式件。'),
            action('ask', question='正式件的核准碼是什麼？')))
        self.assertEqual(result['status'], 'needs_input')
        self.assertEqual(result['artifacts'][0]['name'], filename)
        self.assertIn('仍需核定「正式件」的「核准碼」', result['steps'][2]['observation']['error'])
        a.reply(self.store, self.sid, gid, '「正式件」的「核准碼」已核定為 UN-57。',
                expected_fingerprint=reply_snapshot(self.store, self.sid, gid)['fingerprint'])
        finished = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=[filename], report='正式件核准碼 UN-57 [補充#4]。')))
        self.assertEqual(finished['status'], 'report_ready')
        self.assertEqual(finished['steps'][-1]['observation']['artifacts'][0]['sha256'], result['artifacts'][0]['sha256'])
        validate_database(self.store.path)

    def test_prerequisite_draft_reconfirmation_keeps_only_the_current_citation_valid(self):
        did = self.attach('門號已核定為 UY-72。\n備品批號是 UY-72。')
        gid = a.create_goal(self.store, self.sid, '門號核定後才可交付。只交付「門位.json」及「備品.md」。', file_delivery=True)
        draft, rest, revised = '門位.json', '備品.md', '門位-核定.json'
        first = a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('read', document_id=did, start_line=1, end_line=2),
            action('write_artifact', filename=draft, content=f'{{"門號":{{"值":"UY-72","來源":"[D{did}:L1]"}}}}'),
            action('write_artifact', filename=rest, content=f'備品批號：UY-72 [D{did}:L2]')), max_steps=3)
        from assistant import goal_guidance
        for note in ('撤回「門號」的核定。', '門號已正式核定為 UY-72。', '門號已確認為 UY-72。',
                     f'交付清單將「{draft}」改為「{revised}」。'):
            snapshot = goal_guidance.snapshot(self.store, self.sid, gid)
            goal_guidance.save(self.store, self.sid, gid, note, expected_fingerprint=snapshot['fingerprint'])
        check = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename=revised, content='{"門號":"UY-72 [更正#4]"}'),
            action('write_artifact', filename=revised, content='{"門號":"UY-72 [更正#2]"}'),
            action('deliver', filenames=[revised, rest], report='交付保留件及新版。')), max_steps=3)
        self.assertEqual(check['status'], 'report_ready')
        self.assertIn('含已撤回的核定欄位', check['steps'][3]['observation']['error'])
        self.assertEqual(check['steps'][:3], first['steps'])
        observation = check['steps'][-1]['observation']
        receipt, = observation[a.goal_prerequisite_drafts.RECEIPT]
        self.assertEqual((receipt['name'], receipt['fields']), (draft, ['「門號」']))
        archive = create_backup(self.store.path)
        restored = self.root / 'prerequisite-draft-revision'
        restore_backup(archive['path'], restored)
        copy = Store(restored / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(copy, self.sid, gid), check)
        receipt['fields'] = ['「備品批號」']
        with copy.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, check['steps'][-1]['sequence']))
        with self.assertRaisesRegex(ValueError, '草稿核定版本'):
            validate_database(copy.path)

    def test_ask_reply_resume_and_session_isolation(self):
        gid = self.goal('安排會議')
        first = ScriptedEngine(action('ask', question='哪一天？'))
        result = a.run_goal(self.store, self.sid, gid, first)
        self.assertEqual(result['status'], 'needs_input')
        self.assertNotIn(a.goal_partials.FOLLOWUP_GUIDANCE, first.prompts[0])
        self.assertEqual(a.run_goal(self.store, self.sid, gid, None), result)
        other = self.store.new_session()
        with self.assertRaises(ValueError):
            a.reply(self.store, other, gid, '明天', expected_fingerprint=reply_snapshot(self.store, self.sid, gid)["fingerprint"])
        self.assertEqual(a.goals(self.store, other), [])
        a.reply(self.store, self.sid, gid, '明天下午', expected_fingerprint=reply_snapshot(self.store, self.sid, gid)["fingerprint"])
        engine = ScriptedEngine(action('finish', report='明天下午的會議準備清單。'))
        result = a.run_goal(self.store, self.sid, gid, engine)
        self.assertIn('明天下午', engine.prompts[0])
        self.assertEqual(engine.prompts[0].count(a.goal_partials.FOLLOWUP_GUIDANCE), 1)
        self.assertEqual(len(result['steps']), 2)
        with self.assertRaises(ValueError):
            a.reply(self.store, self.sid, gid, '不應覆寫成果', expected_fingerprint=reply_snapshot(self.store, self.sid, gid)["fingerprint"])

    def test_unread_citation_rejected_then_repaired(self):
        did = self.attach('已確認事項')
        gid = self.goal()
        engine = ScriptedEngine(action('finish', report=f'事項[D{did}:L1]'),
            action('read', document_id=did, start_line=1, end_line=1),
            action('finish', report=f'事項[D{did}:L1]'))
        result = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(result['steps'][0]['action']['tool'], 'invalid')
        self.assertNotIn(a.DOCUMENT_CLAIMS_GUIDANCE, engine.prompts[0])
        self.assertNotIn(a.DOCUMENT_CLAIMS_GUIDANCE, engine.prompts[1])
        self.assertIn(a.DOCUMENT_CLAIMS_GUIDANCE, engine.prompts[2])
        self.assertEqual(result['status'], 'report_ready')

    def test_partial_report_waits_separately_and_survives_restore_and_reply(self):
        did = self.attach('甲批確認可出27件')
        gid = self.goal('先提供已知數量，再等收貨人。')
        partial = '甲批可出27件。' * 120 + f'[D{did}:L1]'
        question = '乙批收貨人是誰？'
        engine = ScriptedEngine(action('read', document_id=did, start_line=1, end_line=1),
                                action('ask', question=question, partial_result=partial))
        waiting = a.run_goal(self.store, self.sid, gid, engine)
        self.assertGreater(len(partial), 800)
        self.assertEqual((waiting['status'], waiting['result'], waiting['question'], waiting['partial_result']),
                         ('needs_input', '', question, partial))
        self.assertEqual(waiting['artifacts'], [])
        self.assertEqual(waiting['steps'][-1]['observation']['citation_checks'],
                         [{'citation': f'[D{did}:L1]', 'range_valid': True}])
        self.assertEqual(a.run_goal(self.store, self.sid, gid, None), waiting)

        child = a.create_goal(self.store, self.sid, '另建下一階段。', parent_id=gid)
        progress = a.get_goal(self.store, self.sid, child)['previous_stage']['checkpoint']
        self.assertTrue(progress['activity'][-1]['observation_metadata']['value']['partial_result_omitted'])
        self.assertNotIn(partial, json.dumps(progress, ensure_ascii=False))
        archive = self.root / 'waiting.paibackup'
        create_backup(self.store.path, archive)
        restored_dir = self.root / 'restored'
        restore_backup(archive, restored_dir)
        restored = Store(restored_dir / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), waiting)
        review = reply_snapshot(restored, self.sid, gid)
        self.assertEqual(review['goal']['partial_result'], partial)
        a.reply(restored, self.sid, gid, '王同仁；甲批更正為26件。', expected_fingerprint=review['fingerprint'])
        paused = a.get_goal(restored, self.sid, gid)
        self.assertNotIn('partial_result', paused)
        self.assertEqual(paused['steps'][-1]['observation']['partial_result'], partial)
        resumed = ScriptedEngine(action('finish', report='甲批26件，乙批收貨人王同仁。'))
        final = a.run_goal(restored, self.sid, gid, resumed)
        self.assertEqual(final['result'], '甲批26件，乙批收貨人王同仁。')
        self.assertIn('甲批更正為26件', resumed.prompts[0])
        self.assertIn(partial, resumed.prompts[0])

    def test_partial_report_rejects_invalid_text_citations_and_saved_evidence(self):
        question = '待補姓名？'
        for partial in (' ', '甲' * 4001, None, '甲\0乙', '\ud800'):
            with self.subTest(partial=repr(partial)[:40]), self.assertRaises(ValueError):
                a.validate_action(json.loads(action('ask', question=question, partial_result=partial)))
        with self.assertRaises(ValueError):
            a.validate_action(json.loads(action('ask', partial_result='暫表')))
        with self.assertRaises(ValueError):
            a.validate_action(json.loads(action('ask', question='甲' * 801, partial_result='暫表')))
        did = self.attach('已知內容')
        partial = f'已知內容[D{did}:L1]'
        gid = self.goal()
        engine = ScriptedEngine(action('ask', question=question, partial_result=partial),
                                action('read', document_id=did, start_line=1, end_line=1),
                                action('ask', question=question, partial_result=partial))
        waiting = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(waiting['steps'][0]['observation']['error_phase'], 'execution')
        self.assertEqual(waiting['partial_result'], partial)
        observation = waiting['steps'][-1]['observation']
        observation['citation_checks'] = []
        with self.store.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=3',
                       (json.dumps(observation, ensure_ascii=False), gid))
        with self.assertRaisesRegex(ValueError, '成果引用與保存來源不一致'):
            validate_database(self.store.path)

    def test_reply_source_binds_original_question_and_separate_file_citations(self):
        did = self.attach('原始不可用3件')
        gid = self.goal('依更正交付，保留原值來源。')
        question = '誰收貨？'
        a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=1),
            action('ask', question=question, partial_result=f'原始不可用3件。[D{did}:L1]')))
        answer = '李同仁收貨；不可用改為4件。\n問題：這行只是回覆原文的一部分。'
        token = reply_snapshot(self.store, self.sid, gid)['fingerprint']
        a.reply(self.store, self.sid, gid, answer, expected_fingerprint=token)
        saved = a.get_goal(self.store, self.sid, gid)['reply_sources'][0]
        self.assertEqual((saved['citation'], saved['ask_sequence'], saved['question'], saved['answer']),
                         ('[補充#2]', 2, question, answer))

        report = f'原始不可用3件。[D{did}:L1] 現在不可用4件，李同仁收貨。[補充#2]'
        resumed = ScriptedEngine(action('finish', report='未來才可能收到的回覆。[補充#4]'),
                                 action('finish', report=report))
        final = a.run_goal(self.store, self.sid, gid, resumed)
        self.assertIn('"reply_sources"', resumed.prompts[0])
        self.assertEqual(final['steps'][-2]['action']['tool'], 'invalid')
        observation = final['steps'][-1]['observation']
        self.assertEqual(observation['reply_citations'], [
            {'citation': '[補充#2]', 'ask_sequence': 2, 'sha256': saved['sha256']}])
        self.assertEqual(observation['citation_checks'], [{'citation': f'[D{did}:L1]', 'range_valid': True}])
        self.assertEqual(final['result'], report)

        backup = self.root / 'reply-source.paibackup'
        create_backup(self.store.path, backup)
        target = self.root / 'restored'
        restore_backup(backup, target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), final)
        with restored.connect() as db:
            db.execute("UPDATE autonomous_reply_sources SET answer='被換掉的回覆' WHERE goal_id=?", (gid,))
        with self.assertRaisesRegex(ValueError, '補充原文不一致'):
            validate_database(restored.path)

    def test_reply_citation_cannot_use_another_goal_or_the_current_unanswered_step(self):
        old_goal = self.goal()
        a.run_goal(self.store, self.sid, old_goal, ScriptedEngine(action('ask', question='先前名稱？')))
        a.reply(self.store, self.sid, old_goal, '先前答案',
                expected_fingerprint=reply_snapshot(self.store, self.sid, old_goal)['fingerprint'])
        gid = self.goal('目前工作另問。')
        engine = ScriptedEngine(action('ask', question='本次名稱？', partial_result='沿用名稱。[補充#1]'),
                                action('ask', question='本次名稱？', partial_result='提前引用。[補充#2]'),
                                action('ask', question='本次名稱？'))
        waiting = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual([step['action']['tool'] for step in waiting['steps']], ['invalid', 'invalid', 'ask'])
        self.assertNotIn('reply_sources', waiting)
        self.assertEqual(waiting['question'], '本次名稱？')

    def test_followup_question_checks_document_and_reply_sources_separately(self):
        did = self.attach('甲批收貨人待確認。\n乙批覆核人待確認。')
        gid = self.goal('收貨人與覆核人分次確認。')
        first = a.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=2),
            action('ask', question='兩位的姓名各是誰？')))
        first_review = reply_snapshot(self.store, self.sid, gid)
        a.reply(self.store, self.sid, gid, '只確認甲批收貨人是曾同仁。',
                expected_fingerprint=first_review['fingerprint'])
        question = f'乙批覆核人是誰？[D{did}:L2] 甲批收貨人已補充。[補充#2]'
        partial = f'曾同仁為甲批收貨人。[補充#2] 乙批仍待補。'
        resumed = ScriptedEngine(
            action('ask', question=f'乙批覆核人是誰？[D{did}:L99]', partial_result=partial),
            action('ask', question='乙批覆核人是誰？[補充#99]', partial_result=partial),
            action('ask', question=question, partial_result=partial),
        )
        second = a.run_goal(self.store, self.sid, gid, resumed)
        self.assertEqual(second['status'], 'needs_input')
        self.assertEqual(second['question'], question)
        self.assertNotIn('question_citations', first)
        self.assertEqual(second['steps'][:2], first['steps'])
        failures = [step['observation']['error'] for step in second['steps'][2:4]]
        self.assertIn('問題有未讀取的來源行號', failures[0])
        self.assertIn('問題引用了本目標尚未保存的回覆', failures[1])
        observation = second['steps'][-1]['observation']
        self.assertEqual(observation['citation_checks'], [])
        self.assertEqual(second['question_citations'], {
            'documents': [{'citation': f'[D{did}:L2]', 'range_valid': True}],
            'replies': observation['reply_citations'],
        })
        review = reply_snapshot(self.store, self.sid, gid)
        self.assertEqual(review['goal']['question_citations'], second['question_citations'])
        with self.assertRaisesRegex(ValueError, '已變更'):
            a.reply(self.store, self.sid, gid, '舊問題的回覆',
                    expected_fingerprint=first_review['fingerprint'])

        archive = self.root / 'question-citations.paibackup'
        target = self.root / 'restored'
        create_backup(self.store.path, archive)
        restore_backup(archive, target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), second)
        observation['question_citations']['replies'][0]['sha256'] = '0' * 64
        with restored.connect() as db:
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=?',
                       (json.dumps(observation, ensure_ascii=False), gid, len(second['steps'])))
        with self.assertRaisesRegex(ValueError, '問題引用與保存的來源不一致'):
            validate_database(restored.path)

    def test_question_only_can_record_document_source_without_partial_result(self):
        did = self.attach('窗口姓名待補。')
        result = a.run_goal(self.store, self.sid, self.goal(), ScriptedEngine(
            action('read', document_id=did, start_line=1, end_line=1),
            action('ask', question=f'窗口姓名是什麼？[D{did}:L1]')))
        self.assertEqual(result['status'], 'needs_input')
        self.assertNotIn('partial_result', result)
        self.assertEqual(result['question_citations'], {
            'documents': [{'citation': f'[D{did}:L1]', 'range_valid': True}],
            'replies': [],
        })

    def test_read_cannot_access_other_session_and_reports_incomplete_range(self):
        other = self.store.new_session()
        secret = self.attach('PRIVATE_OTHER_SESSION', other)
        did = self.attach('public', name='public.txt')
        result = a.run_goal(self.store, self.sid, self.goal(), ScriptedEngine(
            action('read', document_id=secret, start_line=1, end_line=1),
            action('read', document_id=did, start_line=1, end_line=2)), max_steps=2)
        self.assertNotIn('PRIVATE_OTHER_SESSION', json.dumps(result))
        self.assertEqual([s['observation']['requested_ranges'][0]['status'] for s in result['steps']],
                         ['document_not_attached', 'line_out_of_bounds'])

    def test_ordered_batch_retains_readable_ranges_and_exact_citation_coverage(self):
        first = self.attach('已確認數量\n已確認窗口', name='first.txt')
        second = self.attach('長' * 10000 + '\n可讀期限', name='second.txt')
        other = self.store.new_session()
        foreign = self.attach('PRIVATE_OTHER_SESSION', other, name='foreign.txt')
        ranges = [
            {'document_id': did, 'start_line': start, 'end_line': end}
            for did, start, end in ((first, 1, 2), (foreign, 1, 1), (second, 3, 3),
                                    (second, 1, 1), (second, 2, 2), (first, 2, 2),
                                    (first, 2, 1), (first, 1, 201))
        ]
        gid = self.goal()
        engine = ScriptedEngine(
            action('read_ranges', ranges=ranges),
            action('finish', report=f'缺漏行不能引用。[D{second}:L3]'),
            action('ask', question='代理人是誰？',
                   partial_result=f'數量和窗口已確認。[D{first}:L1-L2] 期限已讀。[D{second}:L2]'),
        )
        result = a.run_goal(self.store, self.sid, gid, engine)
        self.assertEqual(result['status'], 'needs_input')
        batch = result['steps'][0]['observation']
        self.assertEqual([row['status'] for row in batch['requested_ranges']],
                         ['provided', 'document_not_attached', 'line_out_of_bounds', 'character_limit',
                          'provided', 'provided', 'invalid_range', 'range_too_large'])
        for actual, expected in zip(batch['requested_ranges'], ranges, strict=True):
            self.assertEqual({field: actual[field] for field in expected}, expected)
        self.assertEqual([(row['document_id'], row['text']) for row in batch['excerpts']],
                         [(first, 'L1: 已確認數量\nL2: 已確認窗口'), (second, 'L2: 可讀期限')])
        self.assertNotIn('PRIVATE_OTHER_SESSION', json.dumps(result))
        self.assertEqual(result['steps'][1]['observation']['error_phase'], 'execution')
        self.assertTrue(all(row['range_valid'] for row in result['steps'][2]['observation']['citation_checks']))

        child = a.create_goal(self.store, self.sid, '接續可用資料', parent_id=gid)
        checkpoint = a.get_goal(self.store, self.sid, child)['previous_stage']['checkpoint']
        self.assertEqual(checkpoint['activity'][0]['request']['value']['ranges'], ranges)
        self.assertNotIn('已確認數量', json.dumps(checkpoint, ensure_ascii=False))

    def test_literal_document_lookup_pages_and_scopes_full_line_citations(self):
        did = self.attach('\n'.join(['甲🧭Code 1'] + [f'Code {i}' for i in range(2, 7)]
                                   + ['Code ' + '長' * 8100, 'Code 8', 'code 9']))
        other = self.attach('Code other', name='other.txt')
        gid = self.goal()
        lookup = {'document_id': did, 'query': 'Code', 'start_line': 1}
        engine = ScriptedEngine(action('find_document_text', **lookup),
            action('find_document_text', **{**lookup, 'start_line': 7}),
            action('find_document_text', **{**lookup, 'query': 'Ｃｏｄｅ'}),
            action('finish', report=f'錯誤聲稱已讀超長行 [D{did}:L7]'),
            action('finish', report=f'第 8 行已提供 [D{did}:L8]'))
        result = a.run_goal(self.store, self.sid, gid, engine)
        first, second, no_match, invalid, final = result['steps']
        self.assertNotIn(a.document_ranges.LOOKUP_EVIDENCE_GUIDANCE, engine.prompts[0])
        self.assertTrue(all(a.document_ranges.LOOKUP_EVIDENCE_GUIDANCE in p for p in engine.prompts[1:]))
        page = first['observation']
        self.assertEqual(page['total_matching_lines'], 8)
        self.assertEqual(page['next_start_line'], 7)
        self.assertEqual(page['matches'][0], {'line_number': 1, 'match_start_char': 3,
            'match_end_char': 6, 'line_chars': 8, 'full_line_provided': True})
        self.assertTrue(all(row['document_id'] == did != other for row in page['excerpts']))
        page = second['observation']
        self.assertEqual(page['total_matching_lines'], 8)
        self.assertIsNone(page['next_start_line'])
        self.assertEqual([row['full_line_provided'] for row in page['matches']], [False, True])
        self.assertEqual([row['start_line'] for row in page['excerpts']], [8])
        self.assertEqual(no_match['observation']['total_matching_lines'], 0)
        self.assertEqual(no_match['observation']['excerpts'], [])
        self.assertEqual(invalid['action']['tool'], 'invalid')
        self.assertTrue(final['observation']['citation_checks'][0]['range_valid'])

    def test_literal_document_lookup_batches_distinct_pages_and_shares_excerpts(self):
        lines = ['Code Other'] + [f'Code {n}' for n in range(2, 8)]
        lines += [f'Other {n}' for n in range(8, 14)] + ['VeryLong ' + '長' * 8100]
        did = self.attach('\n'.join(lines))
        self.attach('Code Other', name='excluded.txt')
        requests = [{'query': text, 'start_line': 1} for text in ('Code', 'Other', 'VeryLong', 'Absent')]
        engine = ScriptedEngine(
            action('find_document_text', document_id=did, queries=requests),
            action('find_document_text', document_id=did, query='Other', start_line=13),
            action('finish', report=f'把只有位置的結果當成已讀 [D{did}:L6]'),
            action('finish', report=f'合併原行 [D{did}:L1]，另查續頁 [D{did}:L13]'))
        result = a.run_goal(self.store, self.sid, self.goal(), engine)
        batch, continuation, invalid, final = result['steps']
        observation = batch['observation']
        self.assertEqual([row['start_line'] for row in observation['excerpts']], [1, 2, 3, 4, 5, 8, 9, 10])
        self.assertTrue(all(row['document_id'] == did for row in observation['excerpts']))
        pages = observation['queries']
        self.assertEqual([(p['query'], p['total_matching_lines'], p['next_start_line']) for p in pages],
                         [('Code', 7, 7), ('Other', 7, 13), ('VeryLong', 1, None), ('Absent', 0, None)])
        self.assertEqual([(p['matches'][0]['match_start_char'], p['matches'][0]['full_line_provided'])
                          for p in pages[:3]], [(1, True), (6, True), (1, False)])
        self.assertFalse(pages[0]['matches'][-1]['full_line_provided'])
        self.assertEqual([e['start_line'] for e in continuation['observation']['excerpts']], [13])
        self.assertNotIn('queries', continuation['observation'])
        self.assertEqual(invalid['action']['tool'], 'invalid')
        self.assertTrue(all(c['range_valid'] for c in final['observation']['citation_checks']))

    def test_literal_document_lookup_rejects_duplicate_and_incomplete_batch(self):
        did = self.attach('Code')
        query = {'query': 'Code', 'start_line': 1}
        for queries in ([], [query] * 2, [query] * 7, [query, {'query': 'Other'}],
                        [query, {'query': 'Other', 'start_line': True}]):
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                a.validate_action(json.loads(action('find_document_text', document_id=did, queries=queries)))
        documents = self.store.documents(self.sid, include_content=True)
        args = {'document_id': did, 'queries': [query, {'query': 'Other', 'start_line': 2}]}
        with self.assertRaises(ValueError):
            a.document_ranges.lookup(documents, args)

    def test_literal_lookup_keeps_source_failures_and_same_numbered_lines_separate(self):
        first = self.attach('\n'.join(f'Key Alpha {n}' for n in range(1, 9)))
        second = self.attach('\n'.join(f'Key Beta {n}' for n in range(1, 8)), name='beta.txt')
        short = self.attach('Key Short', name='short.txt')
        other = self.store.new_session()
        foreign = self.attach('Key Foreign', sid=other, name='foreign.txt')
        request = {'query': 'Key', 'start_line': 1}
        sources = [
            {'document_id': second, 'queries': [request, {'query': 'Absent', 'start_line': 1}]},
            {'document_id': foreign, 'queries': [request]},
            {'document_id': short, 'queries': [{**request, 'start_line': 2}]},
            {'document_id': first, 'queries': [request]},
        ]
        engine = ScriptedEngine(
            action('find_document_text', sources=sources),
            action('finish', report=f'未讀來源 [D{foreign}:L1]'),
            action('finish', report=f'乙與甲分別核對 [D{second}:L1] [D{first}:L1]'))
        result = a.run_goal(self.store, self.sid, self.goal(), engine)
        found, invalid, finished = result['steps']
        observation = found['observation']
        self.assertEqual([(s['document_id'], s['status']) for s in observation['sources']],
                         [(second, 'searched'), (foreign, 'document_not_attached'),
                          (short, 'line_out_of_bounds'), (first, 'searched')])
        self.assertNotIn('queries', observation['sources'][1])
        self.assertNotIn('queries', observation['sources'][2])
        self.assertEqual(observation['sources'][2]['line_count'], 1)
        self.assertEqual(observation['sources'][0]['queries'][1]['total_matching_lines'], 0)
        self.assertEqual(observation['sources'][3]['queries'][0]['total_matching_lines'], 8)
        self.assertEqual([(e['document_id'], e['start_line']) for e in observation['excerpts']],
                         [(did, n) for did in (second, first) for n in range(1, 5)])
        self.assertEqual([m['full_line_provided'] for m in observation['sources'][0]['queries'][0]['matches']],
                         [True, True, True, True, False, False])
        self.assertEqual(invalid['action']['tool'], 'invalid')
        self.assertTrue(all(c['range_valid'] for c in finished['observation']['citation_checks']))

    def test_literal_lookup_validates_cross_document_limits(self):
        queries = [{'query': f'Key {n}', 'start_line': 1} for n in range(5)]
        def source(did):
            return {'document_id': did, 'queries': queries}
        for sources in ([], [source(1), source(1)], [source(1), source(2), source(3)],
                        [source(n) for n in range(1, 6)], [source(True)],
                        [{'document_id': 1, 'query': 'Key', 'start_line': 1}]):
            with self.subTest(sources=sources), self.assertRaises(ValueError):
                a.validate_action(json.loads(action('find_document_text', sources=sources)))

    def test_literal_document_lookup_validation_and_cancellation(self):
        did = self.attach('批號=01')
        args = {'document_id': did, 'query': '批號', 'start_line': 1}
        for patch in ({'document_id': True}, {'start_line': 0}, {'query': '\x00'}, {'query': '甲\n乙'},
                      {'query': ' '}, {'query': '查' * 121}, {'query': '\ud800'}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                a.document_ranges.validate_lookup({**args, **patch})
        docs = self.store.documents(self.sid, include_content=True)
        with self.assertRaises(ValueError):
            a.document_ranges.lookup(docs, {**args, 'document_id': did + 1})
        with self.assertRaises(ValueError):
            a.document_ranges.lookup(docs, {**args, 'start_line': 2})
        stop = threading.Event()
        stop.set()
        with self.assertRaises(EngineError) as failed:
            a.document_ranges.lookup(docs, args, stop)
        self.assertEqual(failed.exception.code, 'cancelled')

    def test_batch_range_validation_rejects_duplicate_excess_and_non_integer_args(self):
        ranges = [{'document_id': did, 'start_line': 1, 'end_line': 1} for did in range(1, 9)]
        a.validate_action(json.loads(action('read_ranges', ranges=ranges)))
        invalid = [[], ranges + [ranges[0]], [ranges[0], ranges[0]],
                   [{'document_id': 1, 'start_line': True, 'end_line': 1}],
                   [{'document_id': 1, 'start_line': 1, 'end_line': '2'}]]
        for rows in invalid:
            with self.subTest(ranges=rows), self.assertRaises(ValueError):
                a.validate_action(json.loads(action('read_ranges', ranges=rows)))

    def test_source_change_before_or_during_model_call_stops_action(self):
        did = self.attach('old')
        gid = self.goal()
        def mutate():
            self.attach('new')
            return action('finish', report='不能保存過時成果')
        result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(mutate))
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(result['steps'], [])
        self.assertEqual(a.run_goal(self.store, self.sid, gid, None)['steps'], [])
        self.assertIn('改變', result['notice'])

    def test_cancelled_generation_does_not_execute_action(self):
        cancel = threading.Event()
        def response():
            cancel.set()
            return action('finish', report='不應保存')
        result = a.run_goal(self.store, self.sid, self.goal(), ScriptedEngine(response), cancel=cancel)
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(result['steps'], [])

    def test_failure_preserves_steps_then_recovery_continues(self):
        gid = self.goal()
        def fail():
            raise RuntimeError('PRIVATE_ENGINE_ERROR')
        with self.assertRaises(RuntimeError):
            a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('calculate', operation='sum', values=['1']), fail))
        saved = a.get_goal(self.store, self.sid, gid)
        self.assertEqual(saved['status'], 'failed')
        self.assertNotIn('PRIVATE_ENGINE_ERROR', json.dumps(saved))
        a.update(self.store, gid, 'running')  # Previous process exited; no active lease.
        result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('finish', report='保留先前計算1。')))
        self.assertEqual(result['status'], 'report_ready')
        self.assertEqual(len(result['steps']), 2)

    def test_active_lease_blocks_duplicate_runner_without_state_change(self):
        gid = self.goal()
        with lease(self.store, gid):
            with self.assertRaises(LeaseBusy):
                a.run_goal(self.store, self.sid, gid, None)
        self.assertEqual(a.get_goal(self.store, self.sid, gid)['status'], 'pending')

    def test_step_budgets_survive_restart_and_invalid_actions_count(self):
        gid = self.goal()
        invalid = action('shell', command='DO_NOT_EXECUTE')
        for _ in range(3):
            result = a.run_goal(Store(self.store.path), self.sid, gid, ScriptedEngine(*([invalid] * 12)), max_steps=12)
        self.assertEqual(len(result['steps']), 32)
        self.assertEqual(result['status'], 'paused')
        self.assertEqual(a.run_goal(self.store, self.sid, gid, None)['steps'], result['steps'])
        self.assertTrue(all(s['action']['tool'] == 'invalid' for s in result['steps']))

    def test_exact_arithmetic_and_rejection(self):
        self.assertEqual(a.calculate({'operation': 'sum', 'values': ['0.1', '0.2']})['exact'], '3/10')
        self.assertTrue(a.calculate({'operation': 'quotient', 'values': ['1', '3']})['rounded'])
        self.assertEqual(a.calculate({'operation': 'product', 'values': ['-2', '0.5']})['exact'], '-1')
        self.assertEqual(a.calculate({'operation': 'difference', 'values': ['1', '3']})['exact'], '-2')
        for args in [{'operation': 'sum', 'values': ['__import__("os")']},
                     {'operation': 'quotient', 'values': ['1', '0']},
                     {'operation': 'sum', 'values': [1]}, {'operation': 'sum', 'values': ['1e20']}]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                a.calculate(args)

    def test_recall_excludes_disabled_memory(self):
        self.store.remember('喜歡簡短清楚的回答', 'preference')
        old = self.store.remember('DISABLED_PRIVATE_MEMORY', 'preference')
        self.store.forget(old)
        result = a.run_goal(self.store, self.sid, self.goal(), ScriptedEngine(action('recall', query='回答偏好')), max_steps=1)
        self.assertNotIn('DISABLED_PRIVATE_MEMORY', json.dumps(result, ensure_ascii=False))
        self.assertTrue(result['steps'][0]['observation']['memories'])

    def test_backup_roundtrip_and_legacy_database_migration(self):
        gid = self.goal()
        result = a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('ask', question='日期？')))
        backup = create_backup(self.store.path)
        target = self.root / 'restored'
        restore_backup(backup['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(a.get_goal(restored, self.sid, gid), result)
        with restored.connect() as db:
            db.execute('DROP TABLE autonomous_conversation_history')
            db.execute('DROP TABLE autonomous_continuous_runs')
            db.execute('DROP TABLE autonomous_conversations')
            db.execute('DROP TABLE autonomous_csv_plans')
            db.execute('DROP TABLE autonomous_csv_sources')
            db.execute('DROP TABLE goal_reviews')
            db.execute('DROP TABLE autonomous_delivery_changes')
            db.execute('DROP TABLE autonomous_artifacts')
            db.execute('DROP TABLE autonomous_delivery')
            db.execute('DROP TABLE autonomous_handoffs')
            db.execute('DROP TABLE autonomous_reply_sources')
            db.execute('DROP TABLE autonomous_question_withdrawals')
            db.execute('DROP TABLE autonomous_partial_rechecks')
            db.execute('DROP TABLE autonomous_guidance_sources')
            db.execute('DROP TABLE autonomous_decision_scopes')
            db.execute('DROP TABLE autonomous_quantity_scopes')
            db.execute('DROP TABLE autonomous_steps')
            db.execute('DROP TABLE autonomous_goals')
        self.assertNotIn('autonomous_goals', validate_database(restored.path))
        upgraded = Store(restored.path)
        self.assertEqual(a.goals(upgraded, self.sid), [])
        self.assertEqual(validate_database(upgraded.path)['autonomous_partial_rechecks'], 0)
        with upgraded.connect() as db:
            db.execute('DROP TABLE autonomous_steps')
        with self.assertRaisesRegex(ValueError, '不完整'):
            validate_database(upgraded.path)

    def test_cli_can_create_and_read_without_model(self):
        base = [sys.executable, '-m', 'assistant', '--data-dir', str(self.root), '--session', self.sid]
        result = subprocess.run([*base, '--new-goal', '比較文件'], capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(result.returncode, 0, result.stderr)
        gid = json.loads(result.stdout)['id']
        result = subprocess.run([*base, '--goal-status', gid], capture_output=True, text=True, encoding='utf-8')
        self.assertEqual(json.loads(result.stdout)['objective'], '比較文件')
        result = subprocess.run([*base, '--run-goal', gid, '--goal-steps', '0'], capture_output=True)
        self.assertNotEqual(result.returncode, 0)

    def test_chat_status_is_bounded_and_does_not_replay_saved_tool_data(self):
        for _ in range(4):
            gid = self.goal('x' * 450)
            a.run_goal(self.store, self.sid, gid, ScriptedEngine(action('finish', report='PRIVATE_OLD_REPORT')))
        context = goal_context(self.store, self.sid)
        self.assertTrue(context['limited'])
        self.assertEqual(len(context['goals']), 3)
        self.assertTrue(context['goals'][0]['objective_truncated'])
        self.assertNotIn('PRIVATE_OLD_REPORT', json.dumps(context))
        self.assertEqual(context['goals'][0]['recorded_status'], 'report_ready')
        self.assertEqual(goal_context(self.store, self.store.new_session())['goals'], [])


if __name__ == '__main__':
    unittest.main()
