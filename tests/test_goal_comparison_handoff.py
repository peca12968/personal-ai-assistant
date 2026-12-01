import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant import artifacts, autonomy, goal_comparison_current, goal_comparison_handoff, goal_conversation, goal_guidance, goal_replies
from assistant.autonomy_status import goal_context
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import Assistant
from assistant.store import Store
from assistant.tasks import parse_csv
from test_autonomy import ScriptedEngine, action


class ComparisonHandoffTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.store = Store(self.root / 'state.sqlite3')
        self.sid = self.store.new_session()
        self.names = ['春桃 A2 的置物點交', '春桃 A20 的樣品核收']
        self.fields = ['箱號', '驗收台']
        self.parents = []
        for work, field, value in zip(self.names, self.fields, ['B-22', '榆光台']):
            gid = autonomy.create_goal(self.store, self.sid, work)
            self.parents.append(gid)
            autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(action('ask', question=f'請提供{field}。')))
            view = goal_replies.snapshot(self.store, self.sid, gid)
            goal_replies.save(self.store, self.sid, gid, value, expected_fingerprint=view['fingerprint'])
        pairs = '和'.join(f'「{work}」的「{field}」' for work, field in zip(self.names, self.fields))
        question = f'比較{pairs}最後已確認的欄值。每件一行。'
        self.answer = Assistant(self.store, ScriptedEngine('歷史比較內容不可代替來源。')).ask(self.sid, question)
        self.objective = ('沿用剛才的比較表。交付 JSON 陣列，每列只包含'
                          '「工作」、「欄位」、「範圍」、「確認值」、「來源種類」、「來源編號」。')

    def rows(self, value='榆光台', kind='補充'):
        return json.dumps([
            {'工作': self.names[0], '欄位': self.fields[0], '範圍': '', '確認值': 'B-22', '來源種類': '補充', '來源編號': 1},
            {'工作': self.names[1], '欄位': self.fields[1], '範圍': '', '確認值': value, '來源種類': kind, '來源編號': 1},
        ], ensure_ascii=False)

    def test_comparison_requires_explicit_bring_in_and_can_limit_rows(self):
        for options, title in (({}, self.objective),
                               ({'from_chat': True}, '整理一份待辦清單。'),
                               ({'from_chat': True}, self.objective + '不要沿用剛才的比較表。')):
            gid = autonomy.create_goal(self.store, self.sid, title, **options)
            snapshot = autonomy.get_goal(self.store, self.sid, gid)['conversation_context']
            self.assertNotIn(goal_comparison_handoff.BASIS, snapshot or {})
        name, field = self.names[1], self.fields[1]
        gid = autonomy.create_goal(self.store, self.sid, f'沿用剛才的比較表。只帶入「{name}」的「{field}」。',
                                   from_chat=True)
        snapshot = autonomy.get_goal(self.store, self.sid, gid)['conversation_context']
        basis = snapshot[goal_comparison_handoff.BASIS]
        self.assertEqual((basis['answer_id'], basis['indices']), (self.answer['id'], [1]))
        prompt = ScriptedEngine(action('finish', report='榆光台'))
        autonomy.run_goal(self.store, self.sid, gid, prompt, max_steps=1)
        payload = json.loads(prompt.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        self.assertEqual([row['goal_id'] for row in payload['verified_work_fields']], [self.parents[1]])
        self.assertNotIn('B-22', json.dumps(payload['verified_work_fields'], ensure_ascii=False))

    def test_comparison_with_uncounted_list_binds_latest_answer_on_restore(self):
        pairs = '\n'.join(f'「{work}」的「{field}」' for work, field in zip(self.names, self.fields))
        question = f'請對照下列任務各自最後一次已正式保存的欄值：\n{pairs}\n每件一行。'
        answer = Assistant(self.store, ScriptedEngine('B-22\n榆光台')).ask(self.sid, question)
        context = self.store.answer_context(answer['id'])
        self.assertEqual(context['current_request'], question)
        rows = context['autonomous_goals']['saved_work_fields']
        self.assertEqual([row['goal_id'] for row in rows], self.parents)
        self.assertEqual([row['value'] for row in rows], ['B-22', '榆光台'])

        gid = autonomy.create_goal(self.store, self.sid, self.objective, from_chat=True, file_delivery=True)
        snapshot = autonomy.get_goal(self.store, self.sid, gid)
        basis = snapshot['conversation_context'][goal_comparison_handoff.BASIS]
        self.assertEqual(basis['answer_id'], answer['id'])
        self.assertEqual(basis['indices'], [0, 1])
        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'natural')
        restored = Store(self.root / 'natural' / 'assistant.sqlite3')
        self.assertEqual(restored.answer_context(answer['id']), context)
        self.assertEqual(autonomy.get_goal(restored, self.sid, gid), snapshot)

    def test_latest_visible_table_supersedes_earlier_work_evidence(self):
        table = '| 方式 | 特點 |\n| --- | --- |\n| 紙本 | 免網路 |\n| 電子 | 可搜尋 |'
        objective = '沿用本對話最後一張比較表，做一頁摘要。'
        older = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        older_snapshot = autonomy.get_goal(self.store, self.sid, older)
        for request in ('把比較問題改成更口語的示例。', '請比較兩種入場方式，但只示範原始格式。'):
            answer = f'```markdown\n{table}\n```'
            Assistant(self.store, ScriptedEngine(answer)).ask(self.sid, request)
            held = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
            snapshot = autonomy.get_goal(self.store, self.sid, held)['conversation_context']
            self.assertEqual(snapshot[goal_comparison_handoff.BASIS]['answer_id'], self.answer['id'])

        request = '另一個主題，請比較紙本和電子入場表。'
        newest = Assistant(self.store, ScriptedEngine(table)).ask(self.sid, request)
        Assistant(self.store, ScriptedEngine('請帶筆記本。')).ask(self.sid, '請提醒我攜帶筆記本。')
        gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        held = autonomy.get_goal(self.store, self.sid, gid)['conversation_context']
        self.assertNotIn(goal_comparison_handoff.BASIS, held)
        reference = held[goal_comparison_handoff.REFERENCE]
        self.assertEqual((reference['answer_id'], reference['request'], reference['answer']),
                         (newest['id'], request, table))

        work_goal = autonomy.create_goal(self.store, self.sid, '沿用最近兩件工作的比較表，整理來源。', from_chat=True)
        self.assertEqual(autonomy.get_goal(self.store, self.sid, work_goal)['conversation_context']
                         [goal_comparison_handoff.BASIS]['answer_id'], self.answer['id'])
        run = ScriptedEngine(action('finish', report='紙本免網路，電子可搜尋。'))
        final = autonomy.run_goal(self.store, self.sid, gid, run)
        payload = json.loads(run.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        self.assertNotIn('verified_work_fields', payload)
        self.assertEqual(payload['conversation_context'][goal_comparison_handoff.REFERENCE], reference)

        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'latest-table')
        restored = Store(self.root / 'latest-table' / 'assistant.sqlite3')
        self.assertEqual(autonomy.get_goal(restored, self.sid, gid), final)
        self.assertEqual(autonomy.get_goal(restored, self.sid, older), older_snapshot)
        with restored.connect() as db:
            held[goal_comparison_handoff.REFERENCE]['answer'] = table.replace('可搜尋', '可收費')
            db.execute('UPDATE autonomous_conversations SET context_json=?,context_sha256=? WHERE goal_id=?',
                       (json.dumps(held, ensure_ascii=False), goal_conversation.digest(held), gid))
        with self.assertRaisesRegex(ValueError, '比較回答快照'):
            validate_database(restored.path)

    def test_explicit_answer_number_binds_an_older_completed_comparison(self):
        table = '| 工序 | 適用時間 |\n| --- | --- |\n| 預約分流 | 開館前 |\n| 現場領號 | 開館後 |'
        question = '請比較預約分流和現場領號。'
        ordinary = Assistant(self.store, ScriptedEngine(table)).ask(self.sid, question)
        for _ in range(goal_conversation.MAX_MESSAGES):
            self.store.add_message(self.sid, 'user', '補充的是一般行程。')

        first = f'沿用回答 #{self.answer["id"]} 的比較表，整理保存欄位。'
        old = autonomy.create_goal(self.store, self.sid, first, from_chat=True)
        loaded = autonomy.get_goal(self.store, self.sid, old)['conversation_context']
        self.assertNotIn(self.answer['id'], [row['message_id'] for row in loaded['messages']])
        basis = loaded[goal_comparison_handoff.BASIS]
        self.assertEqual((basis['answer_id'], basis['version']), (self.answer['id'], 3))
        self.assertEqual(loaded[goal_comparison_handoff.REFERENCE]['answer_id'], self.answer['id'])

        second = f'沿用回答 #{ordinary["id"]} 的比較表，整理排隊說明。'
        new = autonomy.create_goal(self.store, self.sid, second, from_chat=True)
        snapshot = autonomy.get_goal(self.store, self.sid, new)
        context = snapshot['conversation_context']
        self.assertNotIn(goal_comparison_handoff.BASIS, context)
        self.assertEqual(context[goal_comparison_handoff.REFERENCE]['answer'], table)
        before = autonomy.goals(self.store, self.sid)
        foreign = self.store.new_session()
        elsewhere = Assistant(self.store, ScriptedEngine(table)).ask(foreign, question)
        for request in (first + second, second.replace(str(ordinary['id']), '999999'),
                        second.replace(f'#{ordinary["id"]}', f'#{elsewhere["id"]}')):
            with self.subTest(request=request), self.assertRaisesRegex(ValueError, '比較回答|指定的已完成回答'):
                autonomy.create_goal(self.store, self.sid, request, from_chat=True)
        self.assertEqual(autonomy.goals(self.store, self.sid), before)

        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'pinned')
        restored = Store(self.root / 'pinned' / 'assistant.sqlite3')
        self.assertEqual(autonomy.get_goal(restored, self.sid, new), snapshot)
        self.assertEqual(autonomy.get_goal(restored, self.sid, old)['conversation_context'], loaded)

    def test_latest_result_can_use_prose_and_table_request_keeps_its_form(self):
        table = '| 方式 | 特點 |\n| --- | --- |\n| 紙本 | 免網路 |\n| 電子 | 可搜尋 |'
        earlier = Assistant(self.store, ScriptedEngine(table)).ask(self.sid, '比較紙本和電子的適用情況。')
        request = '換個主題，請比較「伸縮旗」與「牆面箭頭」的適用情況。用兩句話。'
        prose = '伸縮旗較適合入口廣場。牆面箭頭適用於狹長走道。'
        later = Assistant(self.store, ScriptedEngine(prose)).ask(self.sid, request)
        for user, reply in (
            ('請抄一份示例答案。', prose),
            (request, '```markdown\n' + prose + '\n```'),
            (request, '資料不足，無法比較伸縮旗和牆面箭頭。伸縮旗適合哪裡？牆面箭頭適用於哪裡？'),
            (request, '伸縮旗適合入口廣場。牆面箭頭的資料還需要你提供。請提供牆面箭頭資料。'),
        ):
            Assistant(self.store, ScriptedEngine(reply)).ask(self.sid, user)

        result_request = '沿用本對話最後一次比較結果，整理交接摘要。'
        capture = goal_comparison_handoff.capture
        with patch('assistant.goal_comparison_handoff.capture',
                   side_effect=lambda *args: capture(*args, reference_version=1)):
            old = autonomy.create_goal(self.store, self.sid, result_request, from_chat=True)
        old_state = autonomy.get_goal(self.store, self.sid, old)
        old_reference = old_state['conversation_context'][goal_comparison_handoff.REFERENCE]
        self.assertEqual((old_reference['answer_id'], old_reference['version']), (earlier['id'], 1))

        options = ((result_request, later, request),
                   ('沿用本對話最後一張比較表，整理結果。', earlier, '比較紙本和電子的適用情況。'),
                   (f'沿用回答 #{later["id"]} 的比較結果，整理摘要。', later, request))
        captured = []
        for objective, chosen, original in options:
            with self.subTest(objective=objective):
                gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
                state = autonomy.get_goal(self.store, self.sid, gid)
                context = state['conversation_context']
                self.assertNotIn(goal_comparison_handoff.BASIS, context)
                ref = context[goal_comparison_handoff.REFERENCE]
                self.assertEqual(ref, {'answer_id': chosen['id'], 'user_id': chosen['user_message_id'],
                                       'request': original, 'answer': chosen['content'], 'version': 5})
                captured.append((gid, state))
        with self.assertRaisesRegex(ValueError, '比較形式'):
            autonomy.create_goal(self.store, self.sid, f'沿用回答 #{later["id"]} 的比較表。', from_chat=True)

        relation_request = '請比較「伸縮旗」和「牆面箭頭」的安裝時間。'
        relation = '牆面箭頭的安裝時間比伸縮旗少 7 分鐘。'
        relative = Assistant(self.store, ScriptedEngine(relation)).ask(self.sid, relation_request)
        Assistant(self.store, ScriptedEngine('牆面箭頭比伸縮旗快嗎？')).ask(self.sid, relation_request)
        gid = autonomy.create_goal(self.store, self.sid, result_request, from_chat=True)
        state = autonomy.get_goal(self.store, self.sid, gid)
        self.assertEqual(state['conversation_context'][goal_comparison_handoff.REFERENCE]['answer_id'], relative['id'])
        captured.append((gid, state))

        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'prose')
        restored = Store(self.root / 'prose' / 'assistant.sqlite3')
        self.assertEqual(autonomy.get_goal(restored, self.sid, old), old_state)
        for gid, state in captured:
            self.assertEqual(autonomy.get_goal(restored, self.sid, gid), state)

    def test_named_options_scope_keeps_only_matching_comparisons(self):
        older_table = '| 特點 | 導視牌 | 地板貼 |\n| --- | --- | --- |\n| 適用位置 | 樓梯口 | 走道 |\n| 來源 | 會議 | 實測 |'
        old = Assistant(self.store, ScriptedEngine(older_table)).ask(self.sid, '比較導視牌和地板貼。')
        newer_table = '| 方式 | 適用 |\n| --- | --- |\n| 導視牌 | 門口 |\n| 桌面卡 | 櫃台 |'
        Assistant(self.store, ScriptedEngine(newer_table)).ask(self.sid, '比較導視牌和桌面卡。')
        prose = '掛繩標籤適用於入口。腕帶標記適用於報到桌。'
        recent = Assistant(self.store, ScriptedEngine(prose)).ask(self.sid, '請比較掛繩標籤與腕帶標記的適用情況。')
        question = '請比較「臨時紙條」和「櫃台標記」。'
        Assistant(self.store, ScriptedEngine('這兩項資料還缺。可提供兩種方式的適用情況嗎？')).ask(self.sid, question)
        prefix = '沿用本對話最後一次比較結果'
        old_options = '，只整理「導視牌」與「地板貼」的適用位置。'
        recent_options = '。整理「腕帶標記」及「掛繩標籤」的適用情況。'

        capture = goal_comparison_handoff.capture
        with patch('assistant.goal_comparison_handoff.capture',
                   side_effect=lambda *args: capture(*args, reference_version=2)):
            old_goal = autonomy.create_goal(self.store, self.sid, prefix + old_options, from_chat=True)
        old_snapshot = autonomy.get_goal(self.store, self.sid, old_goal)
        previous = old_snapshot['conversation_context'][goal_comparison_handoff.REFERENCE]
        self.assertEqual((previous['answer_id'], previous['version']), (recent['id'], 2))

        expected = (
            (prefix + old_options, old),
            (prefix + recent_options, recent),
            ('沿用最後一張比較表：只整理「導視牌」與「地板貼」。', old),
            (prefix + '。範例「只整理『臨時紙條』和『櫃台標記』」。', recent),
            (f'沿用回答 #{old["id"]} 的比較結果' + old_options, old),
            (prefix + '，只整理「臨時紙條」與「櫃台標記」的適用情況。', None),
            (prefix + '，只整理「導視牌」和「腕帶標記」的適用位置。', None),
            (prefix + '，只整理「導視」和「地板貼」的適用位置。', None),
        )
        captured = []
        for objective, chosen in expected:
            with self.subTest(objective=objective):
                gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
                snapshot = autonomy.get_goal(self.store, self.sid, gid)
                context = snapshot['conversation_context']
                self.assertNotIn(goal_comparison_handoff.BASIS, context)
                if chosen is None:
                    self.assertNotIn(goal_comparison_handoff.REFERENCE, context)
                    self.assertIn(question, [item['content'] for item in context['messages']])
                else:
                    ref = context[goal_comparison_handoff.REFERENCE]
                    self.assertEqual((ref['answer_id'], ref['version'], ref['answer']),
                                     (chosen['id'], 5, chosen['content']))
                captured.append((gid, snapshot))
        with self.assertRaisesRegex(ValueError, '選項名稱'):
            autonomy.create_goal(self.store, self.sid, f'沿用回答 #{recent["id"]} 的比較結果' + old_options,
                                 from_chat=True)

        first_work, second_work = self.names
        work_goal = autonomy.create_goal(
            self.store, self.sid, prefix + f'，只整理「{first_work}」和「{second_work}」。', from_chat=True)
        work_state = autonomy.get_goal(self.store, self.sid, work_goal)
        info = work_state['conversation_context']
        self.assertEqual(info[goal_comparison_handoff.BASIS]['indices'], [0, 1])
        self.assertEqual(info[goal_comparison_handoff.REFERENCE]['answer_id'], self.answer['id'])
        captured.append((work_goal, work_state))

        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'named-scope')
        copy = Store(self.root / 'named-scope' / 'assistant.sqlite3')
        self.assertEqual(autonomy.get_goal(copy, self.sid, old_goal), old_snapshot)
        for gid, snapshot in captured:
            self.assertEqual(autonomy.get_goal(copy, self.sid, gid), snapshot)

    def test_named_dimension_keeps_the_matching_cells_and_legacy_recency(self):
        request = '請比較「導視牌」和「地板貼」的放置位置。'
        headers = '| 欄目 | 導視牌 | 地板貼 |\n| --- | --- | --- |'
        earlier = Assistant(self.store, ScriptedEngine(headers + '\n| 放置位置 | 樓梯口 | 走道 |\n| 適用 | 晚班 | 全日 |')).ask(self.sid, request)
        incomplete = headers + '\n| 放置位置 | 櫃台 | **待確認** [補充#1] |\n| 適用 | 全日 | 全日 |'
        Assistant(self.store, ScriptedEngine(incomplete)).ask(self.sid, request)
        recent = Assistant(self.store, ScriptedEngine('導視牌比地板貼省 7 分鐘。')).ask(
            self.sid, '比較「導視牌」與「地板貼」的布置時間。')
        lead = '沿用最後一次比較結果，只整理「導視牌」與「地板貼」'
        position = lead + '在放置位置上的差異。'
        capture = goal_comparison_handoff.capture
        with patch('assistant.goal_comparison_handoff.capture',
                   side_effect=lambda *args: capture(*args, reference_version=3)):
            legacy = autonomy.create_goal(self.store, self.sid, position, from_chat=True)
        legacy_state = autonomy.get_goal(self.store, self.sid, legacy)
        ref = legacy_state['conversation_context'][goal_comparison_handoff.REFERENCE]
        self.assertEqual((ref['answer_id'], ref['version']), (recent['id'], 3))

        tracked = [(legacy, legacy_state)]
        for objective, expected in ((position, earlier), (lead + '的布置時間。', recent),
                                    (lead + '。', recent), (lead + '的維護成本。', None)):
            with self.subTest(objective=objective):
                gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
                state = autonomy.get_goal(self.store, self.sid, gid)
                ref = state['conversation_context'].get(goal_comparison_handoff.REFERENCE)
                if expected:
                    self.assertEqual((ref['answer_id'], ref['version']), (expected['id'], 5))
                else:
                    self.assertIsNone(ref)
                tracked.append((gid, state))
        with self.assertRaisesRegex(ValueError, '比較形式'):
            autonomy.create_goal(self.store, self.sid, f'沿用回答 #{recent["id"]} 的比較結果，'
                                 '只整理「導視牌」與「地板貼」的放置位置。', from_chat=True)

        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'dimensions')
        copy = Store(self.root / 'dimensions' / 'assistant.sqlite3')
        for gid, state in tracked:
            self.assertEqual(autonomy.get_goal(copy, self.sid, gid), state)

    def test_formal_withdrawal_blocks_old_and_unconfirmed_repeated_values(self):
        compare = '請比較「隔音板」和「固定簾」的存放位置。'
        objective = '沿用本對話最後一次比較結果，只整理「隔音板」和「固定簾」的存放位置。'
        title = '| 方案 | 存放位置 |\n| --- | --- |\n'
        complete = title + '| 隔音板 | 星枇格 |\n| 固定簾 | 天晴架 |'
        old = Assistant(self.store, ScriptedEngine(complete)).ask(
            self.sid, compare + '隔音板放星枇格，固定簾放天晴架。')
        partial = complete.replace('星枇格', '待確認')
        latest = Assistant(self.store, ScriptedEngine(partial)).ask(
            self.sid, compare + '正式撤回隔音板先前保存的存放位置，過去的位置不可再用。固定簾仍放天晴架。')
        capture = goal_comparison_handoff.capture
        with patch('assistant.goal_comparison_handoff.capture',
                   side_effect=lambda *args: capture(*args, reference_version=4)):
            legacy = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        before = autonomy.get_goal(self.store, self.sid, legacy)
        ref = before['conversation_context'][goal_comparison_handoff.REFERENCE]
        self.assertEqual((ref['answer_id'], ref['version']), (old['id'], 4))

        gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        engine = ScriptedEngine(action('ask', question='隔音板的新存放位置是哪裡？', partial_result=partial))
        waiting = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        payload = json.loads(engine.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        context = payload['conversation_context']
        self.assertNotIn(goal_comparison_handoff.REFERENCE, context)
        self.assertNotIn('verified_work_fields', payload)
        self.assertIn((latest['id'], partial), [(item['message_id'], item['content']) for item in context['messages']])

        historical = f'沿用回答 #{old["id"]} 的比較表，只整理「隔音板」和「固定簾」的存放位置。'
        history = autonomy.create_goal(self.store, self.sid, historical, from_chat=True)
        saved_history = autonomy.get_goal(self.store, self.sid, history)
        self.assertEqual(saved_history['conversation_context'][goal_comparison_handoff.REFERENCE]['answer'], complete)
        current_pin = autonomy.create_goal(self.store, self.sid, historical + '交付現行的位置。', from_chat=True)
        current_pin_state = autonomy.get_goal(self.store, self.sid, current_pin)
        self.assertEqual(current_pin_state['conversation_context'][goal_comparison_current.KEY]['rows'][0]['status'],
                         'withdrawn')

        wrong = complete.replace('星枇格', '雲棗架')
        reconfirm = '重新正式確認「隔音板」的「存放位置」為楊木櫃。'
        for answer, request in ((complete, compare), (wrong, compare + reconfirm)):
            Assistant(self.store, ScriptedEngine(answer)).ask(self.sid, request)
            picked = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
            self.assertNotIn(goal_comparison_handoff.REFERENCE,
                             autonomy.get_goal(self.store, self.sid, picked)['conversation_context'])
        current = complete.replace('星枇格', '楊木櫃')
        correct = Assistant(self.store, ScriptedEngine(current)).ask(self.sid, compare + reconfirm)
        chosen = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        chosen_state = autonomy.get_goal(self.store, self.sid, chosen)
        self.assertEqual(chosen_state['conversation_context'][goal_comparison_handoff.REFERENCE]['answer_id'],
                         correct['id'])
        self.store.add_message(self.sid, 'user', '隔音板的存放位置已正式撤回。')
        later = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        self.assertNotIn(goal_comparison_handoff.REFERENCE,
                         autonomy.get_goal(self.store, self.sid, later)['conversation_context'])

        saved = create_backup(self.store.path)
        restore_backup(saved['path'], self.root / 'authority')
        copy = Store(self.root / 'authority' / 'assistant.sqlite3')
        for goal, state in ((legacy, before), (gid, waiting), (chosen, chosen_state), (history, saved_history),
                            (current_pin, current_pin_state)):
            self.assertEqual(autonomy.get_goal(copy, self.sid, goal), state)

    def test_current_comparison_skips_proposal_without_blocking_other_scopes(self):
        compare = '請比較「隔音板」和「固定簾」的存放位置。'
        head = '| 方案 | 存放位置 |\n| --- | --- |\n'
        base = head + '| 隔音板 | 星枇格 |\n| 固定簾 | 天晴架 |'
        approved = Assistant(self.store, ScriptedEngine(base)).ask(self.sid, compare)
        proposed = head + '| 隔音板 | 提議：秋堇袋 |\n| 固定簾 | 提議：琉槐台 |'
        proposal = Assistant(self.store, ScriptedEngine(proposed)).ask(
            self.sid, compare + '這只是提案，尚未正式採用。')
        for control in ('正式撤回隔音板的布置時間。', '正式撤回隔音板甲的存放位置。',
                        '請讀例句「正式撤回隔音板的存放位置」。',
                        '如果改成夏季，正式撤回隔音板的存放位置。'):
            self.store.add_message(self.sid, 'user', control)
        objective = '沿用本對話最後一次比較結果，只整理「隔音板」和「固定簾」的存放位置。'
        for extra, expected in (('交付現行已正式確認的結果。', approved), ('交付原比較的提案。', proposal)):
            gid = autonomy.create_goal(self.store, self.sid, objective + extra, from_chat=True)
            self.assertEqual(autonomy.get_goal(self.store, self.sid, gid)['conversation_context']
                             [goal_comparison_handoff.REFERENCE]['answer_id'], expected['id'])
        with self.assertRaisesRegex(ValueError, '尚未採用'):
            autonomy.create_goal(self.store, self.sid, f'沿用回答 #{proposal["id"]} 的比較表。'
                                 '只整理「隔音板」和「固定簾」的存放位置。交付現行的位置。', from_chat=True)

    def test_current_pin_uses_older_scoped_decisions_and_freezes_them(self):
        compare = '請比較「行動舞台」和「折疊幕架」的裝卸時間。'
        table = '| 方案 | 裝卸時間 |\n| --- | --- |\n| 行動舞台 | 14:10 |\n| 折疊幕架 | 13:20 |'
        original = Assistant(self.store, ScriptedEngine(table)).ask(self.sid, compare)
        historical = f'沿用回答 #{original["id"]} 的比較表。只整理「行動舞台」和「折疊幕架」的裝卸時間。'
        objective = historical + '交付現行結果，缺的只問缺項。'
        correction = '正式更正裝卸時間的舊比較。折疊幕架原本的13:20取消，正式改成13:45。'
        correction_id = self.store.add_message(self.sid, 'user', correction)
        withdrawal = '行動舞台的裝卸時間已正式撤回。'
        withdrawal_id = self.store.add_message(self.sid, 'user', withdrawal)
        self.store.add_message(self.sid, 'user', '如果車輛到了，正式確認行動舞台的裝卸時間為15:10。')
        self.store.add_message(self.sid, 'user', '正式確認行動舞台的裝卸時間為15:10（如果貨梯可用）。')
        self.store.add_message(self.sid, 'user', '「正式確認行動舞台的裝卸時間為15:10」。')
        self.store.add_message(self.sid, 'user', '這只是提案。正式確認行動舞台的裝卸時間為15:10。')
        self.store.add_message(self.sid, 'user', '正式撤回折疊幕架乙的裝卸時間。')
        self.store.add_message(self.sid, 'user', '正式更正裝卸時間的舊比較。正式更正預約時間的舊比較。'
                                                '折疊幕架原本的13:45取消，正式改成18:00。')
        different_session = self.store.new_session()
        self.store.add_message(different_session, 'user', '正式確認行動舞台的裝卸時間為17:30。')
        for _ in range(goal_conversation.MAX_MESSAGES + 2):
            self.store.add_message(self.sid, 'user', '一般行程提醒，月底複核。')

        with patch('assistant.goal_comparison_current.capture', return_value=None):
            legacy = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        legacy_state = autonomy.get_goal(self.store, self.sid, legacy)
        self.assertEqual(legacy_state['conversation_context'][goal_comparison_handoff.REFERENCE]['version'], 5)

        gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        engine = ScriptedEngine(action('ask', question='行動舞台的裝卸時間是哪時？', partial_result='折疊幕架 13:45'))
        waiting = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        context = waiting['conversation_context']
        checked = context[goal_comparison_current.KEY]
        self.assertNotIn(goal_comparison_handoff.REFERENCE, context)
        self.assertNotIn(withdrawal_id, [row['message_id'] for row in context['messages']])
        self.assertEqual([(row['status'], row['value'], row['source']['message_id']) for row in checked['rows']],
                         [('withdrawn', None, withdrawal_id), ('confirmed', '13:45', correction_id)])
        payload = json.loads(engine.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        self.assertEqual(payload['conversation_context'][goal_comparison_current.KEY], checked)

        confirmation_id = self.store.add_message(self.sid, 'user', '重新正式確認「行動舞台」的裝卸時間為16:45。')
        fresh = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        fresh_state = autonomy.get_goal(self.store, self.sid, fresh)
        updated = fresh_state['conversation_context'][goal_comparison_current.KEY]['rows'][0]
        self.assertEqual((updated['status'], updated['value'], updated['source']['message_id']),
                         ('confirmed', '16:45', confirmation_id))
        history = autonomy.create_goal(self.store, self.sid, historical + '回顧當時的原始比較。', from_chat=True)
        historical_state = autonomy.get_goal(self.store, self.sid, history)
        self.assertEqual(historical_state['conversation_context'][goal_comparison_handoff.REFERENCE]['answer'], table)
        self.assertNotIn(goal_comparison_current.KEY, historical_state['conversation_context'])

        backup = create_backup(self.store.path)
        restore_backup(backup['path'], self.root / 'current-pin')
        copy = Store(self.root / 'current-pin' / 'assistant.sqlite3')
        for goal, state in ((gid, waiting), (fresh, fresh_state), (history, historical_state), (legacy, legacy_state)):
            self.assertEqual(autonomy.get_goal(copy, self.sid, goal), state)
        with copy.connect() as db:
            checked['rows'][0]['source']['quote'] = '正式撤回另一個工作。'
            db.execute('UPDATE autonomous_conversations SET context_json=?,context_sha256=? WHERE goal_id=?',
                       (json.dumps(context, ensure_ascii=False), goal_conversation.digest(context), gid))
        with self.assertRaisesRegex(ValueError, '比較現行欄值快照'):
            validate_database(copy.path)

    def test_current_pin_preserves_competing_confirmations_and_independent_edits(self):
        snapshots = []
        deliveries = []
        for names, field, original_values, alternatives, independent in (
                (('東門冷藏櫃', '西門冷藏櫃'), '開門時間', ('06:00', '07:00'), ('06:20', '06:40'), '07:30'),
                (('西園取件架', '東園取件架'), '封條代號', ('A-4', 'A-5'), ('B-4', 'C-4'), 'D-5')):
            with self.subTest(field=field):
                sid = self.store.new_session()
                first, second = names
                def name(subject):
                    return f'「{subject}」的「{field}」'

                table = (f'| 方案 | {field} |\n| --- | --- |\n| {first} | {original_values[0]} |\n'
                         f'| {second} | {original_values[1]} |')
                original = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                objective = (f'沿用回答 #{original["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             '交付現行結果，缺的只問缺項。')
                statements = [f'正式確認{name(first)}為{alternatives[0]}', f'正式確認{name(second)}為{independent}',
                              f'正式確認{name(first)}為{alternatives[1]}']
                update_id = self.store.add_message(sid, 'user', '。'.join(statements) + '。')
                self.store.add_message(sid, 'user', f'正式撤回{name(second)}，等新安排核准再執行。')

                def state_for(goal, store=self.store):
                    return autonomy.get_goal(store, sid, goal)['conversation_context'][goal_comparison_current.KEY]

                goal = autonomy.create_goal(self.store, sid, objective, from_chat=True)
                state = state_for(goal)
                self.assertEqual([(row['status'], row['value']) for row in state['rows']],
                                 [('conflicted', None), ('confirmed', independent)])
                changed, retained = state['rows']
                self.assertEqual(changed['alternatives'], [
                    {'value': value, 'source': {'kind': 'user', 'message_id': update_id, 'quote': quote}}
                    for value, quote in zip(alternatives, statements[::2], strict=True)])
                self.assertEqual(retained['source']['quote'], statements[1])
                engine = ScriptedEngine()
                waiting = autonomy.run_goal(self.store, sid, goal, engine, max_steps=1)
                self.assertEqual(len(engine.prompts), 0)
                self.assertIn(name(first), waiting['question'])
                self.assertEqual(waiting['status'], 'needs_input')

                capture = goal_comparison_current.capture
                with patch.object(goal_comparison_current, 'capture', side_effect=lambda *a, **kw: capture(
                        *a, version=kw.get('version', 1))):
                    older = autonomy.create_goal(self.store, sid, objective, from_chat=True)
                previous = state_for(older)
                self.assertEqual((previous['version'], previous['rows'][0]['value']), (1, alternatives[1]))
                self.store.add_message(sid, 'user', f'重新正式確認{name(first)}為{alternatives[0]}。')
                fresh = autonomy.create_goal(self.store, sid, objective + '交付「現行欄值.json」。',
                                             from_chat=True, file_delivery=True)
                self.assertEqual([row['value'] for row in state_for(fresh)['rows']], [alternatives[0], independent])
                self.assertEqual(state_for(goal), state)
                content = json.dumps({first: alternatives[0], second: independent}, ensure_ascii=False)
                result = autonomy.run_goal(self.store, sid, fresh, ScriptedEngine(
                    action('write_artifact', filename='現行欄值.json', content=content),
                    action('deliver', filenames=['現行欄值.json'], report='已交付現行欄值。')))
                self.assertEqual(result['status'], 'report_ready')
                self.assertEqual((artifacts.directory(self.store, fresh) / '現行欄值.json').read_bytes(), content.encode())
                deliveries.append((sid, fresh, content))
                snapshots.extend(((sid, goal, state), (sid, fresh, state_for(fresh)), (sid, older, previous)))

        saved = create_backup(self.store.path)
        restore_backup(saved['path'], self.root / 'conflicted-pin')
        copy = Store(self.root / 'conflicted-pin' / 'assistant.sqlite3')
        for sid, goal, state in snapshots:
            self.assertEqual(autonomy.get_goal(copy, sid, goal)['conversation_context'][goal_comparison_current.KEY], state)
        for sid, goal, content in deliveries:
            artifacts.rebuild(copy, sid, goal)
            self.assertEqual((artifacts.directory(copy, goal) / '現行欄值.json').read_bytes(), content.encode())

    def test_current_pin_can_resolve_a_saved_conflict_without_recreating_the_goal(self):
        names = ('黑盒備份庫', '藍盒備份庫')
        field = '收件櫃號'
        table = '| 方案 | 收件櫃號 |\n| --- | --- |\n| 黑盒備份庫 | A-1 |\n| 藍盒備份庫 | B-1 |'
        original = Assistant(self.store, ScriptedEngine(table)).ask(self.sid, '請比較「黑盒備份庫」和「藍盒備份庫」的收件櫃號。')
        self.store.add_message(self.sid, 'user', '正式確認「黑盒備份庫」的「收件櫃號」為A-3。'
                               '正式確認「藍盒備份庫」的「收件櫃號」為B-8。正式確認「黑盒備份庫」的「收件櫃號」為A-2。')
        objective = (f'沿用回答 #{original["id"]} 的比較表。只整理「黑盒備份庫」和「藍盒備份庫」的收件櫃號。'
                     '交付現行結果。缺的只問缺項。交付「櫃號.json」。')
        allowed = autonomy.create_goal(self.store, self.sid, objective + '缺項填待確認即可。',
                                       from_chat=True, file_delivery=True)
        pending_json = json.dumps({names[0]: '待確認', names[1]: 'B-8'}, ensure_ascii=False)
        allowed_result = autonomy.run_goal(self.store, self.sid, allowed, ScriptedEngine(
            action('write_artifact', filename='櫃號.json', content=pending_json),
            action('deliver', filenames=['櫃號.json'], report='已依指定保留待確認欄位。')))
        self.assertEqual(allowed_result['status'], 'report_ready')
        self.assertEqual((artifacts.directory(self.store, allowed) / '櫃號.json').read_bytes(), pending_json.encode())

        gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True, file_delivery=True)
        guess = ScriptedEngine(action('write_artifact', filename='櫃號.json', content='{"黑盒備份庫":"A-2"}'))
        waiting = autonomy.run_goal(self.store, self.sid, gid, guess, max_steps=1)
        self.assertEqual(len(guess.prompts), 0)
        self.assertEqual(waiting['status'], 'needs_input')
        self.assertIn(f'「{names[0]}」的「{field}」', waiting['question'])
        self.assertLess(waiting['question'].index('A-3'), waiting['question'].index('A-2'))
        self.assertIn('B-8', waiting['steps'][-1]['action']['args']['partial_result'])

        def reply(store, text):
            view = goal_replies.snapshot(store, self.sid, gid)
            goal_replies.save(store, self.sid, gid, text, expected_fingerprint=view['fingerprint'])

        reply(self.store, '如果主管同意就用第二個。')
        rejected = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=1)
        self.assertEqual(rejected['question'], waiting['question'])
        checkpoint = create_backup(self.store.path)
        restore_backup(checkpoint['path'], self.root / 'comparison-reply')
        copy = Store(self.root / 'comparison-reply' / 'assistant.sqlite3')
        reply(copy, '第二個。')
        content = json.dumps({names[0]: 'A-2', names[1]: 'B-8'}, ensure_ascii=False)
        plan = ScriptedEngine(action('write_artifact', filename='櫃號.json', content=content),
                              action('deliver', filenames=['櫃號.json'], report='已依[補充#2]核對並交付。'))
        final = autonomy.run_goal(copy, self.sid, gid, plan)
        self.assertEqual(final['status'], 'report_ready')
        payload = json.loads(plan.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        self.assertEqual([(r['option'], r['value']) for r in payload['resolved_current_comparison']['rows']],
                         [(names[0], 'A-2'), (names[1], 'B-8')])
        self.assertEqual(payload['resolved_current_comparison']['rows'][0]['resolution']['citation'], '[補充#2]')
        self.assertEqual((artifacts.directory(copy, gid) / '櫃號.json').read_bytes(), content.encode())
        validate_database(copy.path)
        with copy.connect() as db:
            marker = '$.' + goal_comparison_current.CHOICE_MARK
            db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?) '
                       'WHERE goal_id=? AND sequence=2', (marker, 'incorrect', gid))
        with self.assertRaisesRegex(ValueError, '提問與已核對選項不符'):
            validate_database(copy.path)

    def test_current_comparison_object_exports_selected_value_and_exact_json_bytes(self):
        cases = (
            ('北側霧燈箱', '南側霧燈箱', '封條號', '0082', '0090', '0101', '0107'),
            ('檔案推車', '樣品推車', '停放點', '楓橋區', '藍河區', '銀河區', '白河區'),
        )
        for first, second, field, old, offered, selected, retained in cases:
            with self.subTest(field=field):
                sid = self.store.new_session()
                table = f'| 方案 | {field} |\n| --- | --- |\n| {first} | {offered} |\n| {second} | {retained} |'
                original = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                self.store.add_message(sid, 'user', f'正式確認「{first}」的「{field}」為{old}。'
                                       f'正式確認「{second}」的「{field}」為{retained}。'
                                       f'正式確認「{first}」的「{field}」為{selected}。')
                objective = (f'沿用回答 #{original["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             '交付現行結果。缺的只問缺項。輸出 JSON 物件，鍵為方案名稱，值為現行欄值。交付「核對.json」。')
                gid = autonomy.create_goal(self.store, sid, objective, from_chat=True, file_delivery=True)
                waiting = autonomy.run_goal(self.store, sid, gid, ScriptedEngine(), max_steps=1)
                self.assertEqual(waiting['status'], 'needs_input')
                view = goal_replies.snapshot(self.store, sid, gid)
                goal_replies.save(self.store, sid, gid, '第二個。', expected_fingerprint=view['fingerprint'])
                wrong = json.dumps({first: old, second: retained}, ensure_ascii=False)
                engine = ScriptedEngine(action('write_artifact', filename='核對.json', content=wrong),
                                        action('deliver', filenames=['核對.json'], report='已交付。'))
                content = json.dumps({first: selected, second: retained}, ensure_ascii=False, indent=2) + '\n'
                working_store = self.store
                if selected == '0101':
                    partial = autonomy.run_goal(self.store, sid, gid, engine, max_steps=1)
                    self.assertEqual(partial['steps'][-1]['action']['tool'], 'write_artifact')
                    physical = artifacts.directory(self.store, gid) / '核對.json'
                    self.assertEqual(json.loads(physical.read_bytes()), {first: selected, second: retained})
                    physical.write_text(wrong, encoding='utf-8')
                    failed = autonomy.run_goal(self.store, sid, gid, engine, max_steps=1)
                    self.assertNotEqual(failed['status'], 'report_ready')
                    self.assertEqual(failed['steps'][-1]['observation']['failed_action']['tool'], 'deliver')
                    self.assertEqual(physical.read_bytes(), wrong.encode('utf-8'))
                    checkpoint = create_backup(self.store.path)
                    folder = self.root / 'checked-export'
                    restore_backup(checkpoint['path'], folder)
                    working_store = Store(folder / 'assistant.sqlite3')
                result = autonomy.run_goal(working_store, sid, gid, engine)
                self.assertEqual(result['status'], 'report_ready')
                self.assertEqual((artifacts.directory(working_store, gid) / '核對.json').read_bytes(), content.encode('utf-8'))
                self.assertEqual(len(engine.prompts), 0)
                exported = [step for step in result['steps'] if goal_comparison_current.EXPORT_MARK in step['observation']]
                self.assertEqual([step['action']['tool'] for step in exported], ['write_artifact', 'deliver'])
                validate_database(working_store.path)
                if working_store is not self.store:
                    with working_store.connect() as db:
                        marker = '$.' + goal_comparison_current.EXPORT_MARK
                        db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?) '
                                   'WHERE goal_id=? AND sequence=?', (marker, 'incorrect', gid, exported[-1]['sequence']))
                    with self.assertRaisesRegex(ValueError, 'JSON 與已核對的現行欄值'):
                        validate_database(working_store.path)

    def test_current_comparison_recovers_independent_formal_clauses_in_mixed_messages(self):
        cases = (
            ('排練櫃', '調音櫃', '交接碼', 'X-08', 'Y-19'),
            ('冬季標本箱', '夏季標本箱', '架位碼', 'Z-03', 'Z-81'),
        )
        checked = []
        exported = []
        for first, second, field, left, right in cases:
            with self.subTest(field=field):
                sid = self.store.new_session()
                a, b = (f'「{name}」的「{field}」' for name in (first, second))
                table = f'| 方案 | {field} |\n| --- | --- |\n| {first} | A-1 |\n| {second} | B-1 |'
                initial = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                objective = (f'沿用回答 #{initial["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             '交付現行結果，缺的只問缺項。')
                update = f'正式確認{a}為{left}'
                left_id = self.store.add_message(sid, 'user', f'{update}，另外正式撤回{b}，等確認後再執行。')
                update_right = f'另外，正式確認{b}為{right}'
                right_id = self.store.add_message(sid, 'user', f'這只是提案。正式確認{a}為舊提案。{update_right}。')
                self.store.add_message(sid, 'user', f'如果值班人同意，另外正式確認{a}為未核准。')
                self.store.add_message(sid, 'user', f'請原樣抄錄「另外正式確認{b}為摘錄值」。')
                self.store.add_message(sid, 'user', f'以下都只是提案。正式確認{a}為擬議值。另行正式確認{b}為擬議值。')
                self.store.add_message(sid, 'user', f'正式確認{a}為前案，另外正式確認{b}為後案，以上兩項都等放行。')
                self.store.add_message(sid, 'user', f'倘若重排，另外正式確認{a}為第一試案，另外正式確認{b}為第二試案。')
                gid = autonomy.create_goal(self.store, sid, objective, from_chat=True)
                result = autonomy.get_goal(self.store, sid, gid)['conversation_context'][goal_comparison_current.KEY]
                self.assertEqual([row['value'] for row in result['rows']], [left, right])
                self.assertEqual([(row['source']['message_id'], row['source']['quote']) for row in result['rows']],
                                 [(left_id, update), (right_id, update_right)])
                checked.append((sid, gid, result))

                capture = goal_comparison_current.capture
                with patch.object(goal_comparison_current, 'capture', side_effect=lambda *a, **kw: capture(
                        *a, version=kw.get('version', 2))):
                    older = autonomy.create_goal(self.store, sid, objective, from_chat=True)
                historical = autonomy.get_goal(self.store, sid, older)['conversation_context'][goal_comparison_current.KEY]
                self.assertEqual(historical['version'], 2)
                checked.append((sid, older, historical))
                if field == '架位碼':
                    self.store.add_message(sid, 'user', f'正式確認{b}為{right}，另外正式確認{b}為隔離架。')
                    request = objective + '輸出 JSON 物件，鍵為方案名稱，值為現行欄值。請交付「標本架位.json」。'
                    export_id = autonomy.create_goal(self.store, sid, request, from_chat=True, file_delivery=True)
                    engine = ScriptedEngine()
                    waiting = autonomy.run_goal(self.store, sid, export_id, engine)
                    self.assertEqual(waiting['status'], 'needs_input')
                    self.assertIn(left, waiting['steps'][-1]['action']['args']['partial_result'])
                    view = goal_replies.snapshot(self.store, sid, export_id)
                    goal_replies.save(self.store, sid, export_id, '第一個', expected_fingerprint=view['fingerprint'])
                    final = autonomy.run_goal(self.store, sid, export_id, engine)
                    self.assertEqual(final['status'], 'report_ready')
                    self.assertEqual(len(engine.prompts), 0)
                    expected = (json.dumps({first: left, second: right}, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
                    self.assertEqual((artifacts.directory(self.store, export_id) / '標本架位.json').read_bytes(), expected)
                    exported.append((sid, export_id, expected))

        saved = create_backup(self.store.path)
        folder = self.root / 'mixed-formal-comparison'
        restore_backup(saved['path'], folder)
        restored = Store(folder / 'assistant.sqlite3')
        for sid, gid, expected in checked:
            self.assertEqual(autonomy.get_goal(restored, sid, gid)['conversation_context'][goal_comparison_current.KEY], expected)
        for sid, gid, expected in exported:
            artifacts.rebuild(restored, sid, gid)
            self.assertEqual((artifacts.directory(restored, gid) / '標本架位.json').read_bytes(), expected)

    def test_settled_comparison_exports_and_blocks_stale_file_after_scoped_guidance(self):
        sid = self.store.new_session()
        field = '巡檢序號'
        initial = Assistant(self.store, ScriptedEngine(
            '| 方案 | 巡檢序號 |\n| --- | --- |\n| 茶園東閘 | 007 |\n| 茶園西閘 | 019 |')).ask(
                sid, '請比較「茶園東閘」和「茶園西閘」的巡檢序號。')
        objective = (f'沿用回答 #{initial["id"]} 的比較表。只整理「茶園東閘」和「茶園西閘」的{field}。'
                     '交付現行結果。輸出 JSON 物件，鍵為方案名稱，值為現行欄值。請交付「巡檢.json」。')
        gid = autonomy.create_goal(self.store, sid, objective, from_chat=True, file_delivery=True)
        before = json.dumps({'茶園東閘': '007', '茶園西閘': '019'}, ensure_ascii=False, indent=2) + '\n'
        correct = ScriptedEngine(action('write_artifact', filename='巡檢.json', content=before))
        draft = autonomy.run_goal(self.store, sid, gid, correct, max_steps=1)
        self.assertEqual(draft['steps'][-1]['action']['tool'], 'write_artifact')

        def guidance(db_store, text):
            view = goal_guidance.snapshot(db_store, sid, gid)
            goal_guidance.save(db_store, sid, gid, text, expected_fingerprint=view['fingerprint'])

        guidance(self.store, '正式更正「茶園東閘」的「巡檢序號」為044。')
        stale = ScriptedEngine(action('deliver', filenames=['巡檢.json'], report='交付舊檔。'))
        paused = autonomy.run_goal(self.store, sid, gid, stale, max_steps=1)
        self.assertEqual(paused['status'], 'paused')
        self.assertIn('新檔名', paused['notice'])
        self.assertEqual(len(correct.prompts) + len(stale.prompts), 0)
        self.assertEqual((artifacts.directory(self.store, gid) / '巡檢.json').read_bytes(), before.encode('utf-8'))

        checkpoint = create_backup(self.store.path)
        folder = self.root / 'guided-export'
        restore_backup(checkpoint['path'], folder)
        copy = Store(folder / 'assistant.sqlite3')
        guidance(copy, '定稿檔名為「巡檢修訂.json」。')
        planned = ScriptedEngine()
        final = autonomy.run_goal(copy, sid, gid, planned)
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(len(planned.prompts), 0)
        self.assertEqual([item['name'] for item in final['steps'][-1]['observation']['artifacts']], ['巡檢修訂.json'])
        after = json.dumps({'茶園東閘': '044', '茶園西閘': '019'}, ensure_ascii=False, indent=2) + '\n'
        artifacts.rebuild(copy, sid, gid)
        path = artifacts.directory(copy, gid)
        self.assertEqual((path / '巡檢.json').read_bytes(), before.encode('utf-8'))
        self.assertEqual((path / '巡檢修訂.json').read_bytes(), after.encode('utf-8'))
        validate_database(copy.path)

    def test_compound_comparison_correction_uses_the_requested_revision_filename(self):
        cases = (
            ('北側消毒器', '南側消毒器', '標籤碼', '004', '031', '010', '標籤修訂.json', '。', False),
            ('二樓試聽室', '三樓試聽室', '開放時段', '09:00', '10:30', '11:00', '時段修訂.json', '，', True),
        )
        for first, second, field, old, change, retained, new_name, delimiter, filename_first in cases:
            with self.subTest(field=field):
                sid = self.store.new_session()
                table = f'| 方案 | {field} |\n| --- | --- |\n| {first} | {old} |\n| {second} | {retained} |'
                initial = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                objective = (f'沿用回答 #{initial["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             '交付現行結果。輸出 JSON 物件，鍵為方案名稱，值為現行欄值。請交付「核對.json」。')
                gid = autonomy.create_goal(self.store, sid, objective, from_chat=True, file_delivery=True)
                draft = autonomy.run_goal(self.store, sid, gid, ScriptedEngine(), max_steps=1)
                self.assertEqual(draft['steps'][-1]['action']['tool'], 'write_artifact')
                proposed = [f'正式更正「{first}」的「{field}」為{change}', f'定稿檔名為「{new_name}」']
                edit = delimiter.join(reversed(proposed) if filename_first else proposed) + '。'
                ambiguous = edit + '定稿檔名為「另一個.json」。'
                pinned = draft['conversation_context'][goal_comparison_current.KEY]
                self.assertIsNone(goal_comparison_current.export_file(objective, pinned, [
                    {'content': ambiguous, 'citation': '[更正#1]', 'notes_start': 0, 'sha256': '0' * 64}]))
                view = goal_guidance.snapshot(self.store, sid, gid)
                goal_guidance.save(self.store, sid, gid, edit, expected_fingerprint=view['fingerprint'])
                checkpoint = create_backup(self.store.path)
                folder = self.root / gid
                restore_backup(checkpoint['path'], folder)
                restored = Store(folder / 'assistant.sqlite3')
                bad = ScriptedEngine(action('deliver', filenames=['核對.json'], report='已交付舊版。'))
                done = autonomy.run_goal(restored, sid, gid, bad)
                self.assertEqual(done['status'], 'report_ready')
                self.assertEqual([row['name'] for row in done['steps'][-1]['observation']['artifacts']], [new_name])
                self.assertEqual(len(bad.prompts), 0)
                artifacts.rebuild(restored, sid, gid)
                files = artifacts.directory(restored, gid)
                self.assertEqual(json.loads((files / '核對.json').read_bytes()), {first: old, second: retained})
                self.assertEqual(json.loads((files / new_name).read_bytes()), {first: change, second: retained})
                validate_database(restored.path)

    def test_withdrawn_current_field_asks_for_only_that_value_and_keeps_the_reply_source(self):
        for first, second, field, old, retained, replacement in (
                ('玻璃標本櫃', '木質標本櫃', '層板代號', 'A05', 'B07', 'A09'),
                ('日班簽到匣', '夜班簽到匣', '封條碼', '004', '009', '007')):
            with self.subTest(field=field):
                sid = self.store.new_session()
                table = f'| 方案 | {field} |\n| --- | --- |\n| {first} | {old} |\n| {second} | {retained} |'
                prior = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                self.store.add_message(sid, 'user', f'撤回「{first}」的「{field}」的正式確認。')
                objective = (f'沿用回答 #{prior["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             '交付現行結果。缺的只問缺項。輸出 CSV，欄序為「方案名稱」、「來源」、「現行欄值」。'
                             '請交付「現行.csv」。')
                gid = autonomy.create_goal(self.store, sid, objective, from_chat=True, file_delivery=True)
                stale = ScriptedEngine(action('write_artifact', filename='現行.csv', content=table))
                waiting = autonomy.run_goal(self.store, sid, gid, stale, max_steps=1)
                self.assertEqual(waiting['status'], 'needs_input')
                self.assertEqual(len(stale.prompts), 0)
                self.assertEqual(waiting['conversation_context'][goal_comparison_current.KEY]['rows'][0]['status'], 'withdrawn')
                prompt = waiting['steps'][-1]['action']['args']
                self.assertIn(f'「{first}」的「{field}」', prompt['question'])
                self.assertNotIn(second, prompt['question'])
                self.assertIn(retained, prompt['partial_result'])
                with self.store.connect() as db:
                    self.assertFalse(artifacts.inventory(db, gid))

                def reply(store, answer):
                    view = goal_replies.snapshot(store, sid, gid)
                    goal_replies.save(store, sid, gid, answer, expected_fingerprint=view['fingerprint'])

                reply(self.store, f'可能改成{replacement}。')
                still_waiting = autonomy.run_goal(self.store, sid, gid, ScriptedEngine(), max_steps=1)
                self.assertEqual(still_waiting['status'], 'needs_input')
                self.assertEqual(still_waiting['steps'][-1]['action']['args'], prompt)
                checkpoint = create_backup(self.store.path)
                folder = self.root / gid
                restore_backup(checkpoint['path'], folder)
                restored = Store(folder / 'assistant.sqlite3')
                reply(restored, f'已確認為「{replacement}」。')
                done = autonomy.run_goal(restored, sid, gid, ScriptedEngine())
                self.assertEqual(done['status'], 'report_ready')
                last_ask = still_waiting['steps'][-1]['sequence']
                expected = (['方案名稱', '來源', '現行欄值'], [[first, f'[補充#{last_ask}]', replacement],
                                                              [second, f'回答 #{prior["id"]}', retained]])
                path = artifacts.directory(restored, gid) / '現行.csv'
                saved = path.read_bytes()
                self.assertEqual(parse_csv(saved.decode('utf-8')), expected)
                validate_database(restored.path)
                checkpoint = create_backup(restored.path)
                completed = self.root / (gid + '-completed')
                restore_backup(checkpoint['path'], completed)
                reopened = Store(completed / 'assistant.sqlite3')
                artifacts.rebuild(reopened, sid, gid)
                self.assertEqual((artifacts.directory(reopened, gid) / '現行.csv').read_bytes(), saved)

    def test_written_comparison_waits_for_a_new_confirmation_after_withdrawal(self):
        cases = (
            ('海報樣品架', '傳單樣品架', '層號', '007', '009', '007', 'csv',
             '輸出 CSV，欄序為「方案名稱」、「現行欄值」、「來源」。'),
            ('甲棚收音室', '乙棚收音室', '開放時段', '08:10', '11:00', '08:45', 'json',
             '輸出 JSON 物件，鍵為方案名稱，值為現行欄值。'),
        )
        for first, second, field, old, retained, confirmed, kind, layout in cases:
            with self.subTest(kind=kind):
                sid = self.store.new_session()
                table = f'| 方案 | {field} |\n| --- | --- |\n| {first} | {old} |\n| {second} | {retained} |'
                prior = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                name, revised = f'核對.{kind}', f'修訂.{kind}'
                objective = (f'沿用回答 #{prior["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             f'交付現行結果。缺的只問缺項。{layout}請交付「{name}」。')
                gid = autonomy.create_goal(self.store, sid, objective, from_chat=True, file_delivery=True)
                drafted = autonomy.run_goal(self.store, sid, gid, ScriptedEngine(), max_steps=1)
                self.assertEqual(drafted['steps'][-1]['action']['tool'], 'write_artifact')
                before = (artifacts.directory(self.store, gid) / name).read_bytes()

                def guide(store, text):
                    view = goal_guidance.snapshot(store, sid, gid)
                    goal_guidance.save(store, sid, gid, text, expected_fingerprint=view['fingerprint'])

                withdrawal = f'正式撤回「{first}」的「{field}」'
                guide(self.store, withdrawal + (f'，定稿檔名為「{revised}」。' if kind == 'json' else '。'))
                stale = ScriptedEngine(action('deliver', filenames=[name], report='已交付原先的檔案。'))
                waiting = autonomy.run_goal(self.store, sid, gid, stale, max_steps=1)
                self.assertEqual(waiting['status'], 'needs_input')
                self.assertEqual(len(stale.prompts), 0)
                ask = waiting['steps'][-1]
                self.assertIn(f'「{first}」的「{field}」', ask['action']['args']['question'])
                self.assertNotIn(second, ask['action']['args']['question'])
                self.assertIn(retained, ask['action']['args']['partial_result'])

                checkpoint = create_backup(self.store.path)
                folder = self.root / gid
                restore_backup(checkpoint['path'], folder)
                restored = Store(folder / 'assistant.sqlite3')
                view = goal_replies.snapshot(restored, sid, gid)
                if kind == 'json':
                    goal_replies.save(restored, sid, gid, f'如果核准再用「{confirmed}」。',
                                      expected_fingerprint=view['fingerprint'])
                    another = autonomy.run_goal(restored, sid, gid, ScriptedEngine(), max_steps=1)
                    self.assertEqual(another['status'], 'needs_input')
                    self.assertEqual(another['steps'][-1]['action'], ask['action'])
                    view = goal_replies.snapshot(restored, sid, gid)
                goal_replies.save(restored, sid, gid, f'已確認為「{confirmed}」。', expected_fingerprint=view['fingerprint'])
                if kind == 'csv':
                    paused = autonomy.run_goal(restored, sid, gid, ScriptedEngine(), max_steps=1)
                    self.assertEqual(paused['status'], 'paused')
                    self.assertIn('新檔名', paused['notice'])
                    guide(restored, f'定稿檔名為「{revised}」。')
                done = autonomy.run_goal(restored, sid, gid, ScriptedEngine())
                self.assertEqual(done['status'], 'report_ready')
                self.assertEqual([row['name'] for row in done['steps'][-1]['observation']['artifacts']], [revised])
                artifacts.rebuild(restored, sid, gid)
                files = artifacts.directory(restored, gid)
                self.assertEqual((files / name).read_bytes(), before)
                output = (files / revised).read_bytes()
                if kind == 'csv':
                    self.assertEqual(parse_csv(output.decode('utf-8')), (['方案名稱', '現行欄值', '來源'],
                        [[first, confirmed, f'[補充#{ask["sequence"]}]'], [second, retained, f'回答 #{prior["id"]}']]))
                else:
                    self.assertEqual(json.loads(output), {first: confirmed, second: retained})
                archive = create_backup(restored.path)
                completed = self.root / (gid + '-completed')
                restore_backup(archive['path'], completed)
                reopened = Store(completed / 'assistant.sqlite3')
                artifacts.rebuild(reopened, sid, gid)
                self.assertEqual((artifacts.directory(reopened, gid) / revised).read_bytes(), output)
                with reopened.connect() as db:
                    db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?) '
                               'WHERE goal_id=? AND sequence=?',
                               ('$.' + goal_comparison_current.EXPORT_ASK_MARK, 'forged', gid, ask['sequence']))
                with self.assertRaisesRegex(ValueError, '撤回比較欄位的提問'):
                    validate_database(reopened.path)

    def test_other_guidance_does_not_restore_a_withdrawn_field_in_a_written_comparison(self):
        for first, second, field, original, retained, note, is_proposal in (
                ('甲班工具盒', '乙班工具盒', '點收碼', '007', '013', '提案：點收碼改用新的編法，尚待確認。', True),
                ('一樓借書櫃', '二樓借書櫃', '櫃門號', 'E09', 'E14', '來源欄先留待確認，請依值班名冊改寫。', False)):
            with self.subTest(is_proposal=is_proposal):
                sid = self.store.new_session()
                table = f'| 方案 | {field} |\n| --- | --- |\n| {first} | {original} |\n| {second} | {retained} |'
                prior = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                objective = (f'沿用回答 #{prior["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             '交付現行結果。缺的只問缺項。輸出 CSV，欄序為「方案名稱」、「現行欄值」、「來源」。'
                             '請交付「核對.csv」。')
                gid = autonomy.create_goal(self.store, sid, objective, from_chat=True, file_delivery=True)
                draft = autonomy.run_goal(self.store, sid, gid, ScriptedEngine(), max_steps=1)
                self.assertEqual(draft['steps'][-1]['action']['tool'], 'write_artifact')

                def guide(store, text):
                    view = goal_guidance.snapshot(store, sid, gid)
                    goal_guidance.save(store, sid, gid, text, expected_fingerprint=view['fingerprint'])

                withdrawal = f'正式撤回「{first}」的「{field}」' + ('。' if is_proposal else '，定稿檔名為「修訂.csv」。')
                for text in ((withdrawal, note) if is_proposal else (note, withdrawal)):
                    guide(self.store, text)
                stale = ScriptedEngine(action('deliver', filenames=['核對.csv'], report='沿用舊檔。'))
                result = autonomy.run_goal(self.store, sid, gid, stale, max_steps=1)
                self.assertEqual(result['status'], 'needs_input' if is_proposal else 'paused')
                self.assertFalse(stale.prompts)
                before = (artifacts.directory(self.store, gid) / '核對.csv').read_bytes()
                backup = create_backup(self.store.path)
                folder = self.root / gid
                restore_backup(backup['path'], folder)
                restored = Store(folder / 'assistant.sqlite3')
                if not is_proposal:
                    self.assertIn('[更正#1]', result['notice'])
                    self.assertEqual(result['steps'], draft['steps'])
                    again = autonomy.run_goal(restored, sid, gid, stale)
                    self.assertEqual(again['notice'], result['notice'])
                    self.assertFalse(stale.prompts)
                    guide(restored, '撤回補充 [更正#1]。')
                    result = autonomy.run_goal(restored, sid, gid, ScriptedEngine(), max_steps=1)
                    self.assertEqual(result['status'], 'needs_input')
                ask = result['steps'][-1]
                self.assertIn(first, ask['action']['args']['question'])
                self.assertIn(retained, ask['action']['args']['partial_result'])
                view = goal_replies.snapshot(restored, sid, gid)
                goal_replies.save(restored, sid, gid, '已確認為「021」。', expected_fingerprint=view['fingerprint'])
                if is_proposal:
                    guide(restored, '定稿檔名為「修訂.csv」。')
                done = autonomy.run_goal(restored, sid, gid, ScriptedEngine())
                self.assertEqual(done['status'], 'report_ready')
                artifacts.rebuild(restored, sid, gid)
                files = artifacts.directory(restored, gid)
                self.assertEqual((files / '核對.csv').read_bytes(), before)
                checked = parse_csv((files / '修訂.csv').read_text(encoding='utf-8'))
                self.assertEqual(checked, (['方案名稱', '現行欄值', '來源'],
                    [[first, '021', f'[補充#{ask["sequence"]}]'], [second, retained, f'回答 #{prior["id"]}']]))
                validate_database(restored.path)

    def test_verified_comparison_csv_preserves_literal_cells_and_explicit_column_order(self):
        cases = (
            (('北場樣品盒', '南場樣品盒'), '識別碼', ('007', '箱A, "備用"'), ('方案名稱', '現行欄值')),
            (('樂譜備份架', '節目冊備份架'), '箱標', ('06', 'A, "另存"'), ('現行欄值', '方案名稱')),
        )
        for names, field, values, columns in cases:
            with self.subTest(field=field):
                sid = self.store.new_session()
                first, second = names
                table = (f'| 方案 | {field} |\n| --- | --- |\n| {first} | {values[0]} |\n'
                         f'| {second} | {values[1]} |')
                prior = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                layout = '、'.join(f'「{column}」' for column in columns)
                goal_text = (f'沿用回答 #{prior["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             f'交付現行結果。輸出 CSV，欄序為{layout}。請交付「核對.csv」。')
                gid = autonomy.create_goal(self.store, sid, goal_text, from_chat=True, file_delivery=True)
                wrong = ScriptedEngine(action('write_artifact', filename='核對.csv',
                                              content=f'方案名稱,現行欄值\n{first},7\n{second},未核對\n'),
                                       action('deliver', filenames=['核對.csv'], report='已交付。'))
                draft = autonomy.run_goal(self.store, sid, gid, wrong, max_steps=1)
                self.assertEqual(draft['steps'][-1]['action']['tool'], 'write_artifact')
                expected = [list(columns)]
                for name, value in zip(names, values, strict=True):
                    entries = dict(zip(('方案名稱', '現行欄值'), (name, value), strict=True))
                    expected.append([entries[column] for column in columns])
                file = artifacts.directory(self.store, gid) / '核對.csv'
                original = file.read_bytes()
                self.assertEqual(parse_csv(original.decode('utf-8')), (expected[0], expected[1:]))
                requested_file = '核對.csv'
                if columns[0] == '現行欄值':
                    requested_file = '修訂.csv'
                    view = goal_guidance.snapshot(self.store, sid, gid)
                    goal_guidance.save(self.store, sid, gid,
                        f'正式更正「{first}」的「{field}」為064，定稿檔名為「{requested_file}」。',
                        expected_fingerprint=view['fingerprint'])
                    expected[1][0] = '064'
                outcome = autonomy.run_goal(self.store, sid, gid, wrong)
                self.assertEqual(outcome['status'], 'report_ready')
                receipt = outcome['steps'][-1]['observation']
                self.assertIn(goal_comparison_current.CSV_EXPORT_MARK, receipt)
                self.assertEqual([row['name'] for row in receipt['artifacts']], [requested_file])
                self.assertEqual(file.read_bytes(), original)
                final = (file.parent / requested_file).read_bytes()
                self.assertEqual(parse_csv(final.decode('utf-8')), (expected[0], expected[1:]))
                self.assertEqual(len(wrong.prompts), 0)
                checkpoint = create_backup(self.store.path)
                folder = self.root / gid
                restore_backup(checkpoint['path'], folder)
                restored = Store(folder / 'assistant.sqlite3')
                artifacts.rebuild(restored, sid, gid)
                self.assertEqual((artifacts.directory(restored, gid) / requested_file).read_bytes(), final)
                if requested_file != '核對.csv':
                    with restored.connect() as db:
                        marker = '$.' + goal_comparison_current.CSV_EXPORT_MARK
                        db.execute('UPDATE autonomous_steps SET observation_json=json_set(observation_json,?,?) '
                                   'WHERE goal_id=? AND sequence=?', (marker, 'incorrect', gid, outcome['steps'][-1]['sequence']))
                    with self.assertRaisesRegex(ValueError, '比較 CSV 與已核對的現行欄值'):
                        validate_database(restored.path)

    def test_verified_csv_attributes_equal_values_to_each_rows_actual_source(self):
        cases = (
            ('冷藏試劑架', '室溫試劑架', '位置碼', ('來源', '方案名稱', '現行欄值'), True),
            ('南站票袋', '北站票袋', '封條代號', ('現行欄值', '來源', '方案名稱'), False),
        )
        for first, second, field, columns, choose in cases:
            with self.subTest(field=field):
                sid = self.store.new_session()
                table = f'| 方案 | {field} |\n| --- | --- |\n| {first} | 06 |\n| {second} | 07 |'
                prior = Assistant(self.store, ScriptedEngine(table)).ask(sid, f'請比較「{first}」和「{second}」的{field}。')
                statement = f'正式確認「{first}」的「{field}」為07。'
                if choose:
                    statement = f'正式確認「{first}」的「{field}」為06。' + statement
                source = self.store.add_message(sid, 'user', statement)
                layout = '、'.join(f'「{column}」' for column in columns)
                objective = (f'沿用回答 #{prior["id"]} 的比較表。只整理「{first}」和「{second}」的{field}。'
                             f'交付現行結果。缺的只問缺項。輸出 CSV，欄序為{layout}。請交付「來源.csv」。')
                gid = autonomy.create_goal(self.store, sid, objective, from_chat=True, file_delivery=True)
                if choose:
                    waiting = autonomy.run_goal(self.store, sid, gid, ScriptedEngine())
                    self.assertEqual(waiting['status'], 'needs_input')
                    view = goal_replies.snapshot(self.store, sid, gid)
                    goal_replies.save(self.store, sid, gid, '第二個', expected_fingerprint=view['fingerprint'])
                bad = ScriptedEngine(action('write_artifact', filename='來源.csv',
                    content=f'方案名稱,現行欄值,來源\n{first},07,回答 #{prior["id"]}\n{second},07,回答 #{prior["id"]}\n'))
                draft = autonomy.run_goal(self.store, sid, gid, bad, max_steps=1)
                path = artifacts.directory(self.store, gid)
                before = (path / '來源.csv').read_bytes()
                self.assertEqual(draft['steps'][-1]['action']['tool'], 'write_artifact')

                def expected(left_source, right_source):
                    rows = []
                    for name, citation in ((first, left_source), (second, right_source)):
                        cells = {'方案名稱': name, '現行欄值': '07', '來源': citation}
                        rows.append([cells[column] for column in columns])
                    return list(columns), rows

                originally = '[補充#1]' if choose else f'使用者訊息 #{source}'
                unchanged = f'回答 #{prior["id"]}'
                self.assertEqual(parse_csv(before.decode('utf-8')), expected(originally, unchanged))
                self.assertEqual(len(bad.prompts), 0)

                def add_guidance(text):
                    view = goal_guidance.snapshot(self.store, sid, gid)
                    goal_guidance.save(self.store, sid, gid, text, expected_fingerprint=view['fingerprint'])

                correction = f'正式更正「{first}」的「{field}」為07。'
                rename = '定稿檔名為「新來源.csv」。'
                if choose:
                    self.assertEqual(draft['steps'][-1]['observation']['reply_citations'][0]['citation'], originally)
                    add_guidance(correction)
                    paused = autonomy.run_goal(self.store, sid, gid, ScriptedEngine())
                    self.assertEqual(paused['status'], 'paused')
                    self.assertIn('新檔名', paused['notice'])
                    add_guidance(rename)
                else:
                    add_guidance(correction + rename)
                final = autonomy.run_goal(self.store, sid, gid, ScriptedEngine())
                self.assertEqual(final['status'], 'report_ready')
                content = (path / '新來源.csv').read_bytes()
                self.assertEqual(parse_csv(content.decode('utf-8')), expected('[更正#1]', unchanged))
                self.assertEqual((path / '來源.csv').read_bytes(), before)
                self.assertEqual(final['steps'][-2]['observation']['guidance_citations'][0]['citation'], '[更正#1]')

                checkpoint = create_backup(self.store.path)
                folder = self.root / gid
                restore_backup(checkpoint['path'], folder)
                restored = Store(folder / 'assistant.sqlite3')
                artifacts.rebuild(restored, sid, gid)
                self.assertEqual((artifacts.directory(restored, gid) / '來源.csv').read_bytes(), before)
                self.assertEqual((artifacts.directory(restored, gid) / '新來源.csv').read_bytes(), content)

    def test_named_work_dimension_filters_live_fields_before_delivery(self):
        works = ('西側櫃台清點', '東側櫃台清點')
        parents = [(work, autonomy.create_goal(self.store, self.sid, work)) for work in works]
        for _, gid in parents:
            for label, value in (('班別', '午後班'), ('備品櫃', '桃磚櫃')):
                autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(action('ask', question=f'請提供{label}。')))
                view = goal_replies.snapshot(self.store, self.sid, gid)
                goal_replies.save(self.store, self.sid, gid, value, expected_fingerprint=view['fingerprint'])
        parts = '、'.join(f'「{work}」的「{field}」' for work in works for field in ('班別', '備品櫃'))
        reply = Assistant(self.store, ScriptedEngine('四項工作欄位已查到。')).ask(
            self.sid, f'比較{parts}最後已確認的欄值。每件一行。')
        objective = f'沿用最後一次比較結果，只整理「{works[0]}」與「{works[1]}」的備品櫃。'
        gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True)
        source = autonomy.get_goal(self.store, self.sid, gid)['conversation_context']
        self.assertEqual(source[goal_comparison_handoff.BASIS]['version'], 4)
        self.assertEqual(source[goal_comparison_handoff.BASIS]['indices'], [1, 3])
        self.assertEqual(source[goal_comparison_handoff.REFERENCE]['answer_id'], reply['id'])
        engine = ScriptedEngine(action('finish', report='兩件的備品櫃都是桃磚櫃。'))
        final = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=1)
        model_data = json.loads(engine.prompts[0].rsplit('\n目標與已觀察資料：\n', 1)[1])
        self.assertEqual([(row['work'], row['field'], row['value']) for row in model_data['verified_work_fields']],
                         [(work, '備品櫃', '桃磚櫃') for work in works])
        saved = create_backup(self.store.path)
        restore_backup(saved['path'], self.root / 'dimensions-work')
        copy = Store(self.root / 'dimensions-work' / 'assistant.sqlite3')
        self.assertEqual(autonomy.get_goal(copy, self.sid, gid), final)

    def test_comparison_checks_current_sources_and_historical_file_bytes(self):
        gid = autonomy.create_goal(self.store, self.sid, self.objective, from_chat=True, file_delivery=True)
        original_answer = self.store.answer_context(self.answer['id'])
        other_before = autonomy.get_goal(self.store, self.sid, self.parents[0])
        wrong = ScriptedEngine(action('write_artifact', filename='wrong.json', content=self.rows('別架')))
        state = autonomy.run_goal(self.store, self.sid, gid, wrong, max_steps=1)
        self.assertFalse(state['artifacts'])
        self.assertIn('現行欄值不一致', state['steps'][-1]['observation']['error'])

        def change_during_delivery():
            parent = self.parents[1]
            view = goal_guidance.snapshot(self.store, self.sid, parent)
            goal_guidance.save(self.store, self.sid, parent, '驗收台正式改為銀枝桌。',
                               expected_fingerprint=view['fingerprint'])
            return action('deliver', filenames=['handoff.json'], report='已交付。')

        initial = ScriptedEngine(action('write_artifact', filename='handoff.json', content=self.rows()),
                                 change_during_delivery)
        state = autonomy.run_goal(self.store, self.sid, gid, initial, max_steps=2)
        self.assertEqual(state['status'], 'paused')
        self.assertIn('剛變更', state['steps'][-1]['observation']['error'])
        old_bytes = (artifacts.directory(self.store, gid) / 'handoff.json').read_bytes()
        self.assertEqual(old_bytes, self.rows().encode('utf-8'))

        retry = ScriptedEngine(action('deliver', filenames=['handoff.json'], report='已交付。'),
                               action('write_artifact', filename='handoff-v2.json', content=self.rows('銀枝桌', '更正')),
                               action('deliver', filenames=['handoff-v2.json'], report='已交付新版。'))
        final = autonomy.run_goal(self.store, self.sid, gid, retry, max_steps=3)
        self.assertEqual(final['status'], 'report_ready')
        self.assertIn('重新建立', final['steps'][-3]['observation']['error'])
        receipts = [item['observation'][goal_comparison_handoff.RECEIPT] for item in final['steps']
                    if goal_comparison_handoff.RECEIPT in item['observation']]
        self.assertEqual([item['rows'][1]['value'] for item in receipts], ['榆光台', '銀枝桌', '銀枝桌'])
        self.assertEqual(receipts[0]['rows'][0], receipts[-1]['rows'][0])
        checkpoint = create_backup(self.store.path)
        restore_backup(checkpoint['path'], self.root / 'restored')
        received = Store(self.root / 'restored' / 'assistant.sqlite3')
        self.assertEqual(received.answer_context(self.answer['id']), original_answer)
        self.assertEqual(autonomy.get_goal(received, self.sid, self.parents[0]), other_before)
        self.assertEqual(autonomy.get_goal(received, self.sid, gid)['steps'], final['steps'])
        artifacts.rebuild(received, self.sid, gid)
        folder = artifacts.directory(received, gid)
        self.assertEqual((folder / 'handoff.json').read_bytes(), old_bytes)
        self.assertEqual((folder / 'handoff-v2.json').read_bytes(), self.rows('銀枝桌', '更正').encode('utf-8'))

        with received.connect() as db:
            row, = db.execute('SELECT observation_json FROM autonomous_steps WHERE goal_id=? AND sequence=2',
                              (gid,)).fetchone()
            modified = json.loads(row)
            modified[goal_comparison_handoff.RECEIPT]['rows'][1]['value'] = '混用'
            db.execute('UPDATE autonomous_steps SET observation_json=? WHERE goal_id=? AND sequence=2',
                       (json.dumps(modified, ensure_ascii=False), gid))
        with self.assertRaisesRegex(ValueError, '歷史欄列'):
            validate_database(received.path)

    def test_compound_corrections_keep_other_scopes_and_restore_both_evidence_versions(self):
        first, other = '杏澗 P2 的備品交接', '杏澗 P20 的備品交接'
        names = [first, first, first, other]
        fields = ['北側的承辦代碼', '南側的承辦代碼', '作廢批次代碼', '北側的承辦代碼']
        gids = [autonomy.create_goal(self.store, self.sid, title) for title in (first, other)]
        for owner, field, value in zip([gids[0]] * 3 + [gids[1]], fields, ['N-14', 'S-14', 'X-14', 'R-90'], strict=True):
            autonomy.run_goal(self.store, self.sid, owner, ScriptedEngine(action('ask', question=f'請提供{field}。')))
            view = goal_replies.snapshot(self.store, self.sid, owner)
            goal_replies.save(self.store, self.sid, owner, value, expected_fingerprint=view['fingerprint'])
        pairs = '、'.join(f'「{name}」的「{field}」' for name, field in zip(names, fields, strict=True))
        question = f'比較{pairs}最後已確認的欄值。每件一行。'
        answer = Assistant(self.store, ScriptedEngine('N-14\nS-14\nX-14\nR-90')).ask(self.sid, question)
        saved_chat = self.store.answer_context(answer['id'])
        history = autonomy.create_goal(self.store, self.sid, '沿用剛才的比較表。整理待確認摘要。', from_chat=True)
        gid = autonomy.create_goal(self.store, self.sid, self.objective, from_chat=True, file_delivery=True)

        def note(text):
            view = goal_guidance.snapshot(self.store, self.sid, gids[0])
            goal_guidance.save(self.store, self.sid, gids[0], text, expected_fingerprint=view['fingerprint'])

        note('正式更正：南側的承辦代碼改為 S-18。作廢批次代碼改為 X-18。')
        old_evidence = goal_comparison_handoff.evidence

        def legacy(*args, **kwargs):
            return old_evidence(*args, **kwargs, version=1)

        with patch.object(goal_comparison_handoff, 'evidence', side_effect=legacy):
            old = autonomy.run_goal(self.store, self.sid, history, ScriptedEngine(action('finish', report='三欄待核對。')))
        old_check = old['steps'][0]['observation'][goal_comparison_handoff.RECEIPT]
        self.assertNotIn('version', old_check)
        self.assertEqual([row['status'] for row in old_check['rows']], ['unverified'] * 3 + ['confirmed'])

        wanted = ['N-14', 'S-18', 'X-18', 'R-90']
        current = goal_context(self.store, self.sid, question)['saved_work_fields']
        self.assertEqual([row.get('value') for row in current], wanted)
        self.assertEqual([row['citation'] for row in current], ['[補充#1]', '[更正#1]', '[更正#1]', '[補充#1]'])
        keys = ('工作', '欄位', '範圍', '確認值', '來源種類', '來源編號')
        rows = [dict(zip(keys, (work, field, scope, value, kind, 1), strict=True))
                for work, field, scope, value, kind in zip(
                    names, fields, ['北側', '南側', '', ''], wanted, ['補充', '更正', '更正', '補充'], strict=True)]
        # In the other work the question label is stored as its whole field.
        rows[-1]['範圍'] = current[-1].get('scope', '')
        expected = json.dumps(rows, ensure_ascii=False)
        wrong = expected.replace('N-14', 'S-18')
        stage = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='compare.json', content=wrong),
            action('write_artifact', filename='compare.json', content=expected)), max_steps=2)
        self.assertEqual([step['action']['tool'] for step in stage['steps']], ['invalid', 'write_artifact'])
        new_check = stage['steps'][1]['observation'][goal_comparison_handoff.RECEIPT]
        self.assertEqual(new_check['version'], 2)
        self.assertEqual([row['value'] for row in new_check['rows']], wanted)

        archive = create_backup(self.store.path)
        restore_backup(archive['path'], self.root / 'compound-restored')
        restored = Store(self.root / 'compound-restored' / 'assistant.sqlite3')
        final = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=['compare.json'], report='已核對交付。')))
        self.assertEqual(final['status'], 'report_ready')
        self.assertEqual(autonomy.get_goal(restored, self.sid, history), old)
        self.assertEqual(restored.answer_context(answer['id']), saved_chat)
        artifacts.rebuild(restored, self.sid, gid)
        self.assertEqual((artifacts.directory(restored, gid) / 'compare.json').read_bytes(), expected.encode())
        validate_database(restored.path)

        note('如果調班。北側的承辦代碼正式改為 BAD-1。')
        def query():
            return goal_context(self.store, self.sid, question)['saved_work_fields']

        self.assertEqual([row.get('value') for row in query()], wanted)
        note('北側的承辦代碼正式改為 N-21。北側的承辦代碼正式改為 N-22。'
             '提議：南側的承辦代碼改為 BAD-2。')
        self.assertEqual([row.get('value') for row in query()], [None, 'S-18', 'X-18', 'R-90'])

    def test_named_json_assembled_in_requested_order_and_stale_file_blocked(self):
        keys = ('欄位', '工作', '確認值', '範圍', '來源編號', '來源種類')
        objective = ('沿用剛才的比較表。交付 JSON 陣列，每列只包含' +
                     '、'.join(f'「{key}」' for key in keys) + '。定稿檔名為「接收比較.json」。')
        gid = autonomy.create_goal(self.store, self.sid, objective, from_chat=True, file_delivery=True)
        ready = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(), max_steps=1)
        self.assertEqual(ready['steps'][0]['action']['tool'], 'write_artifact')
        content = ready['steps'][0]['action']['args']['content']
        self.assertEqual(tuple(json.loads(content)[0]), keys)
        original = (artifacts.directory(self.store, gid) / '接收比較.json').read_bytes()
        saved = create_backup(self.store.path)
        restore_backup(saved['path'], self.root / 'automatic-ready')
        restored = Store(self.root / 'automatic-ready' / 'assistant.sqlite3')
        final = autonomy.run_goal(restored, self.sid, gid, ScriptedEngine())
        self.assertEqual(final['status'], 'report_ready')
        artifacts.rebuild(restored, self.sid, gid)
        self.assertEqual((artifacts.directory(restored, gid) / '接收比較.json').read_bytes(), original)

        source = self.parents[1]
        view = goal_guidance.snapshot(self.store, self.sid, source)
        goal_guidance.save(self.store, self.sid, source, '驗收台正式改為珠杉桌。',
                           expected_fingerprint=view['fingerprint'])
        failed = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('deliver', filenames=['接收比較.json'], report='交付舊稿。')), max_steps=1)
        self.assertEqual(failed['steps'][-1]['action']['tool'], 'invalid')
        self.assertIn('來源已更新', failed['steps'][-1]['observation']['error'])
        self.assertEqual((artifacts.directory(self.store, gid) / '接收比較.json').read_bytes(), original)
        view = goal_guidance.snapshot(self.store, self.sid, gid)
        goal_guidance.save(self.store, self.sid, gid, '定稿檔名改為「接收比較更新.json」。',
                           expected_fingerprint=view['fingerprint'])
        revised_rows = json.loads(self.rows('珠杉桌', '更正'))
        updated = json.dumps([{key: row[key] for key in keys} for row in revised_rows], ensure_ascii=False)
        new = autonomy.run_goal(self.store, self.sid, gid, ScriptedEngine(
            action('write_artifact', filename='接收比較更新.json', content=updated),
            action('deliver', filenames=['接收比較更新.json'], report='已交新版。')))
        self.assertEqual(new['status'], 'report_ready')
        verify = artifacts.directory(self.store, gid)
        self.assertEqual((verify / '接收比較更新.json').read_bytes(), updated.encode())
        self.assertEqual((verify / '接收比較.json').read_bytes(), original)
        validate_database(restored.path)
        validate_database(self.store.path)


if __name__ == '__main__':
    unittest.main()
