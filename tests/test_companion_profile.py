import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant import autonomy, companion_profile as p, profile_tone_read
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.engine import Assistant, IIS_CHAT_INTERFACE, render_prompt
from assistant.local_chat_budget import recovery_prompt
from assistant.qwen27_engine import ALIAS, Q8_ALIAS, Qwen27Engine
from assistant.store import Store
from scripts.learning.runtime import web_model_task
from test_autonomy import ScriptedEngine, action


class CompanionProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()

    def save(self, **changes):
        current = p.get_profile(self.store)
        return p.save_profile(self.store, {**current['settings'], **changes}, expected_revision=current['revision'])

    def test_default_is_not_user_confirmation_and_read_does_not_write(self):
        first = p.get_profile(self.store)
        self.assertEqual(first['source'], 'default')
        self.assertEqual(first['revision'], 0)
        first['settings']['assistant_name'] = '不能修改全域預設'
        self.assertEqual(p.get_profile(self.store)['settings'], p.DEFAULTS)
        with self.store.connect() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM companion_profile').fetchone()[0], 0)

    def test_preferences_cross_sessions_and_answer_snapshot_stays_historical(self):
        saved = self.save(assistant_name='小禾', user_name='阿澄', notes='不要每次喊名字。')
        other = self.store.new_session()
        app = Assistant(Store(self.store.path), ScriptedEngine('已回答'))
        context = app.prepare_context(other, '這題用詳細步驟解釋，不要稱呼我。')
        self.assertEqual(context['companion_profile'], saved)
        result = app.ask(other, '2加3是多少？')
        self.assertEqual(self.store.answer_context(result['id'])['companion_profile'], saved)
        updated = self.save(assistant_name='小杉')
        self.assertEqual(app.prepare_context(self.sid, '目前名字？')['companion_profile'], updated)
        self.assertEqual(self.store.answer_context(result['id'])['companion_profile'], saved)

    def test_stale_editor_cannot_overwrite_save_or_reset(self):
        initial = self.save(assistant_name='小禾')
        latest = self.save(tone='direct')
        with self.assertRaisesRegex(ValueError, '重新載入'):
            p.save_profile(self.store, initial['settings'], expected_revision=initial['revision'])
        reset = p.reset_profile(self.store, expected_revision=latest['revision'])
        self.assertEqual(reset['revision'], latest['revision'] + 1)
        self.assertEqual(reset['settings'], p.DEFAULTS)
        with self.assertRaises(ValueError):
            p.save_profile(self.store, initial['settings'], expected_revision=0)
        self.assertEqual(p.get_profile(self.store), reset)

    def test_validation_rejects_unknown_fields_types_and_controls_without_writing(self):
        for changed in [{'assistant_name': ''}, {'assistant_name': 'x' * 41}, {'user_name': '名字\n指令'},
                        {'notes': 'x' * 1201}, {'notes': '\x00'}, {'notes': '\ud800'},
                        {'tone': []}, {'tone': 'anything'}, {'detail': True}, {'extra': 'new tool'}]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                p.save_profile(self.store, {**p.DEFAULTS, **changed}, expected_revision=0)
        self.assertEqual(p.get_profile(self.store)['revision'], 0)
        self.assertEqual(p.validate({**p.DEFAULTS, 'notes': ' 行一\n\t行二 '})['notes'], '行一\n\t行二')

    def test_json_reader_rejects_duplicates_size_and_missing_fields(self):
        path = self.root / 'profile.json'
        for content in ['{"tone":"warm","tone":"direct"}', '{}', ' ' * 12001]:
            path.write_text(content, encoding='utf-8')
            with self.assertRaises(ValueError):
                p.read_settings(path)
        path.write_text(json.dumps(p.DEFAULTS), encoding='utf-8-sig')
        self.assertEqual(p.read_settings(path), p.DEFAULTS)

    def test_autonomous_run_freezes_profile_and_resume_uses_current_without_old_profile_replay(self):
        first = self.save(assistant_name='FIRST_PRIVATE_NAME', notes='FIRST_PRIVATE_NOTE')
        gid = autonomy.create_goal(self.store, self.sid, '算出費用')
        def change_during_call():
            self.save(assistant_name='SECOND_NAME', notes='SECOND_NOTE')
            return action('calculate', operation='sum', values=['1', '2'])
        engine = ScriptedEngine(change_during_call, action('calculate', operation='product', values=['3', '4']))
        result = autonomy.run_goal(self.store, self.sid, gid, engine, max_steps=2)
        for prompt in engine.prompts:
            payload = json.loads(prompt.split('目標與已觀察資料：\n')[1])
            self.assertEqual(payload['companion_profile'], first)
        self.assertTrue(all(s['observation']['companion_profile'] == first for s in result['steps']))
        next_engine = ScriptedEngine(action('finish', report='12'))
        final = autonomy.run_goal(self.store, self.sid, gid, next_engine)
        self.assertNotIn('FIRST_PRIVATE_NAME', next_engine.prompts[0])
        self.assertNotIn('FIRST_PRIVATE_NOTE', next_engine.prompts[0])
        self.assertEqual(final['steps'][-1]['observation']['companion_profile']['revision'], 2)
        self.assertEqual(final['steps'][0]['observation']['companion_profile'], first)

    def test_chat_text_and_model_output_do_not_change_saved_profile(self):
        saved = self.save(assistant_name='小禾')
        result = Assistant(self.store, ScriptedEngine('我已永久改名小杉。')).ask(self.sid, '以後妳叫小杉。')
        self.assertEqual(p.get_profile(self.store), saved)
        self.assertEqual(self.store.answer_context(result['id'])['current_request'], '以後妳叫小杉。')
        # This tests host persistence only; model claims require live review.

    def test_chat_reads_full_saved_tone_across_temporary_requests_and_restore(self):
        from scripts.daily_expenses import DailyAssistant

        engine = ScriptedEngine('這次用活潑語氣。')
        app = DailyAssistant(self.store, engine)
        question = '我目前儲存的回覆風格是什麼？請完整照錄。'
        missing = app.ask(self.sid, question)
        self.assertEqual(missing['content'], '目前沒有儲存語氣偏好。')
        self.assertEqual(profile_tone_read.read(self.store, missing['id'])['plan']['revision'], 0)
        self.assertFalse(engine.prompts)

        self.save(tone='direct')
        app.ask(self.sid, '這一次用活潑語氣回我。')
        result = app.ask(self.sid, question)
        self.assertEqual(result['content'], p.OPTIONS['tone']['direct'])
        self.assertEqual(result[profile_tone_read.FIELD]['plan']['revision'], 1)
        self.assertEqual(len(engine.prompts), 1)
        self.save(tone='warm')
        newer = app.ask(self.store.new_session(), '請逐字寫出我目前儲存的說話風格。')
        self.assertEqual(newer['content'], p.OPTIONS['tone']['warm'])
        self.assertEqual(len(engine.prompts), 1)
        archive = create_backup(self.store.path)['path']
        restore_backup(archive, self.root / 'profile-read')
        restored = Store(self.root / 'profile-read' / 'assistant.sqlite3')
        self.assertEqual(profile_tone_read.read(restored, result['id'])['output'], p.OPTIONS['tone']['direct'])
        with restored.connect() as db:
            db.execute("""UPDATE answer_contexts SET payload=json_set(payload, '$.profile_tone_read.plan.revision',2)
                          WHERE message_id=?""", (result['id'],))
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_quoted_mixed_and_model_only_requests_use_the_model(self):
        engine = ScriptedEngine('引用', '混合', '過去', '模型對照')
        app = Assistant(self.store, engine)
        question = '我現在儲存的語氣是哪一項？'
        for request, expected in (('「' + question + '」是範例。', '引用'),
                                  (question + '再寫一則公告。', '混合'),
                                  ('我先前指定的回覆風格是什麼？', '過去')):
            self.assertEqual(app.ask(self.sid, request)['content'], expected)
        raw = Assistant(self.store, engine, allow_local_evidence=False)
        self.assertEqual(raw.ask(self.sid, question)['content'], '模型對照')
        self.assertEqual(len(engine.prompts), 4)

    def test_single_turn_tone_and_restored_default_reach_both_prompt_paths(self):
        class Local(ScriptedEngine):
            def describe(self):
                return {'kind': 'local_qwen', 'runs_on_this_computer': True, 'confirmed_batch': True}

        self.save(tone='warm')
        engine = Local('收到。', '登記已截止。', '研習將於週五開放。')
        app = Assistant(self.store, engine)
        one = app.ask(self.sid, '這次用「活潑親切」的語氣回答。請寫一句課程報名提醒。')
        current = self.store.answer_context(one['id'])
        self.assertEqual(current[p.TONE_SCOPE], {'kind': 'one_turn_v1', 'tone': 'lively', 'revision': 1})
        lookup = app.ask(self.sid, '我目前儲存的回覆風格是什麼？請完整照錄。')
        self.assertEqual(lookup['content'], p.OPTIONS['tone']['warm'])
        self.assertEqual(len(engine.prompts), 1)
        later = app.ask(self.sid, '請寫一句提醒大家展覽登記已截止。')
        followup = self.store.answer_context(later['id'])
        self.assertEqual(followup[p.TONE_SCOPE], {'kind': 'profile_after_one_turn_v1', 'tone': 'warm',
                                                 'revision': 1, 'expired_message_id': one['user_message_id']})
        for index, label in ((0, '只為這則回覆指定「活潑親切、適度幽默」'),
                             (1, '本輪語氣預設為「溫柔自然、清楚直接」')):
            prompt = engine.prompts[index]
            self.assertIn(label, prompt)
            recovered = recovery_prompt(prompt)
            self.assertIsNotNone(recovered)
            self.assertIn(label, recovered)
            self.assertNotIn('沒有指定時，以沉穩簡潔的方式提供完整答案。', recovered)
        third = app.ask(self.sid, '請寫一句提醒大家研習週五開放。')
        self.assertNotIn(p.TONE_SCOPE, self.store.answer_context(third['id']))
        self.assertEqual(p.get_profile(self.store)['settings']['tone'], 'warm')
        self.save(tone='direct')
        backup = create_backup(self.store.path)
        destination = self.root / 'tone-restored'
        restore_backup(backup['path'], destination)
        restored = Store(destination / 'assistant.sqlite3')
        self.assertEqual(p.get_profile(restored)['settings']['tone'], 'direct')
        self.assertEqual(restored.answer_context(later['id'])[p.TONE_SCOPE], followup[p.TONE_SCOPE])
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('這次用沉穩語氣回我。', one['user_message_id']))
        with self.assertRaisesRegex(ValueError, '單次語氣與原本的回答流程不一致'):
            validate_database(restored.path)

    def test_tone_scope_does_not_treat_quotes_hypotheses_or_competing_requests_as_directives(self):
        app = Assistant(self.store, None)
        for question in (
            '「這次用活潑語氣回答。」是我要你分析的一句話。',
            '如果這次用活潑語氣回答，會更合適嗎？',
            '這次用活潑語氣回我。這次用沉穩語氣回答。',
            '這次用活潑語氣回我，這次用沉穩語氣回答。',
            '這次用活潑語氣回答嗎？',
            '從今天開始都用活潑語氣回答。',
            '只根據這則訊息回答。這次用活潑語氣回我。',
            '「這則的口吻活潑親切一點。」只是示例。',
            '如果這封寫得活潑親切一些，會更好嗎？',
            '這則不用寫得活潑。',
            '本則口吻活潑一點嗎？',
            '這次用沉穩語氣回答，這則的口吻活潑一點。',
        ):
            self.assertNotIn(p.TONE_SCOPE, app.prepare_context(self.sid, question), question)
        raw = Assistant(self.store, None, allow_local_evidence=False)
        question = '這次用活潑語氣回我。請寫一句話。'
        self.assertIn(p.TONE_SCOPE, app.prepare_context(self.sid, question))
        self.assertNotIn(p.TONE_SCOPE, raw.prepare_context(self.sid, question))

    def test_offline_setting_reads_do_not_lose_the_single_reply_tone_boundary(self):
        from assistant import learning_queue

        class Web(ScriptedEngine):
            interface = IIS_CHAT_INTERFACE

            def describe(self):
                return {'kind': 'local_qwen', 'interface': IIS_CHAT_INTERFACE, 'runs_on_this_computer': True}

        self.save(tone='direct')
        learning_queue.confirm(self.store, '你希望這位 AI 夥伴平常採用哪種說話風格？', '先列結論')
        engine = Web('快來填登記表！', '登記已延到週三。')
        app = Assistant(self.store, engine)
        paired = '分別列出我和謝老師已確認的助理回覆語氣。只輸出 JSON，鍵名依序為 mine、peer，缺資料填 null。'
        with web_model_task('chat'):
            first = app.ask(self.sid, '這次用活潑語氣回答。請寫一句場地登記通知。')
            lookup = app.ask(self.sid, paired)
            self.assertEqual(lookup['content'], '{"mine":"先列結論","peer":null}')
            named = app.ask(self.sid, '逐字查閱謝老師的助理回覆語氣。缺資料只回「未提供」。')
            self.assertEqual(named['content'], '未提供')
            followup = app.ask(self.sid, '照原本公告格式，請補上登記延期到週三。')
        context = self.store.answer_context(followup['id'])
        self.assertEqual(context[p.TONE_SCOPE], {
            'kind': 'profile_after_one_turn_v3', 'tone': 'direct', 'revision': 1,
            'expired_message_id': first['user_message_id'],
            'lookup_message_ids': [lookup['user_message_id'], named['user_message_id']],
        })
        self.assertEqual(len(engine.prompts), 2)
        self.assertIn('本輪語氣預設為「沉穩簡潔、偏重效率」', engine.prompts[-1])
        self.assertIn('沿用仍適用的內容和格式', engine.prompts[-1])
        for alias in (ALIAS, Q8_ALIAS):
            model = object.__new__(Qwen27Engine)
            model.alias = alias
            messages = model.messages(engine.prompts[-1])
            self.assertIn('本輪語氣預設為「沉穩簡潔、偏重效率」', messages[0]['content'])
            self.assertIn('請補上登記延期到週三', messages[-1]['content'])
        other = self.store.new_session()
        control = Assistant(self.store, Web('留一份公告。', '登記照常。'))
        raw = Assistant(self.store, Web('普通模型回答'), allow_local_evidence=False)
        with web_model_task('chat'):
            control.ask(other, '這次用活潑語氣回答。請寫一句場地登記通知。')
            self.assertEqual(raw.ask(other, paired)['content'], '普通模型回答')
            no_lookup = control.ask(other, '請寫另一句通知。')
        self.assertNotIn(p.TONE_SCOPE, self.store.answer_context(no_lookup['id']))
        destination = self.root / 'tone-through-lookups'
        restore_backup(create_backup(self.store.path)['path'], destination)
        restored = Store(destination / 'assistant.sqlite3')
        self.assertEqual(restored.answer_context(followup['id'])[p.TONE_SCOPE], context[p.TONE_SCOPE])
        with restored.connect() as db:
            db.execute('''UPDATE answer_runs SET context_json=json_remove(context_json,'$.response_mode')
                          WHERE user_message_id=?''', (lookup['user_message_id'],))
            with self.assertRaisesRegex(ValueError, '成功完成的設定查閱'):
                p.validate_tone_source(db, self.sid, followup['user_message_id'], context)
        with self.assertRaises(ValueError):
            validate_database(restored.path)

    def test_message_bound_tone_expires_but_restores_saved_preferences_and_replays(self):
        saved = self.save(tone='direct', support='action_first', assistant_name='青禾')
        engine = ScriptedEngine('可以延後登記。', '器材請在週四歸還。')
        app = Assistant(self.store, engine)
        first = '本封請以「溫柔清楚」語氣回覆。請寫一封器材登記延期通知。'
        current = app.ask(self.sid, first)
        checked = app.ask(self.sid, '我目前儲存的語氣是什麼？只回原文。')
        self.assertEqual(checked['content'], p.OPTIONS['tone']['direct'])
        self.assertEqual(len(engine.prompts), 1)
        last = app.ask(self.sid, '維持通知格式，請詳細說明器材須在週四歸還。')
        initial = self.store.answer_context(current['id'])
        restored = self.store.answer_context(last['id'])
        self.assertEqual(initial[p.TONE_SCOPE], {'kind': 'one_turn_v2', 'tone': 'warm', 'revision': 1})
        self.assertEqual(restored[p.TONE_SCOPE], {'kind': 'profile_after_one_turn_v2', 'tone': 'direct', 'revision': 1,
                                                 'expired_message_id': current['user_message_id']})
        self.assertIn('沿用仍適用的內容和格式', engine.prompts[-1])
        self.assertEqual(restored['communication']['length_hint'], 'detailed')
        self.assertEqual(restored['companion_profile'], saved)
        self.assertEqual(p.get_profile(self.store), saved)
        self.save(tone='lively')
        archive = create_backup(self.store.path)['path']
        backup = self.root / 'spoken-tone-restored'
        restore_backup(archive, backup)
        restored_store = Store(backup / 'assistant.sqlite3')
        self.assertEqual(restored_store.answer_context(last['id'])[p.TONE_SCOPE], restored[p.TONE_SCOPE])
        self.assertEqual(p.get_profile(restored_store)['settings']['tone'], 'lively')

    def test_web_models_receive_tone_scope_with_compact_chat_and_keep_training_inputs(self):
        class Web(ScriptedEngine):
            def describe(self):
                return {'kind': 'local_qwen', 'interface': IIS_CHAT_INTERFACE, 'runs_on_this_computer': True}

        self.save(tone='direct')
        engine = Web('快來報名吧！', '報名已截止。')
        app = Assistant(self.store, engine)
        first = '本輪請用「活潑親切」的口吻回覆，請寫一句報名提醒。'
        second = '報名已截止，這次請詳細說明。'
        with web_model_task('chat'):
            app.ask(self.sid, first)
            followup = app.ask(self.sid, second)
        context = self.store.answer_context(followup['id'])
        self.assertEqual(context['communication']['length_hint'], 'detailed')
        self.assertEqual(context[p.TONE_SCOPE]['tone'], 'direct')
        for alias in (ALIAS, Q8_ALIAS):
            runner = object.__new__(Qwen27Engine)
            runner.alias = alias
            for index, expected in ((0, '只為這則回覆指定「活潑親切、適度幽默」'),
                                    (1, '本輪語氣預設為「沉穩簡潔、偏重效率」')):
                system, user = runner.messages(engine.prompts[index])
                with self.subTest(alias=alias, index=index):
                    self.assertIn(expected, system['content'])
                    payload = json.loads(user['content'].split('\n', 1)[1])
                    self.assertEqual(payload['current_request'], (first, second)[index])
                    self.assertNotIn(p.TONE_SCOPE, payload)
            with web_model_task('training'):
                training = app.prepare_context(self.store.new_session(), first)
            self.assertNotIn(p.TONE_SCOPE, training)
            self.assertNotIn('只為這則回覆指定', runner.messages(render_prompt(training))[0]['content'])

    def test_backups_preserve_profile_and_missing_old_table_migrates_to_defaults(self):
        saved = self.save(assistant_name='小禾', support='listen_first')
        backup = create_backup(self.store.path)
        target = self.root / 'restored'
        restore_backup(backup['path'], target)
        restored = Store(target / 'assistant.sqlite3')
        self.assertEqual(p.get_profile(restored), saved)
        with restored.connect() as db:
            db.execute('DROP TABLE companion_profile')
        self.assertNotIn('companion_profile', validate_database(restored.path))
        legacy = create_backup(restored.path)
        restore_backup(legacy['path'], self.root / 'legacy')
        upgraded = Store(self.root / 'legacy' / 'assistant.sqlite3')
        self.assertEqual(p.get_profile(upgraded)['source'], 'default')
        self.assertEqual(p.get_profile(self.store), saved)

    def test_invalid_profile_blocks_backup(self):
        self.save()
        with self.store.connect() as db:
            db.execute("UPDATE companion_profile SET settings_json='{}' WHERE id=1")
        with self.assertRaises(ValueError):
            validate_database(self.store.path)

    def test_cli_profile_commands_do_not_initialize_engine(self):
        from assistant.__main__ import main
        output = io.StringIO()
        # The CLI reconfigures standard streams when available; StringIO has no reconfigure.
        with patch('assistant.__main__.CodexEngine', side_effect=AssertionError('must not start model')):
            with patch('sys.argv', ['assistant', '--data-dir', str(self.root), '--show-companion']), contextlib.redirect_stdout(output):
                main()
            self.assertEqual(json.loads(output.getvalue())['revision'], 0)
            settings = self.root / 'profile.json'
            settings.write_text(json.dumps({**p.DEFAULTS, 'assistant_name': '小禾'}), encoding='utf-8')
            with patch('sys.argv', ['assistant', '--data-dir', str(self.root), '--set-companion', str(settings), '--profile-revision', '0']), contextlib.redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(p.get_profile(self.store)['settings']['assistant_name'], '小禾')
            with patch('sys.argv', ['assistant', '--data-dir', str(self.root), '--reset-companion', '--profile-revision', '1']), contextlib.redirect_stdout(io.StringIO()):
                main()
            self.assertEqual(p.get_profile(self.store)['revision'], 2)


if __name__ == '__main__':
    unittest.main()
