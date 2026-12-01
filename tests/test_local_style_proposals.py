import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from assistant import evolution, style_proposals
from assistant.acceptance import load_suite
from assistant.communication import conversation_style
from scripts import publish

ROOT = Path(__file__).resolve().parents[1]


class LocalStyleTests(unittest.TestCase):
    def setUp(self):
        self.source = "CONCISE_CUES = ('精簡',)\nDETAILED_CUES = ('詳細說明',)\n"
        self.suite = load_suite(ROOT / 'evals/local_detail_examples.json')
        self.held = load_suite(ROOT / 'evals/local_detail_holdout.json')
        self.reply = '{"style":"detailed","phrase":"鉅細靡遺"}'

    def test_only_the_literal_table_entry_changes_including_crlf(self):
        for newline in ('\n', '\r\n'):
            source = self.source.replace('\n', newline)
            revised = style_proposals.apply_proposal(source, self.reply, self.suite)
            self.assertEqual(revised, source.replace("('詳細說明',)", "('詳細說明', '鉅細靡遺')"))
        data = style_proposals.proposal_input(self.source, '學習說法', self.suite)
        self.assertEqual(json.loads(data)['驗收例子'], self.suite['cases'])
        self.assertNotIn(self.held['cases'][0]['question'], data)

    def test_invalid_output_does_not_supply_executable_edits(self):
        for raw in ('{"files":[]}', '{"style":"detailed","phrase":"鉅細靡遺","extra":1}',
                    '{"style":"concise","phrase":"鉅細靡遺"}','{"style":"detailed","phrase":"詳細說明"}',
                    '{"style":"detailed","phrase":"a.*"}','{"style":"detailed","phrase":"無關用詞"}',
                    '{"style":"concise","style":"detailed","phrase":"鉅細靡遺"}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                style_proposals.apply_proposal(self.source, raw, self.suite)

    def test_wrong_engine_or_scope_is_rejected_before_model_or_repo_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(evolution, 'CodexEngine') as cloud:
            for scope, local in [(None, False), ([evolution.EDITABLE[1]], True)]:
                engine = Mock()
                engine.describe.return_value = {'runs_on_this_computer': local}
                with self.assertRaises(ValueError):
                    evolution.improve('測試', scope, root=tmp, engine=engine, local_style=True, acceptance=self.suite)
                engine.answer.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])
            cloud.assert_not_called()

    def test_adopted_model_change_through_normal_conversation_style(self):
        for name in ('local_style_examples', 'local_style_holdout', 'local_detail_examples', 'local_detail_holdout'):
            for case in load_suite(ROOT / ('evals/' + name + '.json'))['cases']:
                with self.subTest(question=case['question']):
                    self.assertEqual(conversation_style(case['question'], [])['length_hint'],
                                     case['expect']['length_hint'])

    def test_existing_writing_and_past_speakers_do_not_change_the_current_request(self):
        for question, expected in [
                ('他的手冊寫得鉅細靡遺。請問手冊有幾頁？', 'unspecified'),
                ('主持人昨天長話短說。活動在哪一層？', 'unspecified'),
                ('請問講者上次長話短說了嗎？', 'unspecified'),
                ('他把報告寫得十分仔細。她的筆記整理得相當鉅細靡遺。', 'unspecified'),
                ('講者上次長話短說，這次請鉅細靡遺地說明。', 'detailed'),
                ('請把這份手冊寫得鉅細靡遺。', 'detailed')]:
            with self.subTest(question=question):
                self.assertEqual(conversation_style(question, [])['length_hint'], expected)

    def test_failed_generalization_stays_in_copy_and_apply_runs_configured_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('assistant/__init__.py', 'assistant/acceptance.py', 'scripts/observe_acceptance.py'):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            path = root / style_proposals.MODULE
            source = self.source + (
                "def conversation_style(question, history):\n"
                "    return {'length_hint': 'detailed' if any(p in question for p in DETAILED_CUES) else 'unspecified'}\n")
            path.write_bytes(source.encode())
            (root / '.gitignore').write_text('data/\n__pycache__/\n')
            for args in [('init', '-q'), ('add','.'), ('-c','user.name=Test','-c','user.email=t@example.invalid',
                                                        'commit','-qm','base')]:
                subprocess.run(['git', *args], cwd=root, check=True)
            def suite(question):
                return {'version': 1, 'cases': [{'id': 'style', 'kind': 'communication', 'history': [],
                        'question': question, 'expect': {'length_hint': 'detailed'}}]}
            engine = Mock()
            engine.describe.return_value = {'runs_on_this_computer': True}
            engine.answer.return_value = '{"style":"detailed","phrase":"麻煩鉅細靡遺"}'
            options = dict(root=root, local_style=True, engine=engine, acceptance=suite('麻煩鉅細靡遺地說明備料過程。'),
                           holdout=suite('料件部分請鉅細靡遺地說。'))
            with patch.object(evolution, 'CodexEngine', side_effect=AssertionError('No cloud engine')):
                with self.assertRaisesRegex(ValueError, '保留驗收未通過'):
                    evolution.improve('測試回答長度', preview=True, **options)
                invented = '{"style":"detailed","phrase":"完整回答"}'
                engine.answer.side_effect = [invented, invented]
                with self.assertRaises(style_proposals.UngroundedCue):
                    evolution.improve('測試回答長度', preview=True, **options)
                engine.answer.side_effect = [invented, self.reply]
                report = evolution.improve('測試回答長度', preview=True, **options)
                self.assertEqual(report['status'], 'preview_verified')
                self.assertTrue(report['retried_ungrounded_cue'])
                self.assertEqual((Path(report['directory']) / 'ungrounded-proposal.json').read_text('utf8'), invented)
                self.assertEqual(report['style_change'], json.loads(self.reply))
                self.assertEqual(report['checks'], [])
                engine.answer.side_effect = None
                engine.answer.return_value = self.reply
                with patch.object(evolution, 'CHECKS', [('-c','raise SystemExit(1)')]), self.assertRaises(ValueError):
                    evolution.improve('測試回答長度', **options)
                self.assertEqual(path.read_bytes(), source.encode())
                for call in engine.answer.call_args_list:
                    self.assertNotIn('料件部分', call.args[0])

    def test_reviewed_preview_is_replayed_checked_committed_and_reverted_without_a_model(self):
        from assistant.evolution_preview import apply_preview, review_preview

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ('assistant/__init__.py', 'assistant/acceptance.py', 'scripts/observe_acceptance.py'):
                path = root / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes((ROOT / name).read_bytes())
            source = self.source + (
                'def conversation_style(question, history):\n'
                "    return {'length_hint': 'detailed' if any(p in question for p in DETAILED_CUES) else 'unspecified'}\n"
            )
            module = root / style_proposals.MODULE
            module.write_bytes(source.encode('utf-8'))
            (root / '.gitattributes').write_text('*.py text eol=lf\n', encoding='utf-8')
            (root / '.gitignore').write_text('data/\n__pycache__/\n', encoding='utf-8')
            for args in (('init', '-q'), ('config', 'user.name', 'Test'), ('config', 'user.email', 'test@example.invalid'),
                         ('add', '.'), ('commit', '-qm', 'base')):
                subprocess.run(['git', *args], cwd=root, check=True, capture_output=True)
            base = evolution.clean_head(root)
            case = {'id': 'example', 'kind': 'communication', 'history': [], 'question': '鉅細靡遺說明觀察結果。',
                    'expect': {'length_hint': 'detailed'}}
            suite = {'version': 1, 'cases': [case]}
            held = {'version': 1, 'cases': [{**case, 'id': 'held', 'question': '請把回程安排講得鉅細靡遺。'}]}
            model = Mock()
            model.describe.return_value = {'runs_on_this_computer': True, 'model': 'Fixture'}
            model.answer.return_value = self.reply
            preview = evolution.improve('驗證保存的短語', root=root, engine=model, acceptance=suite, holdout=held,
                                        local_style=True, preview=True)
            model.answer.assert_called_once()
            review = review_preview(preview['id'], root=root)
            self.assertIn("+DETAILED_CUES = ('詳細說明', '鉅細靡遺')", review['diff'])
            self.assertIn('base_commit', review)
            self.assertEqual(evolution.clean_head(root), base)
            archived = Path(preview['directory']) / 'candidate' / style_proposals.MODULE
            approved = archived.read_bytes()
            archived.write_bytes(approved + b'# modified after review\n')
            with self.assertRaises(ValueError):
                apply_preview(preview['id'], review['fingerprint'], root=root)
            archived.write_bytes(approved)
            with self.assertRaises(ValueError):
                apply_preview(preview['id'], '0' * 64, root=root)
            held_path = Path(preview['directory']) / 'holdout.json'
            held_bytes = held_path.read_bytes()
            held_path.write_bytes(held_bytes + b'\n')
            with self.assertRaises(ValueError):
                apply_preview(preview['id'], review['fingerprint'], root=root)
            held_path.write_bytes(held_bytes)
            original_run = evolution.run_checked

            def run(command, cwd, log, cancel=None, timeout=180):
                if 'publish.py' in str(command[1]):
                    with (patch.object(publish, 'ROOT', root), patch.object(sys, 'argv', command[1:]),
                          patch.object(publish, 'validate_project')):
                        publish.main()
                else:
                    original_run(command, cwd, log, cancel, timeout)

            with (patch.object(evolution, 'CodexEngine', side_effect=AssertionError('No model for adoption')),
                  patch.object(evolution, 'CHECKS', [('-m', 'py_compile', style_proposals.MODULE)]),
                  patch.object(evolution, 'run_checked', side_effect=run)):
                with patch.object(evolution, 'CHECKS', [('-c', 'raise SystemExit(1)')]), self.assertRaises(ValueError):
                    apply_preview(preview['id'], review['fingerprint'], root=root)
                self.assertEqual(evolution.clean_head(root), base)
                self.assertEqual(module.read_bytes(), source.encode('utf-8'))
                states = []
                result = apply_preview(preview['id'], review['fingerprint'], root=root, progress=states.append)
                self.assertEqual(result['status'], 'committed_local')
                self.assertIn('rechecking_preview', states)
                self.assertNotIn('generating', states)
                self.assertEqual(result['source_preview'], {'id': preview['id'], 'fingerprint': review['fingerprint']})
                self.assertEqual(result['acceptance']['candidate_passed'], 1)
                self.assertEqual(result['holdout']['candidate_passed'], 1)
                self.assertEqual(len(result['checks']), 1)
                self.assertEqual(module.read_bytes(), approved)
                self.assertEqual(evolution.git(root, 'rev-parse', result['commit'] + '^'), base)
                with self.assertRaises(ValueError):
                    apply_preview(preview['id'], review['fingerprint'], root=root)
                rollback = evolution.rollback(result['id'], root=root)
                self.assertEqual(rollback['status'], 'committed_local')
                self.assertEqual(module.read_bytes(), source.encode('utf-8'))
            model.answer.assert_called_once()
