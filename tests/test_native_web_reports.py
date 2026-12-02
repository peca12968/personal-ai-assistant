"""Native web evidence keeps the model request, saved delivery and rubric together."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from assistant import web_ability_review
from assistant.store import Store
from scripts import excerpt_layout_reports as excerpts, native_web_reports as native
from scripts.evaluation_reports import canonical_digest


def _seal(record, field):
    record[field] = canonical_digest({k: v for k, v in record.items() if k != field})


def example():
    case = {'key': 'handoff-unique', 'variant': 'unique', 'scene': 'synthetic-handoff',
            'history': [['user', '已確認南廳。']], 'question': '請給我交接。', 'expected': {'row': ['交接', '南廳', '十點', 'A01']}}
    suite = json.dumps([case], ensure_ascii=False).encode('utf-8')
    checksum = hashlib.sha256(suite).hexdigest()
    settings = {'max_tokens': 80, 'temperature': 0, 'seed': 42, 'cache_prompt': False}
    bodies = ('以下 JSON 是使用者資料與當前問題：\n' + json.dumps({
        'current_request': case['question'], 'recent_conversation': {
            'columns': ['message_id', 'role', 'content', 'truncated'], 'rows': [[1, 'user', '已確認南廳。', False]]
        }}), json.dumps({'本輪要求': case['question'], '前文': [[1, '使用者', '已確認南廳。']]}))
    cohorts = []
    for kind, body, delivery, passed in zip(native.ROLES, bodies, ('交接｜北廳｜十點｜A01', '交接｜南廳｜十點｜A01'), (False, True), strict=True):
        request = {'model': native.MODEL, 'reasoning_effort': 'none', 'chat_template_kwargs': {'enable_thinking': False},
                   'messages': [{'role': 'system', 'content': '用繁體中文。'}, {'role': 'user', 'content': body}], **settings}
        response = {'model': native.MODEL, 'choices': [{'message': {'role': 'assistant', 'content': delivery}}],
                    'usage': {'prompt_tokens': 40, 'completion_tokens': 10, 'total_tokens': 50}}
        attempt = {'id': case['key'], 'request': request, 'response': response, 'delivery': delivery, 'passed': passed}
        _seal(attempt, 'evidence_sha256')
        cohort = {'kind': kind, 'provenance': {'head': 'a' * 40, 'cases_sha256': checksum, 'script_sha256': 'b' * 64,
                  'model': native.MODEL, 'revision': 'c' * 40, 'settings': settings.copy(), 'scenes': []},
                  'files': dict.fromkeys(native.FILES, 'd' * 64),
                  'engine_sha256': ('e' if passed else 'f') * 64, 'attempts': [attempt]}
        _seal(cohort, 'cohort_sha256')
        cohorts.append(cohort)
    return {'mode': native.MODE, 'case_sha256': checksum, 'cohorts': cohorts}, suite


class NativeWebReportTests(unittest.TestCase):
    def test_excerpt_comparison_replays_citations_and_rejects_changed_wire(self):
        case = {'id': 'paired', 'second_line': ['甲', '甲'], 'third_line': ['舊', '新'],
                'question': '引用新版 [D{new}:L3]。', 'expected': {'版本': ['新', '[D{new}:L3]']}, 'shares_text': True}
        plan = {'baseline': '2475fcad', 'common_line_a': '甲', 'common_line_b': '乙', 'cases': [case]}
        suite = json.dumps(plan, ensure_ascii=False).encode('utf-8')
        checksum = hashlib.sha256(suite).hexdigest()
        documents = [hashlib.sha256(value.encode('utf-8')).hexdigest() for value in excerpts.source_texts(plan, case)]
        model = 'qwen38-27b-bf16'
        settings = {'model': model, 'temperature': 0}
        question, expected = excerpts.question_and_expected(case, [3, 4])
        row = {'case': 'paired'}
        for arm, shared in zip(excerpts.ARMS, (False, True), strict=True):
            request = {**settings, 'messages': [{'role': 'system', 'content': excerpts.TEXT_REFERENCE_MARKER if shared else '完整原文'},
                                                {'role': 'user', 'content': question}]}
            answer = expected if shared else {'版本': ['新', '[D3:L3]']}
            row[arm] = {'document_ids': [3, 4], 'documents': documents, 'question': question,
                        'answer': json.dumps(answer, ensure_ascii=False), 'input_tokens': 80 if shared else 100,
                        'output_tokens': 10, 'elapsed_ms': 1000, 'settings_sha256': canonical_digest(settings),
                        'document_context': 'a' * 64, 'request': request, 'request_sha256': canonical_digest(request),
                        'shares_text': shared, 'restored': True, 'model_calls': 1}
        report = {'mode': excerpts.MODE, 'case_sha256': checksum, 'baseline_revision': plan['baseline'],
                  'baseline_route': excerpts.BASELINE_ROUTE, 'layout_source_sha256': 'b' * 64,
                  'model': model, 'model_revision': 'c' * 40, 'cases': [row]}
        with (patch.object(excerpts, 'SUITE_SHA256', checksum), patch.object(excerpts, 'CASES', {'paired': '同名比對'}),
              tempfile.TemporaryDirectory() as folder):
            store = Store(Path(folder) / 'assistant.sqlite3')
            sid = store.new_session()
            report_id = store.import_document_bytes(sid, 'report.json', json.dumps(report).encode())['id']
            suite_id = store.import_document_bytes(sid, 'cases.json', suite)['id']
            inquiry = f'依評測報告 [D{report_id}] 和案例集 [D{suite_id}] 說明目前助理強度。'
            with store.connect() as db:
                captured = web_ability_review.capture(db, sid, inquiry, None)
                delivered, receipt = web_ability_review.evaluate(captured)
                self.assertIn('同名比對 · 通過', delivered)
                self.assertIn('JSON 或引用有誤', delivered)
                self.assertIn('輸入相對對照組變動 -20.0%', delivered)
                self.assertEqual(web_ability_review.validate(receipt, delivered, inquiry), receipt)
                web_ability_review.validate_origin(db, sid, 1, captured)
            with self.assertRaises(ValueError):
                excerpts.summarize(report, suite + b' ')
            row['shared']['request']['messages'][1]['content'] += ' 變更'
            with self.assertRaises(ValueError):
                excerpts.summarize(report, suite)

    def test_replays_paired_delivery_and_counts(self):
        report, suite = example()
        summary = native.summarize(report, suite)
        self.assertEqual([(item['pass'], item['input'], item['output']) for item in summary['cohorts']], [(0, 40, 10), (1, 40, 10)])

    def test_rejects_changed_grade_wire_delivery_settings_or_suite(self):
        report, suite = example()
        for label in ('grade', 'prompt', 'delivery', 'wire_model', 'revision', 'settings', 'role'):
            with self.subTest(label=label):
                changed = copy.deepcopy(report)
                cohort = changed['cohorts'][1]
                attempt = cohort['attempts'][0]
                if label == 'grade':
                    attempt['passed'] = False
                elif label == 'prompt':
                    attempt['request']['messages'][1]['content'] = '{"本輪要求":"別的問題","前文":[[1,"使用者","已確認南廳。"]]}'
                elif label == 'delivery':
                    attempt['delivery'] = '被換掉的交付'
                elif label == 'wire_model':
                    attempt['response']['model'] = 'different-model'
                elif label == 'revision':
                    cohort['provenance']['revision'] = '2' * 40
                elif label == 'settings':
                    cohort['provenance']['settings']['seed'] = attempt['request']['seed'] = 17
                else:
                    cohort['kind'] = 'baseline'
                _seal(attempt, 'evidence_sha256')
                _seal(cohort, 'cohort_sha256')
                with self.assertRaises(ValueError):
                    native.summarize(changed, suite)
        with self.assertRaises(ValueError):
            native.summarize(report, suite + b' ')

    def test_current_weight_match_does_not_relabel_the_historical_application(self):
        report, suite = example()
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / 'assistant.sqlite3')
            session = store.new_session()
            report_id = store.import_document_bytes(session, 'report.json', json.dumps(report).encode())['id']
            suite_id = store.import_document_bytes(session, 'cases.json', suite)['id']
            question = f'依評測報告 [D{report_id}] 和案例集 [D{suite_id}] 說明目前助理強度。'
            selected = {'label': 'Qwen3.8-27B Q8_0', 'revision': 'c' * 40, 'selection': None}
            with store.connect() as db:
                plan = web_ability_review.capture(db, session, question, selected)
                answer, receipt = web_ability_review.evaluate(plan)
                self.assertIn('目前選用的 GGUF 版次相符', answer)
                self.assertIn('成績適用於當時的兩版助理', answer)
                self.assertIn('基線 0/1 題通過', answer)
                self.assertIn('候選 1/1 題通過', answer)
                self.assertEqual(web_ability_review.validate(receipt, answer, question), receipt)
                web_ability_review.validate_origin(db, session, 1, plan)

    def test_heldout_keeps_the_actual_prompt_route_and_rejects_another_arm(self):
        report, suite = example()
        report['mode'] = native.HELDOUT_MODE
        before, after = report['cohorts']
        for cohort in (before, after):
            attempt = cohort['attempts'][0]
            attempt['arm'] = 'full'
            _seal(attempt, 'evidence_sha256')
            _seal(cohort, 'cohort_sha256')
        summary = native.summarize(report, suite)
        self.assertEqual([row['cases'][0]['layout'] for row in summary['cohorts']], ['daily', 'compact'])
        receipt_input = {'version': web_ability_review.HELDOUT_VERSION,
                         'request': '依評測報告 [D1] 和案例集 [D2] 說明目前助理強度。',
                         'selected': None, 'report': {'native': summary, 'sources': [
                             {'id': 1, 'name': 'heldout.json', 'sha256': '1' * 64},
                             {'id': 2, 'name': 'cases.json', 'sha256': '2' * 64}]}}
        answer, _ = web_ability_review.evaluate(receipt_input)
        self.assertIn('保留的未見口語交接題', answer)
        self.assertIn('未通過（一般提示） → 通過（精簡提示）', answer)
        attempt = before['attempts'][0]
        attempt['request']['messages'] = copy.deepcopy(after['attempts'][0]['request']['messages'])
        _seal(attempt, 'evidence_sha256')
        _seal(before, 'cohort_sha256')
        self.assertEqual(native.summarize(report, suite)['cohorts'][0]['cases'][0]['layout'], 'compact')
        attempt['arm'] = 'prior-full'
        _seal(attempt, 'evidence_sha256')
        _seal(before, 'cohort_sha256')
        with self.assertRaises(ValueError):
            native.summarize(report, suite)


if __name__ == '__main__':
    unittest.main()
