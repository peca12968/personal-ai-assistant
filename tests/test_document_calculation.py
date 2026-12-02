import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import patch

from assistant import answer_runs, chat_transcription, document_calculation, feedback_improvement, mixed_trial
from assistant.backup import create_backup, restore_backup
from assistant.engine import Assistant, EngineError
from assistant.store import Store
from scripts.daily_expenses import DailyAssistant


ROOT = Path(__file__).resolve().parents[1]


class NoModel:
    def answer(self, *args, **kwargs):
        raise AssertionError('Document arithmetic must not call the model')

    def describe(self):
        raise AssertionError('Document arithmetic must not select a model')


class DocumentCalculationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()

    def attach(self, text, name, sid=None):
        path = self.root / name
        path.write_text(text, encoding='utf-8')
        return self.store.attach_document(sid or self.sid, path)

    def receipt(self, result):
        self.assertEqual(result['response_mode'], document_calculation.MODE)
        receipt = document_calculation.read(self.store, result['id'])
        self.assertEqual(receipt['output'], result['content'])
        self.assertFalse(receipt['model_called'])
        self.assertTrue(all(row['range_valid'] for row in result['citation_checks']))
        return receipt

    def test_historical_question_shows_only_known_value_and_missing_source(self):
        _, case = json.loads((ROOT / 'evals/document_partial.json').read_bytes())
        self.attach(case['files'][0]['text'], 'weight.txt')
        for entry in (Assistant, DailyAssistant):
            with self.subTest(entry=entry.__name__):
                result = entry(self.store, NoModel()).ask(self.sid, case['prompt'])
                receipt = self.receipt(result)
                self.assertIsNone(receipt['result'])
                self.assertIn('目前無法計算', result['content'])
                self.assertIn('甲重量為 12 公斤。 [D1:L2]', result['content'])
                self.assertIn('乙重量（D8 第3行）', result['content'])
                self.assertEqual(result['citation_checks'], [{'citation': '[D1:L2]', 'range_valid': True}])

    def test_same_field_across_files_uses_user_order_and_preserves_exact_result(self):
        self.attach('紀錄\n溫度：−4.50°C。\n溫度：-4.50度。', 'north.txt')
        self.attach('溫度：2.25度。', 'south.txt')
        question = '文件問答：計算 [D1:L3] 的溫度 減去 [D2:L1] 的溫度，單位為度。'
        result = DailyAssistant(self.store, NoModel()).ask(self.sid, question)
        self.assertTrue(result['content'].startswith('結果為 -6.75 度'))
        receipt = self.receipt(result)
        self.assertEqual(receipt['result']['exact'], '-27/4')
        self.assertEqual([row['value'] for row in receipt['observations']], ['-4.50', '2.25'])
        self.assertEqual([row['start_line'] for row in receipt['plan']['documents']['excerpts']], [3, 1])
        reverse = '文件問答：計算 D2 第1行的溫度 減去 D1 第3行的溫度，單位為度。'
        self.assertEqual(self.receipt(Assistant(self.store, NoModel()).ask(self.sid, reverse))['result']['exact'], '27/4')

    def test_sum_and_zero_are_supported_and_backup_uses_historical_sources(self):
        first = self.attach('基礎費用為零元。\n旁註不參與計算。', 'fee.txt')
        self.attach('附加費用: 31.125元。', 'extra.txt')
        self.attach('附加費用: 9000元。', 'unrequested.txt')
        question = '文件問答：計算 [D1:L1] 的基礎費用 加上 [D2:L1] 的附加費用，單位為元。'
        result = Assistant(self.store, NoModel()).ask(self.sid, question)
        receipt = self.receipt(result)
        self.assertEqual(receipt['result']['exact'], '249/8')
        self.assertEqual(result['document_count'], 2)
        feedback = dict(rating=-1, correction='請核對', context=self.store.answer_context(result['id']))
        with self.assertRaisesRegex(ValueError, '模型回答'):
            feedback_improvement.example_from_source(feedback)
        self.store.detach_document(self.sid, first)
        backup = create_backup(self.store.path, self.root / 'roundtrip.paibackup')
        restored = self.root / 'restored'
        restore_backup(backup['path'], restored)
        self.assertEqual(document_calculation.read(Store(restored / 'assistant.sqlite3'), result['id']), receipt)

    def test_wrong_units_approximate_values_and_wrong_subject_do_not_become_operands(self):
        self.attach('甲樣本實測重量為十二公斤。', 'valid.txt')
        self.attach('乙重量為8公克。\n乙重量約8公斤。\n丙重量為8公斤。\n乙重量為8公斤，但尚未核准。', 'wrong.txt')
        question = '文件問答：請用 [D1:L1] 的甲的重量與 [D2:L{}] 的乙的重量，計算甲比乙重多少公斤？'
        for line in range(1, 5):
            with self.subTest(line=line):
                result = Assistant(self.store, NoModel()).ask(self.sid, question.format(line))
                receipt = self.receipt(result)
                self.assertEqual(receipt['observations'][1], {'status': 'value_unconfirmed'})
                self.assertIsNone(receipt['result'])
                self.assertNotIn('[D2:', result['content'])
        result = Assistant(self.store, NoModel()).ask(self.sid, question.format(5))
        self.assertEqual(self.receipt(result)['observations'][1], {'status': 'line_out_of_bounds'})

    def test_other_session_source_cannot_fill_missing_operand(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        other = self.store.new_session()
        self.attach('乙重量為4公斤。', 'b.txt', sid=other)
        question = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        result = Assistant(self.store, NoModel()).ask(self.sid, question)
        self.assertEqual(self.receipt(result)['observations'][1], {'status': 'document_not_attached'})
        self.assertNotIn('4 公斤', result['content'])

    def test_hypothesis_keeps_document_values_and_citations_separate_from_the_substitution(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        formula = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        question = formula + '假設 D2 第1行的乙重量改用 7 公斤，只做試算。'
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        result = app.ask(self.sid, question)
        receipt = self.receipt(result)
        self.assertEqual(receipt['schema'], document_calculation.SCENARIO_RECEIPT)
        self.assertEqual(receipt['plan']['base']['request'], formula)
        self.assertEqual([item['value'] for item in receipt['observations']], ['12', '4'])
        self.assertEqual(receipt['result']['exact'], '8')
        self.assertEqual(receipt['scenario']['result']['exact'], '5')
        original, scenario = result['content'].split('\n\n')
        self.assertIn('乙重量為 4 公斤。 [D2:L1]', original)
        self.assertIn('使用者提供的乙重量 7 公斤', scenario)
        self.assertNotIn('[D', scenario)
        self.assertEqual(self.receipt(app.ask(self.sid, formula))['result']['exact'], '8')
        self.assertIn(formula, document_calculation.describe(receipt))
        natural = formula[:-1] + '？如果把 [D2:L1] 的乙重量改成七公斤？'
        self.assertEqual(document_calculation.parse_live_request(natural)['hypothesis'], receipt['plan']['hypothesis'])
        with self.assertRaisesRegex(ValueError, '完整欄位名稱'):
            app.ask(self.sid, question.replace('第1行的乙重量', '第1行的丙重量'))
        self.assertIsNone(document_calculation.parse_live_request(question + '然後刪除原檔。'))

    def test_hypothesis_reuses_exact_unit_conversion_and_requires_the_retained_original(self):
        self.attach('甲時長為1秒。', 'a.txt')
        second = self.attach('乙時長為1分鐘。', 'b.txt')
        formula = '文件問答：計算 [D1:L1] 的甲時長 加上 [D2:L1] 的乙時長，換算成分鐘。'
        question = formula + '假設 [D1:L1] 的甲時長改為 2 秒，只做試算。'
        app = Assistant(self.store, NoModel())
        receipt = self.receipt(app.ask(self.sid, question))
        self.assertEqual(receipt['result']['exact'], '61/60')
        self.assertEqual(receipt['scenario']['quantity']['factor_exact'], '1/60')
        self.assertEqual(receipt['scenario']['result']['exact'], '31/30')
        incompatible = self.receipt(app.ask(self.sid, question.replace('2 秒', '2 公斤')))
        self.assertEqual(incompatible['result']['exact'], '61/60')
        self.assertEqual(incompatible['scenario']['quantity']['status'], 'unit_incompatible')
        self.assertIsNone(incompatible['scenario']['result'])
        self.store.detach_document(self.sid, second)
        replaced_missing = self.receipt(app.ask(self.sid, formula + '假設 [D2:L1] 的乙時長改為 2 秒。'))
        self.assertIsNone(replaced_missing['result'])
        self.assertEqual(replaced_missing['scenario']['result']['exact'], '1/20')
        self.assertNotIn('[D2:', replaced_missing['output'])
        incomplete = self.receipt(app.ask(self.sid, question))
        self.assertEqual(incomplete['scenario']['quantity']['status'], 'source_unavailable')
        self.assertIsNone(incomplete['scenario']['result'])
        self.assertNotIn('[D2:', incomplete['output'])

    def test_hypothesis_retry_pins_sources_and_restore_recomputes_both_results(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        second = self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = Assistant(self.store, NoModel())
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, question)
        result = app.retry(self.sid)
        receipt = self.receipt(result)
        backup = create_backup(self.store.path, self.root/'scenario.paibackup')
        restore_backup(backup['path'], self.root/'restored')
        restored = Store(self.root/'restored'/'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), receipt)
        altered = restored.answer_context(result['id'])
        altered[document_calculation.FIELD]['scenario']['result']['exact'] = '6'
        with restored.connect() as db:
            db.execute('UPDATE answer_contexts SET payload=? WHERE message_id=?', (json.dumps(altered), result['id']))
        with self.assertRaisesRegex(ValueError, '來源或結果'):
            create_backup(restored.path, self.root/'changed.paibackup')
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, question)
        self.store.detach_document(self.sid, second)
        with self.assertRaisesRegex(ValueError, '試算來源已變更'):
            app.retry(self.sid)

    def test_revised_scenario_keeps_its_original_values_and_changes_only_its_assumption(self):
        first = self.attach('器材費：3 元', 'equipment.txt')
        second = self.attach('物流費：4 元', 'shipping.txt')
        app = DailyAssistant(self.store, NoModel())
        formula = '文件問答：計算 [D1:L1] 的器材費 加上 [D2:L1] 的物流費，單位為元。'
        opening = formula + '假設 [D2:L1] 的物流費改為 5 元，只做試算。'
        earlier = app.ask(self.sid, opening)
        original = self.receipt(earlier)
        self.assertEqual(original['result']['exact'], '7')
        self.assertEqual(original['scenario']['result']['exact'], '8')

        self.assertEqual(self.attach('器材費：55 元', 'equipment.txt'), first)
        self.store.detach_document(self.sid, second)
        detail = f'接續文件試算 #{earlier["id"]}'
        revision = detail + '，把「物流費」改為 9 元，只做試算。'
        with self.assertRaisesRegex(ValueError, '假設欄位是「物流費」'):
            app.ask(self.sid, detail + '，把「器材費」改為 6 元。')
        with self.assertRaisesRegex(ValueError, '找不到本對話'):
            app.ask(self.store.new_session(), revision)

        plan = document_calculation.capture_scenario_revision(self.store, self.sid, revision)
        calculate = document_calculation.exact_math.calculate
        with patch.object(document_calculation.exact_math, 'calculate', wraps=calculate) as arithmetic:
            _, trial = document_calculation.evaluate(plan)
            arithmetic.assert_called_once_with({'operation': 'sum', 'values': ['3', '9']})
        self.assertEqual(trial['observations'], original['observations'])
        self.assertEqual(trial['result'], original['result'])

        revised = app.ask(self.sid, revision)
        revised_receipt = self.receipt(revised)
        self.assertEqual(revised_receipt['plan']['documents'], original['plan']['documents'])
        self.assertEqual(revised_receipt['scenario']['result']['exact'], '12')
        self.assertEqual(document_calculation.read(self.store, earlier['id']), original)
        newest = app.ask(self.sid, f'接續文件試算 #{revised["id"]}，試算值改成 11 元。')
        self.assertEqual(self.receipt(newest)['scenario']['result']['exact'], '14')
        comparison = app.ask(self.sid, f'比較文件試算回答 #{earlier["id"]} 和 #{newest["id"]}。')
        self.assertEqual(self.receipt(comparison)['scenario_delta']['exact'], '6')
        search = self.receipt(app.ask(self.sid, '查文件試算紀錄，假設物流費為 11 元。'))
        self.assertEqual([row['answer_id'] for row in search['plan']['matches']], [newest['id']])
        selected = self.receipt(app.ask(self.sid, '第一筆。'))
        self.assertEqual(selected['action_receipt']['scenario']['result']['exact'], '14')

        archive = create_backup(self.store.path)['path']
        restore_backup(archive, self.root / 'revision-restored')
        restored = Store(self.root / 'revision-restored' / 'assistant.sqlite3')
        for result in (earlier, revised, newest, comparison):
            self.assertEqual(document_calculation.read(restored, result['id']),
                             document_calculation.read(self.store, result['id']))

    def test_mixed_trial_binds_original_versions_and_blocks_unresolved_values(self):
        first = self.attach('場務費：12.125 元', 'original.txt')
        second = self.attach('搬運費：3.375 元', 'delivery.txt')
        app = DailyAssistant(self.store, NoModel())
        trial = ('文件問答：計算 [D1:L1] 的場務費 加上 [D2:L1] 的搬運費，單位為元。'
                 '假設 [D2:L1] 的搬運費改為 5 元，只做試算。')
        parent = app.ask(self.sid, trial)
        previous = self.receipt(parent)
        self.assertEqual(self.attach('場務費：90 元', 'original.txt'), first)
        self.store.detach_document(self.sid, second)
        head = f'沿用文件試算 #{parent["id"]}，核對正式更正與一次試算。\n'
        official = '正式把「場務費」改為 13.875 元。'
        hypothetical = '若「搬運費」改為 2.625 元，只做一次試算。'
        for note, error in (
            (official+'正式把「場務費」改為 14.125 元。'+hypothetical, '正式更正有多筆'),
            ('提案把「場務費」改為 13.875 元，尚未核准。'+hypothetical, '確認正式更正'),
            (official+'若「搬運費」改為 2.625 元或 4.625 元，只做一次試算。', '確認一次試算'),
            (official+'若「搬運費」改為 2.625 公斤。', '單位無法換算'),
        ):
            with self.subTest(note=note), self.assertRaisesRegex(ValueError, error):
                app.ask(self.sid, head + note)
        self.assertEqual(self.store.messages(self.sid)[-1]['id'], parent['id'])
        self.assertRaisesRegex(ValueError, '找不到本對話', app.ask, self.store.new_session(), head + official + hypothetical)
        result = app.ask(self.sid, head + hypothetical + official)
        receipt = self.receipt(result)
        self.assertEqual(receipt['formal_result']['exact'], '69/4')
        self.assertEqual(receipt['trial_result']['exact'], '33/2')
        self.assertEqual(receipt['plan']['documents'], previous['plan']['documents'])
        self.assertEqual([receipt['plan']['updates'][key]['clause'] for key in ('formal','trial')], [2, 1])
        self.assertEqual(document_calculation.read(self.store, parent['id']), previous)
        restore_backup(create_backup(self.store.path)['path'], self.root / 'mixed-restored')
        restored = Store(self.root / 'mixed-restored' / 'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), receipt)

    def test_mixed_trial_can_use_the_same_field_in_distinct_scopes_and_exact_units(self):
        self.attach('投料重量：1.5 公斤。', 'input.txt')
        self.attach('保留重量：300 公克。', 'reserved.txt')
        app = DailyAssistant(self.store, NoModel())
        trial = ('文件問答：計算 [D1:L1] 的投料重量 減去 [D2:L1] 的保留重量，換算成 公克。'
                 '假設 [D1:L1] 的投料重量改用 2.5 公斤，只做試算。')
        parent = app.ask(self.sid, trial)
        note = ('提案把「投料重量」改為 7 公斤，未採用。正式更正「投料重量」為 2 公斤。'
                '假設「投料重量」改用 750 公克，只做一次試算。')
        request = f'沿用文件試算 #{parent["id"]}，核對正式更正與一次試算。\n{note}'
        receipt = self.receipt(app.ask(self.sid, request))
        self.assertEqual((receipt['result']['exact'], receipt['formal_result']['exact'], receipt['trial_result']['exact']),
                         ('1200', '1700', '450'))
        self.assertEqual([receipt['plan']['updates'][key]['clause'] for key in ('formal', 'trial')], [2, 3])
        for update in receipt['plan']['updates'].values():
            self.assertTrue(note.startswith(update['quote'], update['offset']))

    def test_saved_formal_result_supports_followup_trial_withdrawal_and_confirmation(self):
        self.attach('場務費：12.125 元。', 'site.txt')
        second = self.attach('搬運費：3.375 元。', 'transport.txt')
        app = DailyAssistant(self.store, NoModel())
        original = app.ask(self.sid, '文件問答：計算 [D1:L1] 的場務費 加上 [D2:L1] 的搬運費，單位為元。'
                                    '假設 [D2:L1] 的搬運費改為 5 元，只做試算。')
        formal = app.ask(self.sid, f'沿用文件試算 #{original["id"]}，核對正式更正與一次試算。\n'
                                   '正式把「場務費」改為 13.875 元。若「搬運費」改為 2.625 元，只做一次試算。')
        saved = self.receipt(formal)
        self.attach('場務費：99 元。', 'site.txt')
        self.store.detach_document(self.sid, second)
        trial_note = '若「搬運費」改成 2.125 元，只做一次試算。'
        trial = app.ask(self.sid, f'以正式結果 #{formal["id"]} 為準，{trial_note}')
        trial_receipt = self.receipt(trial)
        self.assertEqual(trial_receipt['formal_result']['exact'], '69/4')
        self.assertEqual(trial_receipt['trial_result']['exact'], '16')
        self.assertEqual(trial_receipt['plan']['documents'], saved['plan']['documents'])
        self.assertEqual(trial_receipt['plan']['action']['quote'], trial_note)
        pending = app.ask(self.sid, f'沿用正式結果 #{trial["id"]}，撤回「場務費」的正式值。')
        pending_receipt = self.receipt(pending)
        self.assertIsNone(pending_receipt['formal_result'])
        self.assertIsNone(pending_receipt['trial_result'])
        self.assertIn('搬運費」為 3.375 元', pending['content'])
        self.assertIn('請確認「場務費」', pending['content'])
        self.assertNotIn('12.125', pending['content'])
        self.assertNotIn('13.875', pending['content'])
        for mid in (formal['id'], pending['id']):
            with self.assertRaisesRegex(ValueError, '場務費'):
                app.ask(self.sid, f'沿用正式結果 #{mid}，{trial_note}')
        with self.assertRaisesRegex(ValueError, '場務費'):
            app.ask(self.sid, f'沿用正式結果 #{pending["id"]}，正式確認「搬運費」為 8 元。')
        self.assertEqual(self.store.messages(self.sid)[-1]['id'], pending['id'])
        restore_backup(create_backup(self.store.path)['path'], self.root / 'formal-restored')
        restored = Store(self.root / 'formal-restored' / 'assistant.sqlite3')
        for result in (original, formal, trial, pending):
            self.assertEqual(document_calculation.read(restored, result['id']),
                             document_calculation.read(self.store, result['id']))
        confirmed = DailyAssistant(restored, NoModel()).ask(
            self.sid, f'沿用正式結果 #{pending["id"]}，正式確認「場務費」為 14 元。')
        result = document_calculation.read(restored, confirmed['id'])
        self.assertEqual(result['formal_result']['exact'], '139/8')
        self.assertEqual(result['plan']['documents'], saved['plan']['documents'])
        self.assertEqual(document_calculation.read(restored, pending['id']), pending_receipt)

    def test_same_name_formal_fields_keep_distinct_document_rows_after_withdrawal(self):
        self.attach('存量：1.25 公斤。', 'main.txt')
        self.attach('存量：500 公克。', 'reserved.txt')
        app = DailyAssistant(self.store, NoModel())
        original = app.ask(self.sid, '文件問答：計算 [D1:L1] 的存量 減去 [D2:L1] 的存量，換算成 公克。'
                                    '假設 [D2:L1] 的存量改用 1 公斤，只做試算。')
        original_receipt = self.receipt(original)
        head = f'沿用文件試算 #{original["id"]}，核對正式更正與一次試算。\n'
        hypothesis = '若 [D2:L1] 的「存量」改用 0.625 公斤，只做一次試算。'
        with self.assertRaisesRegex(ValueError, r'\[D1:L1\].*\[D2:L1\]'):
            app.ask(self.sid, head + '正式把「存量」改成 2 公斤。' + hypothesis)
        formal = app.ask(self.sid, head + '正式把 [D1:L1] 的「存量」改成 2 公斤。' + hypothesis)
        first = self.receipt(formal)
        self.assertEqual(first['formal_result']['exact'], '1500')
        self.assertEqual(first['trial_result']['exact'], '1375')
        self.assertEqual(first['plan']['updates']['formal']['operand_index'], 0)
        self.assertEqual(first['plan']['updates']['trial']['operand_index'], 1)

        head = f'沿用正式結果 #{formal["id"]}，'
        with self.assertRaisesRegex(ValueError, r'\[D1:L1\].*\[D2:L1\]'):
            app.ask(self.sid, head + '撤回「存量」的正式值。')
        with self.assertRaisesRegex(ValueError, '與保存算式中的欄位不符'):
            app.ask(self.sid, head + '撤回 [D2:L2] 的「存量」的正式值。')
        pending = app.ask(self.sid, head + '撤回 [D1:L1] 的「存量」的正式值。')
        pending_receipt = self.receipt(pending)
        self.assertEqual(pending_receipt['formal_values'], [None, '500'])
        self.assertIn('請確認 [D1:L1] 的「存量」的正式值。', pending['content'])
        self.assertIn('仍確認 [D2:L1] 的「存量」為 500 公克。', pending['content'])
        with self.assertRaisesRegex(ValueError, r'待確認.*\[D1:L1\]'):
            app.ask(self.sid, f'沿用正式結果 #{pending["id"]}，正式確認 [D2:L1] 的「存量」為 0.875 公斤。')

        restore_backup(create_backup(self.store.path)['path'], self.root / 'by-source')
        restored = Store(self.root / 'by-source' / 'assistant.sqlite3')
        confirmed = DailyAssistant(restored, NoModel()).ask(
            self.sid, f'沿用正式結果 #{pending["id"]}，正式確認「存量」為 0.875 公斤。')
        confirmed_receipt = document_calculation.read(restored, confirmed['id'])
        self.assertEqual(confirmed_receipt['formal_result']['exact'], '375')
        self.assertEqual(confirmed_receipt['formal_values'], ['875', '500'])
        self.assertEqual(document_calculation.read(restored, original['id']), original_receipt)
        self.assertEqual(document_calculation.read(restored, pending['id']), pending_receipt)

    def test_formal_same_name_fields_in_one_document_match_line_not_document(self):
        self.attach('維護費：12 元。\n維護費：12 元。', 'costs.txt')
        app = DailyAssistant(self.store, NoModel())
        original = app.ask(self.sid, '文件問答：計算 [D1:L1] 的維護費 加上 [D1:L2] 的維護費，單位為元。'
                                    '假設 [D1:L1] 的維護費改為 100 元，只做試算。')
        formal = app.ask(self.sid, f'沿用文件試算 #{original["id"]}，核對正式更正與一次試算。\n'
                                   '正式把 [D1:L2] 的「維護費」改成 20 元。假如 [D1:L1] 的「維護費」改成 5 元。')
        self.attach('維護費：600 元。\n維護費：800 元。', 'costs.txt')
        continued = app.ask(self.sid, f'以正式結果 #{formal["id"]} 為準，若 [D1:L2] 的「維護費」改為 3 元，只做一次試算。')
        receipt = self.receipt(continued)
        self.assertEqual(receipt['plan']['action']['operand_index'], 1)
        self.assertEqual(receipt['plan']['values'], ['12', '20'])
        self.assertEqual(receipt['formal_result']['exact'], '32')
        self.assertEqual(receipt['trial_result']['exact'], '15')
        self.assertEqual(receipt['plan']['documents'], self.receipt(original)['plan']['documents'])

    def test_spoken_confirmation_completes_only_unique_pending_quantity(self):
        self.attach('庫存：21.5 公斤。', 'upper.txt')
        self.attach('庫存：3.5 公斤。', 'lower.txt')
        app = DailyAssistant(self.store, NoModel())
        original = app.ask(self.sid, '文件問答：計算 [D1:L1] 的庫存 減去 [D2:L1] 的庫存，單位為公斤。'
                                    '假設 [D2:L1] 的庫存改為 4 公斤，只做試算。')
        formal = app.ask(self.sid, f'沿用文件試算 #{original["id"]}，核對正式更正與一次試算。\n'
                                   '正式把 [D1:L1] 的「庫存」改為 20 公斤。若 [D2:L1] 的「庫存」改為 6 公斤。')
        pending = app.ask(self.sid, f'沿用正式結果 #{formal["id"]}，撤回 [D2:L1] 的「庫存」 的正式值。')
        note = '這個量補 7.125 公斤，幫我把差額接著算完。'
        before = self.receipt(pending)
        for rejected in ('有人提議這個量補 7.125 公斤。', '這個量補 7.125 公斤或 9 公斤。',
                         '這個量補 7.125 公尺，幫我把差額接著算完。'):
            with self.subTest(rejected=rejected), self.assertRaises(ValueError):
                app.ask(self.sid, f'沿用正式結果 #{pending["id"]}，{rejected}')
        self.assertEqual(self.store.messages(self.sid)[-1]['id'], pending['id'])
        answer = app.ask(self.sid, f'以正式結果 #{pending["id"]} 為準，{note}')
        receipt = self.receipt(answer)
        self.assertEqual(receipt['plan']['action']['quote'], note)
        self.assertEqual(receipt['formal_result']['exact'], '103/8')
        self.assertEqual(receipt['formal_values'], ['20', '7.125'])
        self.assertEqual(document_calculation.read(self.store, pending['id']), before)

        first = app.ask(self.sid, f'沿用正式結果 #{answer["id"]}，撤回 [D1:L1] 的「庫存」的正式值。')
        second = app.ask(self.sid, f'沿用正式結果 #{first["id"]}，撤回 [D2:L1] 的「庫存」的正式值。')
        with self.assertRaisesRegex(ValueError, r'\[D1:L1\].*\[D2:L1\]'):
            app.ask(self.sid, f'以正式結果 #{second["id"]} 為準，{note}')
        self.assertEqual(self.store.messages(self.sid)[-1]['id'], second['id'])
        restored_path = self.root / 'spoken-confirmation'
        restore_backup(create_backup(self.store.path)['path'], restored_path)
        restored = Store(restored_path / 'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, answer['id']), receipt)

    def test_spoken_quantity_uses_adjacent_pending_receipt_and_survives_restore(self):
        self.attach('箱數：19 箱。', 'morning.txt')
        self.attach('箱數：9 箱。', 'evening.txt')
        app = DailyAssistant(self.store, NoModel())
        original = app.ask(self.sid, '文件問答：計算 [D1:L1] 的箱數 加上 [D2:L1] 的箱數，單位為箱。'
                                    '假設 [D2:L1] 的箱數改為 2 箱，只做試算。')
        formal = app.ask(self.sid, f'沿用文件試算 #{original["id"]}，核對正式更正與一次試算。\n'
                                   '正式把 [D1:L1] 的「箱數」改為 17 箱。若 [D2:L1] 的「箱數」改為 4 箱。')
        pending = app.ask(self.sid, f'沿用正式結果 #{formal["id"]}，撤回 [D2:L1] 的「箱數」的正式值。')
        question = '待補的那欄填上 11 箱，請把合計再算完。'
        answer = app.ask(self.sid, question)
        receipt = self.receipt(answer)
        self.assertEqual(receipt['formal_result']['exact'], '28')
        self.assertEqual(receipt['plan']['request'], question)
        self.assertEqual(receipt['plan']['formal_source']['answer_id'], pending['id'])
        second = app.ask(self.sid, f'沿用正式結果 #{answer["id"]}，撤回 [D1:L1] 的「箱數」的正式值。')
        app.ask(self.sid, '請計算 20+2。')
        unrelated = self.store.messages(self.sid)[-1]['id']
        with self.assertRaisesRegex(ValueError, '指出要接續的正式結果'):
            app.ask(self.sid, question)
        with self.assertRaisesRegex(ValueError, '待補的正式結果已變更'):
            app.ask(self.sid, question, expected_formal_pending={'id': second['id']})
        self.assertEqual(self.store.messages(self.sid)[-1]['id'], unrelated)
        explicit = app.ask(self.sid, f'沿用正式結果 #{second["id"]}，{question}')
        self.assertEqual(self.receipt(explicit)['formal_result']['exact'], '22')

        third = app.ask(self.sid, f'沿用正式結果 #{explicit["id"]}，撤回 [D1:L1] 的「箱數」的正式值。')
        fourth = app.ask(self.sid, f'沿用正式結果 #{third["id"]}，撤回 [D2:L1] 的「箱數」的正式值。')
        with self.assertRaisesRegex(ValueError, r'\[D1:L1\].*\[D2:L1\]'):
            app.ask(self.sid, question)
        self.assertEqual(self.store.messages(self.sid)[-1]['id'], fourth['id'])

        restored_path = self.root / 'adjacent-formal-restore'
        restore_backup(create_backup(self.store.path)['path'], restored_path)
        restored = Store(restored_path / 'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, answer['id']), receipt)
        self.assertEqual(document_calculation.read(restored, fourth['id']), self.receipt(fourth))

    def test_named_formal_work_keeps_older_work_separate_and_reads_the_archived_trial(self):
        self.attach('箱數：19 箱。', '晨班一線.txt')
        self.attach('箱數：9 箱。', '共用清單.txt')
        self.attach('箱數：65 箱。', '晚班二線.txt')
        app = DailyAssistant(self.store, NoModel())

        def formal(document, count):
            question = (f'文件問答：計算 [{document}:L1] 的箱數 加上 [D2:L1] 的箱數，單位為箱。'
                        '假設 [D2:L1] 的箱數改為 2 箱，只做試算。')
            original = app.ask(self.sid, question)
            return app.ask(self.sid, f'沿用文件試算 #{original["id"]}，核對正式更正與一次試算。\n'
                           f'正式把 [{document}:L1] 的「箱數」改為 {count} 箱。若 [D2:L1] 的「箱數」改為 4 箱。')

        first, second = formal('D1', 17), formal('D3', 60)
        note = '撤回 [D1:L1] 的「箱數」的正式值。'
        with self.assertRaisesRegex(ValueError, rf'#{second["id"]}、#{first["id"]}'):
            app.ask(self.sid, f'沿用「共用清單」的工作，{note}')
        self.assertEqual(self.store.messages(self.sid)[-1]['id'], second['id'])
        pending = app.ask(self.sid, f'沿用「晨班一線」的工作，{note}')
        pending_receipt = self.receipt(pending)
        self.assertEqual(pending_receipt['schema'], mixed_trial.NAMED_FOLLOWUP_RECEIPT)
        self.assertEqual(pending_receipt['plan']['root_answer_id'], first['id'])
        self.assertIsNone(pending_receipt['formal_values'][0])
        confirmed = app.ask(self.sid, '待補的那欄填上 31 箱，請把合計再算完。')
        confirmed_receipt = self.receipt(confirmed)
        self.assertEqual(confirmed_receipt['plan']['formal_source']['answer_id'], pending['id'])
        self.assertEqual(confirmed_receipt['formal_result']['exact'], '40')
        self.assertEqual(self.receipt(second)['formal_result']['exact'], '69')

        history = f'只查正式結果 #{first["id"]} 當時的一次試算。'
        archived = app.ask(self.sid, history)
        proof = self.receipt(archived)
        self.assertEqual(proof['schema'], mixed_trial.TRIAL_READ_RECEIPT)
        self.assertEqual(proof['plan']['saved_trial']['exact'], '21')
        self.assertIn('21 箱', archived['content'])
        latest = app.ask(self.sid, '沿用「晨班一線.txt」的工作，若 [D2:L1] 的「箱數」改為 4 箱，只做一次試算。')
        self.assertEqual(self.receipt(latest)['plan']['formal_source']['answer_id'], confirmed['id'])
        self.assertEqual(self.receipt(latest)['trial_result']['exact'], '35')
        newer = app.ask(self.sid, '沿用「晨班一線」的工作，撤回 [D2:L1] 的「箱數」的正式值。')
        self.assertIsNone(self.receipt(newer)['formal_result'])
        former_trial = app.ask(self.sid, f'只查正式結果 #{latest["id"]} 當時的一次試算。')
        self.assertEqual(self.receipt(former_trial)['plan']['saved_trial']['exact'], '35')

        different = self.store.new_session()
        with self.assertRaisesRegex(ValueError, '本對話'):
            app.ask(different, history)
        with self.assertRaisesRegex(ValueError, '本對話'):
            app.ask(different, f'沿用「晨班一線」的工作，{note}')
        self.assertEqual(self.store.messages(different), [])
        folder = self.root / 'formal-work-restored'
        restore_backup(create_backup(self.store.path)['path'], folder)
        restored = Store(folder / 'assistant.sqlite3')
        for result in (first, second, pending, confirmed, archived, latest, newer, former_trial):
            self.assertEqual(document_calculation.read(restored, result['id']), self.receipt(result))

    def test_confirmed_formal_reference_does_not_follow_proposals_or_cross_work_boundaries(self):
        self.attach('用量：19 公斤。', '音響纜線.txt')
        self.attach('用量：9 公斤。', '共用用量.txt')
        self.attach('用量：65 公斤。', '光學平台.txt')
        app = DailyAssistant(self.store, NoModel())

        def seed(document, count):
            original = app.ask(self.sid, f'文件問答：計算 [{document}:L1] 的用量 加上 [D2:L1] 的用量，單位為公斤。'
                               '假設 [D2:L1] 的用量改為 2 公斤，只做試算。')
            return app.ask(self.sid, f'沿用文件試算 #{original["id"]}，核對正式更正與一次試算。\n'
                           f'正式把 [{document}:L1] 的「用量」改為 {count} 公斤。若 [D2:L1] 的「用量」改為 4 公斤。')

        def apply(question, kind):
            receipt = self.receipt(app.ask(self.sid, question))
            self.assertEqual(receipt['plan']['action']['kind'], kind)
            return receipt

        cancellation = '那筆先取消，現在可以交單嗎？'
        first = seed('D1', 17)
        binding = apply('我確認『那筆』指 [D1:L1] 的「用量」正式值。', 'bind_formal')
        self.assertEqual(binding['plan']['root_answer_id'], first['id'])
        quoted = app.ask(self.sid, f'請逐字讀回這句引文「{cancellation}」。')
        self.assertEqual(quoted['content'], cancellation)
        self.assertFalse(chat_transcription.read(self.store, quoted['id'])['model_called'])
        self.store.add_message(self.sid, 'assistant', '我建議把那筆改指「共用用量」。')
        self.store.add_message(self.sid, 'user', '有人提議改指試算，但先保留現有指代。')

        second = seed('D3', 60)
        unresolved = apply(cancellation, 'clarify_source')
        self.assertEqual(unresolved['plan']['root_answer_id'], second['id'])
        apply(f'我確認「那筆」指一次試算 #{second["id"]}。', 'bind_trial')
        only_trial = apply(cancellation, 'cancel_trial')
        self.assertIn('目前正式結果為 69 公斤', only_trial['output'])
        self.assertNotIn('formal_values', only_trial)
        historical = app.ask(self.sid, f'只查正式結果 #{second["id"]} 當時的一次試算。')
        self.assertEqual(self.receipt(historical)['plan']['saved_trial']['exact'], '64')
        apply(cancellation, 'clarify_source')

        older = apply(f'沿用「音響纜線」的工作，{cancellation}', 'withdraw')
        self.assertEqual(older['plan']['root_answer_id'], first['id'])
        self.assertEqual(older['formal_values'], [None, '9'])
        confirmed = app.ask(self.sid, '待補的那欄填上 17 公斤，請把合計再算完。')
        self.assertEqual(self.receipt(confirmed)['formal_result']['exact'], '26')
        apply(cancellation, 'clarify_source')
        apply('我確認『那筆』改指 [D1:L1] 的「用量」正式值。', 'bind_formal')
        apply('我撤回『那筆』的指代。', 'clear')
        apply(cancellation, 'clarify_source')

        separate = self.store.new_session()
        result = self.receipt(app.ask(separate, cancellation))
        self.assertEqual(result['plan']['action']['kind'], 'clarify_work')
        self.assertEqual(result['plan']['documents'], {'catalog': [], 'excerpts': []})
        restored_path = self.root / 'restored-formal-references'
        restore_backup(create_backup(self.store.path)['path'], restored_path)
        restored = Store(restored_path / 'assistant.sqlite3')
        saved = [row for row in self.store.messages(self.sid) if row['role'] == 'assistant' and row['id'] != quoted['id']]
        for row in saved:
            self.assertEqual(document_calculation.read(restored, row['id']),
                             document_calculation.read(self.store, row['id']))

    def test_short_original_followup_uses_only_the_adjacent_scenario_and_actual_values(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        second = self.attach('乙重量為4公斤。', 'b.txt')
        formula = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        question = formula + '假設 [D2:L1] 的乙重量改用 7 公斤。'
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        scenario = app.ask(self.sid, question)
        self.assertEqual(self.receipt(scenario)['scenario']['result']['exact'], '5')
        self.attach('乙重量為 99 公斤。', 'unrelated.txt')
        result = app.ask(self.sid, '用文件原值重算。')
        receipt = self.receipt(result)
        self.assertEqual(receipt['schema'], document_calculation.ORIGINAL_RECEIPT)
        self.assertEqual(receipt['plan']['scenario_source']['answer_id'], scenario['id'])
        self.assertEqual(receipt['plan']['base']['request'], formula)
        self.assertEqual(receipt['result']['exact'], '8')
        self.assertEqual([value['value'] for value in receipt['observations']], ['12', '4'])
        self.assertEqual(result['document_count'], 2)
        self.assertIn(f'文件試算回答 #{scenario["id"]}', document_calculation.describe(receipt))
        self.store.detach_document(self.sid, second)
        self.assertEqual(document_calculation.read(self.store, result['id']), receipt)

    def test_short_original_followup_requires_the_same_scope_and_live_references(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        second = self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = Assistant(self.store, NoModel())
        app.ask(self.sid, question)
        with self.assertRaisesRegex(ValueError, '緊接在文件試算回答後'):
            app.ask(self.store.new_session(), '用文件原值重算。')
        self.store.detach_document(self.sid, second)
        with self.assertRaisesRegex(ValueError, '引用行已變更'):
            app.ask(self.sid, '用文件原值重算。')
        missing = app.ask(self.sid, question)
        original = self.receipt(app.ask(self.sid, '回到文件原值重算。'))
        self.assertEqual(original['plan']['scenario_source']['answer_id'], missing['id'])
        self.assertIsNone(original['result'])
        self.assertIn('缺少可用的乙重量', original['output'])
        app.ask(self.sid, question)
        self.assertEqual(app.ask(self.sid, '計算 2 + 2，只回答整數。')['content'], '4')
        with self.assertRaisesRegex(ValueError, '緊接在文件試算回答後'):
            app.ask(self.sid, '用文件原值重算。')
        app.ask(self.sid, question)
        begin = answer_runs.begin

        def begin_after_topic_change(*args, **kwargs):
            self.store.add_message(self.sid, 'user', '先談另一件事。')
            return begin(*args, **kwargs)

        with patch.object(answer_runs, 'begin', side_effect=begin_after_topic_change), self.assertRaises(EngineError) as stopped:
            app.ask(self.sid, '用文件原值重算。')
        self.assertEqual(stopped.exception.code, 'document_calculation_invalid')
        with self.assertRaisesRegex(ValueError, '緊接在文件試算回答後'):
            app.retry(self.sid)

    def test_short_original_followup_retry_restore_and_origin_verification(self):
        self.attach('甲時長為1秒。', 'a.txt')
        self.attach('乙時長為1分鐘。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲時長 加上 [D2:L1] 的乙時長，換算成分鐘。'
                    '假設 [D1:L1] 的甲時長改用 2 秒。')
        app = Assistant(self.store, NoModel())
        app.ask(self.sid, question)
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, '請依文件原值重新計算。')
        result = app.retry(self.sid)
        receipt = self.receipt(result)
        self.assertEqual(receipt['result']['exact'], '61/60')
        bundle = create_backup(self.store.path, self.root/'original.paibackup')
        restore_backup(bundle['path'], self.root/'restored')
        restored = Store(self.root/'restored'/'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), receipt)
        with restored.connect() as db:
            saved = restored.answer_context(result['id'])
            saved[document_calculation.FIELD]['plan']['scenario_source']['sha256'] = '0' * 64
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?',
                                            (result['run_id'],)).fetchone()[0])
            initial[document_calculation.FIELD] = saved[document_calculation.FIELD]['plan']
            db.execute('UPDATE answer_contexts SET payload=? WHERE message_id=?', (json.dumps(saved), result['id']))
            db.execute('UPDATE answer_runs SET context_json=? WHERE id=?', (json.dumps(initial), result['run_id']))
        with self.assertRaisesRegex(ValueError, '上一則試算的算式或來源'):
            document_calculation.read(restored, result['id'])
        with self.assertRaisesRegex(ValueError, '上一則試算的算式或來源'):
            create_backup(restored.path, self.root/'tampered-original.paibackup')

    def test_explicit_original_source_selects_an_earlier_scenario_even_after_a_newer_one(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        earlier = app.ask(self.sid, question)
        later = app.ask(self.sid, question.replace('減去', '加上'))
        self.assertEqual(self.receipt(later)['result']['exact'], '16')
        request = f'用文件試算回答 #{earlier["id"]} 的原值重算。'
        result = self.receipt(app.ask(self.sid, request))
        self.assertEqual(result['schema'], document_calculation.EXPLICIT_ORIGINAL_RECEIPT)
        self.assertEqual(result['plan']['scenario_source']['answer_id'], earlier['id'])
        self.assertEqual(result['plan']['request'], request)
        self.assertEqual(result['result']['exact'], '8')
        self.assertIn('依你指定的', document_calculation.describe(result))
        latest_request = f'依文件試算回答 #{later["id"]} 的文件原值重新計算。'
        self.assertEqual(self.receipt(app.ask(self.sid, latest_request))['result']['exact'], '16')
        self.store.add_message(self.sid, 'assistant', '依文件原值\n尚未核對的文字')
        self.assertEqual(document_calculation.scenario_ids(self.store, self.store.messages(self.sid)),
                         {earlier['id'], later['id']})

    def test_explicit_original_source_rejects_wrong_session_type_and_reference_state(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        second = self.attach('乙重量為4公斤。', 'b.txt')
        formula = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        app = Assistant(self.store, NoModel())
        normal = app.ask(self.sid, formula)
        scenario = app.ask(self.sid, formula + '假設 [D2:L1] 的乙重量改用 7 公斤。')
        request = f'用文件試算回答 #{scenario["id"]} 的原值重算。'
        foreign = self.store.new_session()
        for sid, query in ((self.sid, request.replace(f'#{scenario["id"]}', f'#{normal["id"]}')),
                           (foreign, request), (self.sid, '用文件試算回答 #9999999999999999999999 的原值重算。')):
            with self.subTest(sid=sid, query=query), self.assertRaisesRegex(ValueError, '可核對的文件試算回答'):
                app.ask(sid, query)
        with self.assertRaisesRegex(ValueError, '可核對的文件試算回答'):
            document_calculation.capture_original(self.store, self.sid, request, before=scenario['id'])
        self.store.detach_document(self.sid, second)
        with self.assertRaisesRegex(ValueError, '引用行已變更'):
            app.ask(self.sid, request)

    def test_explicit_original_source_survives_retry_restore_and_rechecks_parent_delivery(self):
        self.attach('甲時長為1秒。', 'a.txt')
        self.attach('乙時長為1分鐘。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲時長 加上 [D2:L1] 的乙時長，換算成分鐘。'
                    '假設 [D1:L1] 的甲時長改用 2 秒。')
        app = Assistant(self.store, NoModel())
        scenario = app.ask(self.sid, question)
        app.ask(self.sid, '計算 2 + 2，只回答整數。')
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, f'用文件試算回答 #{scenario["id"]} 的原值重算。')
        result = app.retry(self.sid)
        receipt = self.receipt(result)
        self.assertEqual(receipt['result']['exact'], '61/60')
        bundle = create_backup(self.store.path, self.root/'named-source.paibackup')
        restore_backup(bundle['path'], self.root/'restored')
        restored = Store(self.root/'restored'/'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), receipt)
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('已改動的試算', scenario['id']))
        with self.assertRaisesRegex(ValueError, '來源或結果'):
            document_calculation.read(restored, result['id'])

    def test_remapped_original_refreshes_the_same_document_id_without_reusing_the_hypothesis(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        second = self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        source = app.ask(self.sid, question)
        self.assertEqual(self.attach('乙重量為9公斤。', 'b.txt'), second)
        head = f'用文件試算回答 #{source["id"]} 的原值重算'
        with self.assertRaisesRegex(ValueError, '引用行已變更'):
            app.ask(self.sid, head + '。')
        result = self.receipt(app.ask(self.sid, head + '，重新讀取 D2 第1行。'))
        self.assertEqual(result['schema'], document_calculation.REMAPPED_ORIGINAL_RECEIPT)
        self.assertEqual(result['plan']['remaps'], [dict(old='[D2:L1]', new='[D2:L1]')])
        self.assertEqual(result['result']['exact'], '3')
        self.assertEqual(result['observations'][1]['value'], '9')
        self.assertIn('本次引用的算式', document_calculation.describe(result))
        old = self.receipt(source)
        self.assertEqual(old['result']['exact'], '8')
        self.assertEqual(old['scenario']['result']['exact'], '5')
        self.assertNotEqual(old['observations'][1]['sha256'], result['observations'][1]['sha256'])

    def test_remapped_original_converts_two_new_lines_and_pins_them_on_retry_and_restore(self):
        self.attach('甲時長為1秒。', 'a.txt')
        self.attach('乙時長為1分鐘。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲時長 加上 [D2:L1] 的乙時長，換算成分鐘。'
                    '假設 [D1:L1] 的甲時長改用 2 秒。')
        app = Assistant(self.store, NoModel())
        source = app.ask(self.sid, question)
        self.attach('甲時長為3秒。', 'new-a.txt')
        self.attach('乙時長為2分鐘。', 'new-b.txt')
        self.store.detach_document(self.sid, 1)
        self.store.detach_document(self.sid, 2)
        followup = (f'用文件試算回答 #{source["id"]} 的原值重算，'
                    '將 [D1:L1] 換成 [D3:L1]，將 [D2:L1] 換成 [D4:L1]。')
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, followup)
        result = app.retry(self.sid)
        receipt = self.receipt(result)
        self.assertEqual(receipt['result']['exact'], '41/20')
        self.assertEqual([item['citation'] for item in result['citation_checks']], ['[D3:L1]', '[D4:L1]'])
        bundle = create_backup(self.store.path, self.root/'remapped.paibackup')
        restore_backup(bundle['path'], self.root/'restored')
        restored = Store(self.root/'restored'/'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), receipt)
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, followup)
        self.attach('乙時長為3分鐘。', 'new-b.txt')
        with self.assertRaisesRegex(ValueError, '試算來源已變更'):
            app.retry(self.sid)

    def test_remapped_original_refuses_collisions_implicit_changes_and_wrong_field_values(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = Assistant(self.store, NoModel())
        source = app.ask(self.sid, question)
        head = f'用文件試算回答 #{source["id"]} 的原值重算，'
        with self.assertRaisesRegex(ValueError, '兩個來源行須不同'):
            app.ask(self.sid, head + '將 [D2:L1] 換成 [D1:L1]。')
        with self.assertRaisesRegex(ValueError, '原算式中的引用行'):
            app.ask(self.sid, head + '重新讀取 [D9:L1]。')
        self.attach('丙重量為9公斤。', 'new-b.txt')
        self.store.detach_document(self.sid, 2)
        followup = head + '將 [D2:L1] 換成 [D3:L1]。'
        result = self.receipt(app.ask(self.sid, followup))
        self.assertIsNone(result['result'])
        self.assertNotIn('[D3:L1]', result['output'])
        self.assertIn('乙重量（D3 第1行）', result['output'])
        self.store.detach_document(self.sid, 1)
        with self.assertRaisesRegex(ValueError, '未指定換行的引用已變更'):
            app.ask(self.sid, followup)

    def test_scenario_comparison_distinguishes_document_versions_even_without_current_imports(self):
        first_doc = self.attach('甲重量為十二公斤。', 'a.txt')
        second_doc = self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        first = app.ask(self.sid, question)
        self.assertEqual(self.attach('乙重量為9公斤。', 'b.txt'), second_doc)
        second = app.ask(self.sid, question)
        self.store.detach_document(self.sid, first_doc)
        self.store.detach_document(self.sid, second_doc)
        result = app.ask(self.sid, f'比較文件試算回答 #{first["id"]} 和 #{second["id"]}。')
        receipt = self.receipt(result)
        self.assertEqual(receipt['schema'], document_calculation.COMPARISON_RECEIPT)
        self.assertEqual([row['exact'] for row in receipt['originals']], ['8', '3'])
        self.assertEqual([row['exact'] for row in receipt['hypotheticals']], ['5', '5'])
        self.assertEqual(receipt['original_delta']['exact'], '-5')
        self.assertEqual(receipt['scenario_delta']['exact'], '0')
        self.assertEqual(receipt['source_versions'], ['same', 'different'])
        self.assertEqual(result['citation_checks'], [])
        sources = document_calculation.describe_comparison_sources(receipt)
        self.assertIn('乙重量為4公斤。', sources)
        self.assertIn('乙重量為9公斤。', sources)

    def test_scenario_comparison_separates_missing_actual_values_and_incompatible_formulas(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = Assistant(self.store, NoModel())
        first = app.ask(self.sid, question)
        second = app.ask(self.sid, question.replace('7 公斤', '5 公斤'))
        third = app.ask(self.sid, question.replace('減去', '加上'))
        similar = self.receipt(app.ask(self.sid, f'比較文件試算回答 #{second["id"]} 與 #{first["id"]}。'))
        self.assertEqual(similar['originals'], [None, None])
        self.assertIsNone(similar['original_delta'])
        self.assertEqual(similar['scenario_delta']['exact'], '-2')
        self.assertEqual(similar['source_versions'], ['same', 'missing'])
        other = self.receipt(app.ask(self.sid, f'比較文件試算回答 #{first["id"]} 及 #{third["id"]}。'))
        self.assertFalse(other['compatible'])
        self.assertIsNone(other['scenario_delta'])
        self.assertIn('請選用相同算式比較差額', other['output'])

    def test_scenario_comparison_retries_restores_and_rechecks_both_named_sources(self):
        self.attach('甲時長為1秒。', 'a.txt')
        self.attach('乙時長為1分鐘。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲時長 加上 [D2:L1] 的乙時長，換算成分鐘。'
                    '假設 [D1:L1] 的甲時長改用 2 秒。')
        app = Assistant(self.store, NoModel())
        first = app.ask(self.sid, question)
        second = app.ask(self.sid, question.replace('2 秒', '3 秒').replace('換算成分鐘', '換算成秒'))
        request = f'比較文件試算回答 #{second["id"]} 和 #{first["id"]}。'
        with self.assertRaisesRegex(ValueError, '兩個不同的文件試算回答'):
            app.ask(self.sid, request.replace(f'和 #{first["id"]}', f'和 #{second["id"]}'))
        with self.assertRaisesRegex(ValueError, '可核對的文件試算回答'):
            app.ask(self.store.new_session(), request)
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, request)
        result = app.retry(self.sid)
        receipt = self.receipt(result)
        self.assertEqual(receipt['comparison_factor'], '60')
        self.assertEqual(receipt['scenario_delta']['exact'], '-1')
        bundle = create_backup(self.store.path, self.root/'compare.paibackup')
        restore_backup(bundle['path'], self.root/'restored')
        restored = Store(self.root/'restored'/'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), receipt)
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('已改動的試算', second['id']))
        with self.assertRaisesRegex(ValueError, '來源或結果'):
            document_calculation.read(restored, result['id'])

    def test_scenario_search_matches_scoped_equivalent_quantities_and_saved_versions(self):
        first_doc = self.attach('甲重量為十二公斤。', 'a.txt')
        second_doc = self.attach('乙重量為4公斤。', 'b.txt')
        formula = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，換算成公斤。'
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        first = app.ask(self.sid, formula + '假設 [D2:L1] 的乙重量改用 7 公斤。')
        self.assertEqual(self.attach('乙重量為9公斤。', 'b.txt'), second_doc)
        second = app.ask(self.sid, formula + '假設 [D2:L1] 的乙重量改用 7000 公克。')
        app.ask(self.sid, formula + '假設 [D1:L1] 的甲重量改用 7 公斤。')
        app.ask(self.sid, formula + '假設 [D2:L1] 的乙重量改用 7 公克。')
        self.store.detach_document(self.sid, first_doc)
        self.store.detach_document(self.sid, second_doc)
        question = '查文件試算紀錄，來源 D2，假設 [D2:L1] 的乙重量為七公斤。'
        search = self.receipt(app.ask(self.sid, question))
        self.assertEqual(search['schema'], document_calculation.SCENARIO_SEARCH_RECEIPT)
        matches = search['plan']['matches']
        self.assertEqual([row['answer_id'] for row in matches], [second['id'], first['id']])
        self.assertEqual([row['hypothesis']['value'] for row in matches], ['7000', '7'])
        self.assertNotEqual(matches[0]['references'][1]['sha256'], matches[1]['references'][1]['sha256'])
        comparison = self.receipt(app.ask(self.sid, f'比較文件試算回答 #{first["id"]} 和 #{second["id"]}。'))
        self.assertEqual(comparison['original_delta']['exact'], '-5')

    def test_scenario_search_handles_limits_missing_sources_and_corrupt_or_foreign_candidates(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        formula = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        question = formula + '假設 [D2:L1] 的乙重量改用 7 公斤。'
        app = Assistant(self.store, NoModel())
        app.ask(self.sid, question)
        app.ask(self.sid, question)
        newest = app.ask(self.sid, question)
        broken = app.ask(self.sid, question)
        with self.store.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('遭改動的試算', broken['id']))
        lookup = '查文件試算紀錄，引用 [D2:L1]。'
        with patch.object(document_calculation, 'SCENARIO_SEARCH_SCAN', 3), patch.object(document_calculation, 'SCENARIO_SEARCH_RESULTS', 1):
            result = self.receipt(app.ask(self.sid, lookup))
            plan = result['plan']
            self.assertEqual(plan['match_count'], 2)
            self.assertTrue(plan['limited'])
            self.assertEqual(plan['checked'][0], dict(answer_id=broken['id'], sha256=None))
            self.assertEqual([row['answer_id'] for row in plan['matches']], [newest['id']])
            self.assertIn('D2 第1行（來源待核對）', result['output'])
        self.assertEqual(self.receipt(app.ask(self.store.new_session(), lookup))['plan']['matches'], [])
        self.assertIsNone(document_calculation._parse_scenario_search(lookup + '然後刪除文件。'))

    def test_scenario_search_retry_restore_and_historical_boundary(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = Assistant(self.store, NoModel())
        first = app.ask(self.sid, question)
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, '查文件試算紀錄，引用 [D2:L1]。')
        result = app.retry(self.sid)
        search = self.receipt(result)
        self.assertEqual([row['answer_id'] for row in search['plan']['matches']], [first['id']])
        app.ask(self.sid, question)
        bundle = create_backup(self.store.path, self.root/'search.paibackup')
        restore_backup(bundle['path'], self.root/'restored')
        restored = Store(self.root/'restored'/'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), search)
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('遭改動的試算', first['id']))
        with self.assertRaisesRegex(ValueError, '當時保存的試算來源'):
            document_calculation.read(restored, result['id'])

    def test_scenario_ordinals_view_archived_sources_and_recalculate_only_with_current_sources(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        second_doc = self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        first = app.ask(self.sid, question)
        app.ask(self.sid, question.replace('減去', '加上'))
        lookup = '查文件試算紀錄，引用 [D2:L1]。'
        app.ask(self.sid, lookup)
        original = self.receipt(app.ask(self.sid, '用第二個的文件原值重算。'))
        self.assertEqual(original['plan']['selected'], [first['id']])
        self.assertEqual(original['action_receipt']['result']['exact'], '8')
        search = app.ask(self.sid, lookup)
        self.store.detach_document(self.sid, second_doc)
        with self.assertRaisesRegex(ValueError, '引用行已變更'):
            app.ask(self.sid, '用第二個的文件原值重算。')
        viewed = self.receipt(app.ask(self.sid, '看第 ２ 筆。'))
        self.assertEqual(viewed['schema'], document_calculation.SCENARIO_SELECTION_RECEIPT)
        self.assertEqual(viewed['plan']['search_source']['answer_id'], search['id'])
        self.assertEqual(viewed['plan']['selected'], [first['id']])
        self.assertEqual(viewed['action_receipt']['scenario']['result']['exact'], '5')
        self.assertIn('該回答當時的文件版本', viewed['output'])

    def test_scenario_ordinals_compare_in_request_order_and_keep_other_list_routes(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = DailyAssistant(self.store, NoModel(), default_chat=True)
        first = app.ask(self.sid, question)
        second = app.ask(self.sid, question.replace('7 公斤', '5 公斤'))
        app.ask(self.sid, '查文件試算紀錄，引用 [D2:L1]。')
        with self.assertRaisesRegex(ValueError, '兩個不同的文件試算回答'):
            app.ask(self.sid, '比較第二個和第二個。')
        comparison = self.receipt(app.ask(self.sid, '比較第二個和第一個。'))
        self.assertEqual(comparison['plan']['selected'], [first['id'], second['id']])
        self.assertEqual(comparison['action_receipt']['scenario_delta']['exact'], '2')
        other = self.store.new_session()
        app.ask(other, '要挑背包。白袋：90 元、4 公斤；棕袋：130 元、2 公斤。'
                       '預算最多 150 元。合格者挑最輕。只回答名稱。')
        app.ask(other, '列出方案清單。')
        result = app.ask(other, '第二個。')
        self.assertIn('棕袋', result['content'])
        self.assertIsNone(document_calculation.read(self.store, result['id']))

    def test_scenario_ordinals_restore_and_reject_stale_or_changed_lists(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = ('文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
                    '假設 [D2:L1] 的乙重量改用 7 公斤。')
        app = Assistant(self.store, NoModel())
        first = app.ask(self.sid, question)
        search = app.ask(self.sid, '查文件試算紀錄，引用 [D2:L1]。')
        with self.assertRaisesRegex(ValueError, '實際列出 1 筆'):
            app.ask(self.sid, '第二個。')
        with patch.object(answer_runs, 'finish', side_effect=EngineError('停止', 'cancelled')), self.assertRaises(EngineError):
            app.ask(self.sid, '第一個。')
        result = app.retry(self.sid)
        proof = self.receipt(result)
        self.assertEqual(proof['plan']['selected'], [first['id']])
        with self.assertRaisesRegex(ValueError, '緊接在文件試算查詢清單'):
            app.ask(self.sid, '文件試算清單的第一個。')
        bundle = create_backup(self.store.path, self.root/'ordinal.paibackup')
        restore_backup(bundle['path'], self.root/'restored')
        restored = Store(self.root/'restored'/'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, result['id']), proof)
        with restored.connect() as db:
            db.execute('UPDATE messages SET content=? WHERE id=?', ('遭改動的查詢清單', search['id']))
        with self.assertRaisesRegex(ValueError, '來源或結果'):
            document_calculation.read(restored, result['id'])

    def test_receipt_rejects_changed_citations_and_saved_operands(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        result = Assistant(self.store, NoModel()).ask(self.sid, question)
        context = self.store.answer_context(result['id'])
        with self.store.connect() as db:
            db.execute("UPDATE answer_checks SET payload='[]' WHERE message_id=?", (result['id'],))
        with self.assertRaisesRegex(ValueError, '引用檢查'):
            document_calculation.read(self.store, result['id'])
        context[document_calculation.FIELD]['observations'][0]['value'] = '20'
        with self.store.connect() as db:
            db.execute('UPDATE answer_contexts SET payload=? WHERE message_id=?', (json.dumps(context), result['id']))
        with self.assertRaisesRegex(ValueError, '來源或結果'):
            create_backup(self.store.path, self.root / 'tampered.paibackup')

    def test_mixed_requests_and_raw_measurement_still_use_model(self):
        class Observer:
            def answer(self, prompt, cancel=None):
                return '原模型輸出'

        question = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        for request, raw in ((question + ' 然後刪除原檔。', False), (question, True)):
            with self.subTest(request=request, raw=raw):
                result = DailyAssistant(self.store, Observer(), allow_local_calculation=not raw).ask(self.sid, request)
                self.assertEqual(result['content'], '原模型輸出')
                self.assertNotIn('response_mode', result)

    def test_cancelled_calculation_keeps_original_request_for_explicit_retry(self):
        self.attach('甲重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        app, cancel = DailyAssistant(self.store, NoModel()), Event()
        original = document_calculation.snapshot

        def stop_after_snapshot(*args):
            sources = original(*args)
            cancel.set()
            return sources

        with patch.object(document_calculation, 'snapshot', side_effect=stop_after_snapshot):
            with self.assertRaises(EngineError) as stopped:
                app.ask(self.sid, question, cancel)
        self.assertEqual(stopped.exception.code, 'cancelled')
        self.assertEqual([row['role'] for row in self.store.messages(self.sid)], ['user'])
        result = app.retry(self.sid)
        self.assertEqual(self.receipt(result)['result']['exact'], '8')
        self.assertEqual([row['status'] for row in answer_runs.runs(self.store, self.sid)], ['succeeded', 'cancelled'])
        self.assertEqual([row['role'] for row in self.store.messages(self.sid)], ['user', 'assistant'])

    def test_reference_window_shows_calculation_and_original_document_lines(self):
        import tkinter as tk
        from tkinter import ttk

        from assistant.context_ui import show_context

        self.attach('甲樣本實測重量為十二公斤。', 'a.txt')
        self.attach('乙重量為4公斤。', 'b.txt')
        question = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，單位為公斤。'
        result = DailyAssistant(self.store, NoModel()).ask(self.sid, question)
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()
        show_context(root, self.store, result['id'])
        window, = (child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
        window.withdraw()
        self.assertEqual(window.title(), '本機文件計算紀錄')
        notebook, = (child for child in window.winfo_children() if isinstance(child, ttk.Notebook))
        self.assertEqual([notebook.tab(tab, 'text') for tab in notebook.tabs()], ['文件計算', '文件來源'])
        for index, expected in enumerate(('8 公斤（12 − 4）', '甲樣本實測重量為十二公斤。')):
            frame = notebook.nametowidget(notebook.tabs()[index])
            text, = (child for child in frame.winfo_children() if isinstance(child, tk.Text))
            self.assertIn(expected, text.get('1.0', 'end-1c'))

    def test_explicit_conversion_computes_exact_mass_length_volume_and_duration(self):
        self.attach('甲重量：2.8kg。\n甲距離為1.25公里。\n甲容量為900ｍＬ。\n甲時長為1秒。', 'a.txt')
        self.attach('乙樣本實測重量為125公克。\n乙距離為1500m。\n乙容量為0.325升。\n乙時長為1分鐘。', 'b.txt')
        for line, label, operation, target, expected, factors in (
                (1, '重量', '減去', '公斤', '107/40', ('1', '1/1000')),
                (2, '距離', '減去', '公尺', '-250', ('1000', '1')),
                (3, '容量', '加上', '毫升', '1225', ('1', '1000')),
                (4, '時長', '加上', '分鐘', '61/60', ('1/60', '1'))):
            with self.subTest(label=label):
                question = (f'文件問答：計算 [D1:L{line}] 的甲{label} {operation} D2 第{line}行的乙{label}'
                            f'，統一換算成 {target}。')
                app = DailyAssistant(self.store, NoModel()) if line % 2 else Assistant(self.store, NoModel())
                response = app.ask(self.sid, question)
                receipt = self.receipt(response)
                self.assertEqual(receipt['schema'], 'document_calculation_receipt_v2')
                self.assertEqual(receipt['plan']['request'], question)
                self.assertEqual(receipt['result']['exact'], expected)
                self.assertEqual(tuple(row['factor_exact'] for row in receipt['observations']), factors)
                self.assertEqual(response['citation_checks'], [
                    {'citation': f'[D1:L{line}]', 'range_valid': True},
                    {'citation': f'[D2:L{line}]', 'range_valid': True},
                ])
                if line == 4:
                    self.assertIn('61/60 分鐘', response['content'])
                    self.assertIn('1 秒 = 1/60 分鐘', document_calculation.describe(receipt))

    def test_conversion_keeps_missing_uncertain_and_incompatible_values_separate(self):
        self.attach('甲重量為2公斤。', 'a.txt')
        self.attach('乙重量為1L。\n乙重量為7Kg。\n乙重量約7公克。\n乙重量為1公斤，但待核准。', 'b.txt')
        question = '文件問答：計算 [D1:L1] 的甲重量 加上 [D{doc}:L{line}] 的乙重量，換算成公斤。'
        for document, line, expected in ((2, 1, 'unit_incompatible'), (2, 2, 'unit_unsupported'),
                                         (2, 3, 'value_unconfirmed'), (2, 4, 'value_unconfirmed'),
                                         (2, 5, 'line_out_of_bounds'), (8, 1, 'document_not_attached')):
            with self.subTest(document=document, line=line):
                response = Assistant(self.store, NoModel()).ask(self.sid, question.format(doc=document, line=line))
                receipt = self.receipt(response)
                self.assertIsNone(receipt['result'])
                self.assertEqual(receipt['observations'][0]['converted']['exact'], '2')
                self.assertEqual(receipt['observations'][1]['status'], expected)
                self.assertNotIn('factor_exact', receipt['observations'][1])
                self.assertTrue(response['content'].startswith('目前無法計算。'))

    def test_conversion_and_v1_receipts_roundtrip_and_factor_tampering_fails(self):
        self.attach('甲重量：1500g。', 'a.txt')
        self.attach('乙重量：1公斤。', 'b.txt')
        base = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，'
        app = Assistant(self.store, NoModel())
        before = app.ask(self.sid, base + '單位為公斤。')
        after = app.ask(self.sid, base + '換算成公斤。')
        old, new = self.receipt(before), self.receipt(after)
        self.assertEqual(old['schema'], 'document_calculation_receipt_v1')
        self.assertIsNone(old['result'])
        self.assertEqual(new['result']['exact'], '1/2')
        archive = create_backup(self.store.path, self.root / 'versions.paibackup')
        restore_backup(archive['path'], self.root / 'restored')
        restored = Store(self.root / 'restored' / 'assistant.sqlite3')
        self.assertEqual(document_calculation.read(restored, before['id']), old)
        self.assertEqual(document_calculation.read(restored, after['id']), new)
        context = self.store.answer_context(after['id'])
        context[document_calculation.FIELD]['observations'][0]['factor_exact'] = '1/100'
        with self.store.connect() as db:
            db.execute('UPDATE answer_contexts SET payload=? WHERE message_id=?', (json.dumps(context), after['id']))
        with self.assertRaisesRegex(ValueError, '來源或結果'):
            create_backup(self.store.path, self.root / 'tampered-conversion.paibackup')

    def test_conversion_keeps_mixed_requests_and_model_only_evaluation_on_original_path(self):
        class Observer:
            def answer(self, prompt, cancel=None):
                return '原模型輸出'

        stem = '文件問答：計算 [D1:L1] 的甲重量 減去 [D2:L1] 的乙重量，換算成'
        for question, raw in ((stem + '公斤。然後上傳原始文件。', False),
                              (stem + '公斤並刪除原檔。', False),
                              (stem + '公斤。', True)):
            with self.subTest(question=question, raw=raw):
                reply = DailyAssistant(self.store, Observer(), allow_local_calculation=not raw).ask(self.sid, question)
                self.assertEqual(reply['content'], '原模型輸出')
                self.assertNotIn('response_mode', reply)
