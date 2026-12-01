import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from assistant import approval_ledger, local_answer_receipts
from assistant.backup import create_backup, restore_backup, validate_database
from assistant.store import Store
from scripts.daily_expenses import DailyAssistant


class ApprovalLedgerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = Store(self.root / 'assistant.sqlite3')
        self.sid = self.store.new_session()
        self.engine = Mock()
        self.engine.answer.side_effect = AssertionError('Document approval contacted the model')
        self.engine.describe.side_effect = AssertionError('Document approval selected an engine')
        self.driver = DailyAssistant(self.store, self.engine)

    def add(self, name, lines):
        return self.store.import_document_bytes(self.sid, name, '\n'.join(lines).encode('utf-8'))['id']

    def receipt(self, store, answer_id):
        return local_answer_receipts.read(store, answer_id, approval_ledger.MODE, approval_ledger.FIELD,
                                          approval_ledger.validate, document_based='literal',
                                          validate_origin=approval_ledger.validate_history)

    def test_out_of_order_approval_and_exact_scope_survive_restore(self):
        events = self.add('決議.txt', ['決議｜5｜蘆渡批｜採樣核可｜核准',
                                      '決議｜4｜蘆渡批｜採樣核可｜撤回',
                                      '決議｜7｜蘆渡西批｜採樣核可｜撤回',
                                      '決議｜8｜蘆渡批｜採樣核可代理｜撤回',
                                      '決議｜9｜蘆渡批｜採樣核可｜擬撤回'])
        codes = self.add('代碼.txt', ['代碼｜蘆渡批｜採樣核可｜有效｜山詞', '代碼｜蘆渡批｜採樣核可｜撤回｜岸詞'])
        question = f'決議核對：「蘆渡批」的「採樣核可」依 [D{events}:L1-L5]、[D{codes}:L1-L2]，只回代碼。'
        answer = self.driver.ask(self.sid, question)
        self.assertEqual(answer['content'], '山詞')
        expected = self.receipt(self.store, answer['id'])
        self.assertEqual(expected['result']['decision_lines'], [{'document_id': events, 'line': 1}])
        self.assertEqual(expected['result']['code_lines'], [{'document_id': codes, 'line': 1}])
        archive = create_backup(self.store.path, self.root / 'test.paibackup')['path']
        folder = self.root / 'restored'
        restore_backup(archive, folder)
        restored = Store(folder / 'assistant.sqlite3')
        self.assertEqual(self.receipt(restored, answer['id']), expected)
        context = restored.answer_context(answer['id'])
        context[approval_ledger.FIELD]['result']['decision_lines'][0]['line'] = 2
        with restored.connect() as db:
            db.execute('UPDATE answer_contexts SET payload=? WHERE message_id=?',
                       (json.dumps(context, ensure_ascii=False), answer['id']))
        with self.assertRaisesRegex(ValueError, '決議核對'):
            validate_database(restored.path)
        self.engine.answer.assert_not_called()
        self.engine.describe.assert_not_called()

    def test_fallback_requires_authorization_and_keeps_earlier_evidence(self):
        scope = '泉檯批｜封箱'
        primary = self.add('代碼.txt', [f'代碼｜{scope}｜有效｜主碼'])
        backup = self.add('代碼.txt', [f'代碼｜{scope}｜有效｜備碼'])
        lines = [f'決議｜5｜{scope}｜核准', f'代碼來源｜1｜{scope}｜D{primary}｜核准',
                 f'代碼來源｜1｜{scope}｜D{backup}｜核准']
        authority = self.add('台帳.txt', lines)
        withdrawn = self.add('台帳.txt', [*lines, f'代碼來源｜6｜{scope}｜D{backup}｜撤回'])

        def ask(doc, end):
            return self.driver.ask(self.sid, f'決議核對：「泉檯批」的「封箱」依 [D{doc}:L1-L{end}]，'
                                   f'代碼先讀 [D{primary}:L2]，無法查讀時改用 [D{backup}:L1]，只回代碼。')

        accepted = ask(authority, 3)
        self.assertEqual(accepted['content'], '備碼')
        proof = accepted[approval_ledger.FIELD]
        self.assertEqual(proof['plan']['reads']['primary']['status'], 'line_out_of_bounds')
        self.assertEqual(proof['result']['code_lines'], [{'document_id': backup, 'line': 1}])
        closed = ask(withdrawn, 4)
        self.assertIn('核准已撤回', closed['content'])
        self.assertNotIn('backup', closed[approval_ledger.FIELD]['plan']['reads'])
        self.store.detach_document(self.sid, backup)
        self.assertEqual(self.receipt(self.store, accepted['id']), proof)
        validate_database(self.store.path)
        self.engine.answer.assert_not_called()

    def test_replenishment_reuses_the_original_format_and_authorized_scope(self):
        scope = '柳屏批｜箱單'
        primary = self.add('主要.txt', [f'代碼｜{scope}｜有效｜主碼'])
        backup = self.add('備援.txt', [f'代碼｜{scope}｜有效｜備碼'])
        extra = self.add('別件.txt', [f'代碼｜{scope}｜有效｜岔碼'])
        authority = self.add('台帳.txt', [f'決議｜5｜{scope}｜核准',
                                          f'代碼來源｜2｜{scope}｜D{primary}｜核准',
                                          f'代碼來源｜2｜{scope}｜D{backup}｜核准'])
        start = self.driver.ask(self.sid, f'決議核對：「柳屏批」的「箱單」依 [D{authority}:L1-L3]，'
                                f'代碼先讀 [D{primary}:L2]，無法查讀時改用 [D{backup}:L2]，只回代碼。')
        command = f'接續決議核對 #{start["id"]}，補件 '
        unauthorized = self.driver.ask(self.sid, command + f'[D{extra}:L1]。')
        self.assertEqual(unauthorized[approval_ledger.FIELD]['result']['status'], 'fallback_not_authorized')
        self.assertEqual(list(unauthorized[approval_ledger.FIELD]['plan']['reads']), ['authority'])
        done = self.driver.ask(self.sid, command + f'[D{backup}:L1]。')
        self.assertEqual(done['content'], '備碼')
        self.assertEqual(self.receipt(self.store, done['id'])['plan']['parent'], start['id'])
        with self.assertRaisesRegex(ValueError, '原先缺少'):
            self.driver.ask(self.sid, command.replace(f'#{start["id"]}', f'#{done["id"]}') + f'[D{backup}:L1]。')
        validate_database(self.store.path)
        self.engine.answer.assert_not_called()

    def test_rejects_conflicts_and_incomplete_ranges(self):
        did = self.add('衝突決議.txt', ['決議｜3｜湖畔批｜清冊｜核准', '決議｜3｜湖畔批｜清冊｜撤回',
                                          '代碼｜湖畔批｜清冊｜有效｜有碼'])
        prefix = '決議核對：「湖畔批」的「清冊」依 '
        for end, status in ((3, 'decision_conflict'), (4, 'missing_source')):
            answer = self.driver.ask(self.sid, f'{prefix}[D{did}:L1-L{end}]，只回代碼。')
            with self.subTest(end=end):
                self.assertEqual(answer[approval_ledger.FIELD]['result']['status'], status)
                self.assertNotIn('有碼', answer['content'])
        with self.assertRaisesRegex(ValueError, '不可重疊'):
            self.driver.ask(self.sid, f'{prefix}[D{did}:L1-L3]、[D{did}:L2]。')
        self.engine.answer.assert_not_called()


    def test_later_import_preserves_the_prior_missing_source_receipt(self):
        ask = '決議核對：「湖畔批」的「清冊」依 [D1:L1-L2]，只回代碼。'
        prior = self.driver.ask(self.sid, ask)
        self.assertEqual(prior[approval_ledger.FIELD]['result']['status'], 'missing_source')
        self.assertEqual(self.add('補件.txt', ['決議｜1｜湖畔批｜清冊｜核准', '代碼｜湖畔批｜清冊｜有效｜有碼']), 1)
        current = self.driver.ask(self.sid, ask)
        self.assertEqual(current['content'], '有碼')
        self.assertEqual(self.receipt(self.store, prior['id'])['result']['status'], 'missing_source')
        validate_database(self.store.path)


    def test_whole_documents_and_same_name_versions_require_a_choice(self):
        first = self.add('備料決議.txt', ['決議｜3｜潭波批｜收件人｜撤回', '決議｜5｜潭波批｜收件人｜核准'])
        table = self.add('備料代碼.txt', ['代碼｜潭波批｜收件人｜有效｜雲牌', '代碼｜潭波批｜收件人｜撤回｜水牌'])
        prefix = '決議核對：「潭波批」的「收件人」依 '
        named = prefix + '「備料決議.txt」和「備料代碼.txt」，只回代碼。'
        original = self.driver.ask(self.sid, named)
        self.assertEqual(original['content'], '雲牌')
        self.assertEqual(original[approval_ledger.FIELD]['result']['decision_lines'], [{'document_id': first, 'line': 2}])
        second = self.add('備料決議.txt', ['決議｜6｜潭波批｜收件人｜撤回'])
        choice = self.driver.ask(self.sid, named)
        self.assertEqual(choice[approval_ledger.FIELD]['result']['status'], 'unresolved_documents')
        self.assertIn(f'[D{first}]、[D{second}]', choice['content'])
        self.assertEqual(self.receipt(self.store, choice['id']), choice[approval_ledger.FIELD])
        selected = self.driver.ask(self.sid, prefix + f'[D{second}]和「備料代碼.txt」，只回代碼。')
        self.assertEqual(selected['content'], '水牌')
        self.assertEqual(selected[approval_ledger.FIELD]['result']['code_lines'], [{'document_id': table, 'line': 2}])
        self.assertEqual(self.receipt(self.store, original['id']), original[approval_ledger.FIELD])
        validate_database(self.store.path)
        self.engine.answer.assert_not_called()

    def test_named_selection_is_session_local_and_does_not_take_partial_files(self):
        different = self.store.new_session()
        self.store.import_document_bytes(different, '外部決議.txt', '決議｜5｜潭波批｜收件人｜核准'.encode('utf8'))
        prefix = '決議核對：「潭波批」的「收件人」依 '
        missing = self.driver.ask(self.sid, prefix + '「外部決議.txt」。')
        self.assertEqual(missing[approval_ledger.FIELD]['result']['selections'], [{'selection': '「外部決議.txt」', 'candidates': []}])
        did = self.add('過長.txt', ['決議｜5｜潭波批｜收件人｜核准'] * 33)
        too_long = self.driver.ask(self.sid, prefix + f'[D{did}]。')
        self.assertEqual(too_long[approval_ledger.FIELD]['result'], {'status': 'document_limit', 'line_count': 33})
        self.assertEqual(too_long[approval_ledger.FIELD]['plan']['documents']['excerpts'], [])

    def test_short_choices_pin_each_document_and_validate_the_parent_on_restore(self):
        self.add('決議.txt', ['決議｜1｜立潮批｜配件｜核准'])
        retracted = self.add('決議.txt', ['決議｜2｜立潮批｜配件｜撤回'])
        self.add('代碼.txt', ['代碼｜立潮批｜配件｜撤回｜甲卷'])
        selected = self.add('代碼.txt', ['代碼｜立潮批｜配件｜撤回｜乙卷'])
        opening = '決議核對：「立潮批」的「配件」依「決議.txt」和「代碼.txt」，只回代碼。'
        original = self.driver.ask(self.sid, opening)
        with self.assertRaisesRegex(ValueError, '列出的文件編號'):
            self.driver.ask(self.sid, '[D99]')
        first = self.driver.ask(self.sid, f'[D{retracted}]')
        self.assertIn(f'[D{selected}]', first['content'])
        self.assertNotIn(f'[D{retracted}]', first['content'])
        self.add('決議.txt', ['決議｜4｜立潮批｜配件｜核准'])
        final = self.driver.ask(self.sid, f'採用 [D{selected}]。')
        self.assertEqual(final['content'], '乙卷')
        root = self.receipt(self.store, original['id'])
        partial = self.receipt(self.store, first['id'])
        verified = self.receipt(self.store, final['id'])
        self.assertEqual(partial['plan']['previous'], root['plan'])
        self.assertEqual(verified['plan']['previous'], partial['plan']['resolved'])
        self.assertEqual(verified['plan']['parent'], first['id'])
        archive = create_backup(self.store.path, self.root / 'choice.paibackup')['path']
        folder = self.root / 'restored-choice'
        restore_backup(archive, folder)
        self.assertEqual(self.receipt(Store(folder / 'assistant.sqlite3'), final['id']), verified)
        self.engine.answer.assert_not_called()


if __name__ == '__main__':
    unittest.main()
