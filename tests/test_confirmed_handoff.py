import copy
import json
import unittest

from assistant import confirmed_handoff as handoff
from assistant import confirmed_source_chat as source


class ConfirmedHandoffTests(unittest.TestCase):
    def setUp(self):
        self.task = '更新交班，兩件各一行，保留已完成與續辦，只追問被撤回的欄位。附來源。'
        self.scopes = ['岩澤甲箱本班的正式位置？', '岩澤乙箱本班的完成及續辦？']
        self.context = {
            'context_scope': source.SCOPE,
            'current_request': source.FOLLOWUP_PREFIX + self.task,
            source.FIELD: {
                'corrections': [[22, 3, self.scopes[1], '已完成清點，續辦覆核，須附原始記錄。']],
                'documents': {'excerpts': [{
                    'document_id': 3, 'name': '原交班.txt', 'start_line': 1, 'end_line': 2,
                    'text': 'L1: 岩澤甲箱原排交西棚，張員簽收。\nL2: 岩澤乙箱照原單仍留東檯。',
                }]},
                'followup': {
                    'scopes': self.scopes,
                    'last_task': '整理兩件的位置與進度。',
                    'unavailable': [[self.scopes[0], 'scope_withdrawn']],
                },
            },
        }

    def test_retains_attached_condition_and_unique_explicit_question(self):
        messages, options, *binding = handoff.prepare(self.context)
        self.assertIn('本輪要求', json.loads(messages[1]['content']))
        self.assertFalse(any('西棚' in option[3] or '張員' in option[3] for option in options))
        selected = [i for i, row in enumerate(options, 1) if row[2] in ('定案', '續辦')]
        result = handoff.render(json.dumps(selected), options, *binding)
        self.assertEqual(len(result.splitlines()), 2)
        self.assertIn('已撤回，待確認，岩澤甲箱本班的正式位置？', result)
        self.assertIn('已完成「已完成清點」 [更正 #22]', result)
        self.assertIn('續辦「續辦覆核，須附原始記錄」 [更正 #22]', result)
        self.assertIn('仍留東檯」 [D3:L2]', result)

    def test_preserves_ordinary_path_for_proposals_and_other_requests(self):
        for request in (
            '回顧原排，兩件各一行，附來源。',
            '更新交班，兩件各一行，不要附來源。',
            '更新交班，兩件各一行，只列停放點，附來源。',
            '逐字引用範句「只追問被撤回」，兩件各一行，附來源。',
            '假設甲箱已修好，更新交班，兩件各一行，附來源。',
        ):
            with self.subTest(request=request):
                other = {**self.context, 'current_request': source.FOLLOWUP_PREFIX + request}
                self.assertIsNone(handoff.prepare(other))
        for appended in ('目前考慮改送外棚，尚未核准。', '若已核對印記，才能正式封箱。'):
            with self.subTest(appended=appended):
                other = copy.deepcopy(self.context)
                other[source.FIELD]['documents']['excerpts'][0]['text'] += appended
                self.assertIsNone(handoff.prepare(other))

    def test_rejects_out_of_range_numbers_and_incomplete_objects(self):
        _, options, *binding = handoff.prepare(self.context)
        for raw in ('[]', '[0]', '[99]', '[true]', '["1"]'):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, '無法核對'):
                    handoff.render(raw, options, *binding)
        with self.assertRaisesRegex(ValueError, '缺少指定對象'):
            handoff.render(json.dumps([len(options)]), options, *binding)

    def test_repeated_literal_fact_keeps_one_current_reference(self):
        options = [('岩澤甲箱', '[D3:L2]', '已完成', '已核對封口'),
                   ('岩澤甲箱', '[更正 #22]', '已完成', '已核對封口')]
        result = handoff.render('[1,2,1]', options, '交班', {'岩澤甲箱'}, False)
        self.assertEqual(result, '岩澤甲箱｜已完成「已核對封口」 [更正 #22]')

    def test_quoted_or_negated_question_does_not_add_an_unrequested_row(self):
        _, options, _, names, sentences = handoff.prepare(self.context)
        choice = next(i for i, row in enumerate(options, 1) if row[2] == '續辦')
        for task in ('「只追問被撤回」是範例。', '不要只追問已撤回的欄位。'):
            with self.subTest(task=task):
                # The validated command excludes quotations before rendering.
                cleaned = handoff.QUOTED.sub('■', task)
                with self.assertRaisesRegex(ValueError, '缺少指定對象'):
                    handoff.render(json.dumps([choice]), options, cleaned, names, sentences)

    def test_named_transfer_pairs_require_current_rows_and_preserve_draft_and_correction_boundaries(self):
        from assistant import transfer_handoff

        context = copy.deepcopy(self.context)
        context['current_request'] = (source.FOLLOWUP_PREFIX
                                      + '更新交班，兩件各一行，附來源。列目前位置及核定轉運前提與去處。')
        plan = context[source.FIELD]
        rows = ('L1: 岩澤甲箱目前在南架。\nL2: 岩澤乙箱目前在東檯。\n'
                'L3: 岩澤乙箱的現行轉運前提：覆核通過。\nL4: 岩澤乙箱的核定轉運去處：砂色架。')
        plan['documents']['excerpts'] = [
            {'document_id': 3, 'name': '當班紀錄.txt', 'start_line': 1, 'end_line': 4,
             'partial_line': False, 'text': rows},
            {'document_id': 4, 'name': '非現行草稿.txt', 'start_line': 1, 'end_line': 1,
             'partial_line': False, 'text': 'L1: 岩澤乙箱的核定轉運去處：油灰棚。'},
        ]
        pairs, excluded = transfer_handoff.literal_pairs(context)
        self.assertEqual(pairs, {'岩澤乙箱': [('轉運', '若覆核通過，才可送往砂色架', '[D3:L3] [D3:L4]')]})
        self.assertEqual(excluded, {'[D3:L3]', '[D3:L4]', '[D4:L1]'})
        _, options, *binding = handoff.prepare(context)
        picks = [i for i, row in enumerate(options, 1) if row[1] in ('[D3:L1]', '[D3:L2]')]
        rendered = handoff.render(json.dumps(picks), options, *binding)
        self.assertEqual(len(rendered.splitlines()), 2)
        self.assertIn('轉運「若覆核通過，才可送往砂色架」 [D3:L3] [D3:L4]', rendered.splitlines()[1])
        self.assertNotIn('油灰棚', rendered)

        for replacement in (rows.replace('核定轉運去處', '轉運去處'),
                            rows.replace('砂色架。', '「砂色架」。')):
            with self.subTest(replacement=replacement):
                plan['documents']['excerpts'][0]['text'] = replacement
                self.assertIsNone(transfer_handoff.literal_pairs(context))
        plan['documents']['excerpts'][0]['text'] = rows
        plan['corrections'].append([25, 4, '岩澤乙箱的轉運去處？', '改送石色架。'])
        self.assertIsNone(transfer_handoff.literal_pairs(context))
