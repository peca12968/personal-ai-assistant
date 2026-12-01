import unittest

from assistant import current_line_delivery as handoff


class LineHandoffSpeechTests(unittest.TestCase):
    request = '請回一行「夏風接駁牌｜代碼｜停放處」。若停放處未確認，就只問「停哪裡？」。'
    initial = '夏風接駁牌的代碼是 HH-5，停放處在北窗。夏風備用牌的代碼是 XX-5，停放處在東門。'

    def project(self, *sources):
        history = [{'message_id': number, 'role': 'user', 'content': text, 'truncated': False}
                   for number, text in enumerate(sources, start=1)]
        return handoff.project(self.request, history, policy=handoff.SPEECH_POLICY)

    def test_adjacent_statement_preserves_the_full_quote_binding_its_scope(self):
        update = '夏風接駁牌的代碼照舊。停放處改成南口。夏風備用牌的停放處改成西窗。'
        plan = self.project(self.initial, update)
        self.assertEqual(plan['answer'], '夏風接駁牌｜HH-5｜南口')
        self.assertEqual(plan['fields']['停放處']['original'],
                         {'id': 2, 'quote': '夏風接駁牌的代碼照舊。停放處改成南口。'})
        self.assertEqual(plan['fields']['代碼']['original']['id'], 1)

    def test_withdrawal_does_not_spread_or_restore_through_retention(self):
        update = '我撤回夏風接駁牌的停放處。夏風備用牌的停放處照舊。夏風接駁牌的停放處照舊。'
        plan = self.project(self.initial, update)
        self.assertEqual(plan['answer'], '停哪裡？')
        self.assertEqual(list(plan['fields']), ['停放處'])
        self.assertEqual(plan['fields']['停放處']['original']['quote'], '我撤回夏風接駁牌的停放處。')

    def test_unverified_effects_do_not_create_a_delivery(self):
        updates = (
            '夏風接駁牌的停放處改為南口備選。',
            '夏風接駁牌的停放處改為南口初步草稿。',
            '夏風接駁牌的停放處改為取消。',
            '夏風接駁牌的停放處改為南口而非西窗。',
            '這件的停放處改為南口。',
            '接駁牌的停放處改為南口。',
            '夏風接駁牌的停放處改為南口，夏風備用牌的停放處改為西窗。代碼改為 YY-6。',
        )
        for update in updates:
            with self.subTest(update=update):
                self.assertIsNone(self.project(self.initial, update))
        self.assertIsNone(self.project(self.initial, '夏風接駁牌的代碼照舊。', '停放處改成南口。'))


class LineHandoffShorthandTests(unittest.TestCase):
    request = '給場務留一行「夏風接駁牌｜領用標籤｜交件點」。若交件點未確認，就只問「交到哪裡？」。'
    original = '夏風接駁牌用標籤 HH-5，送北窗。夏風備用牌用 XX-5，到東門。兩件分開準備。'

    def project(self, *sources):
        history = [{'message_id': number, 'role': 'user', 'content': text, 'truncated': False}
                   for number, text in enumerate(sources, start=1)]
        return handoff.project(self.request, history, policy=handoff.SHORTHAND_POLICY)

    def test_shorthand_keeps_exact_destination_and_ignores_another_item(self):
        plan = self.project(self.original, '夏風備用牌這次改到西窗。夏風接駁牌的交件點照舊，標籤改為 HH-8。')
        self.assertEqual(plan['answer'], '夏風接駁牌｜HH-8｜北窗')
        self.assertEqual(plan['fields']['交件點']['original'],
                         {'id': 1, 'quote': '夏風接駁牌用標籤 HH-5，送北窗。'})

    def test_competing_unrequested_fields_disable_a_shorthand(self):
        self.assertIsNone(self.project('夏風接駁牌的備用標籤是 HH-8。', self.original))
        self.assertIsNone(self.project('夏風接駁牌的送件台是南口。', self.original))
        self.assertIsNone(self.project(self.original.replace('用標籤 HH-5', '用 HH-5')))

    def test_withdrawal_by_value_requires_unique_source_in_the_same_item(self):
        withdrawal = '我撤回夏風接駁牌的北窗。'
        self.assertEqual(self.project(self.original, withdrawal)['answer'], '交到哪裡？')
        self.assertIsNone(self.project('夏風接駁牌的停放處是北窗。', self.original, withdrawal))
        self.assertIsNone(self.project('夏風接駁牌的停放處是北窗。夏風接駁牌的停放處是西窗。',
                                       self.original, withdrawal))


class LineHandoffChoiceTests(unittest.TestCase):
    request = '請回一行「竹橋領物盒｜交付處｜掃描碼」。若交付處未確認，就只問「交到哪裡？」。'
    scan = '「竹橋領物盒」的掃描碼正式登錄成「BS-24」。'
    pair = '「竹橋領物盒」的交付處有兩筆正式紀錄仍有效，「北站」和「樟木櫃」都能用，這次還沒選定。'

    def test_keeps_the_requested_question_and_ordered_candidates(self):
        rows = [{'message_id': number, 'role': 'user', 'content': text, 'truncated': False}
                for number, text in enumerate((self.scan, self.pair), start=1)]
        plan = handoff.project(self.request, rows, policy=handoff.CHOICE_POLICY)
        self.assertEqual(plan['answer'], '交到哪裡？')
        self.assertEqual(plan['fields']['交付處']['choices'], ['北站', '樟木櫃'])
        self.assertEqual(plan['fields']['掃描碼']['value'], 'BS-24')
        receipt = {'policy': handoff.CHOICE_POLICY, 'request': self.request, **plan}
        self.assertIn('第 2 個 · 樟木櫃', handoff.source_detail(receipt))

    def test_a_formal_change_closes_a_previously_declared_choice(self):
        update = '我確認「竹橋領物盒」的交付處改為「樟木櫃」。'
        rows = [{'message_id': number, 'role': 'user', 'content': text, 'truncated': False}
                for number, text in enumerate((self.scan, self.pair, update), start=1)]
        plan = handoff.project(self.request, rows, policy=handoff.CHOICE_POLICY)
        self.assertEqual(plan['branch'], 'delivery')
        self.assertEqual(plan['answer'], '竹橋領物盒｜樟木櫃｜BS-24')

    def test_two_conflicts_surface_the_requested_question_and_only_its_options(self):
        second = '「竹橋領物盒」的掃描碼有兩筆仍有效的紀錄，分別是「BS-24」和「BS-31」，尚未指定採用哪一筆。'
        rows = [{'message_id': number, 'role': 'user', 'content': text, 'truncated': False}
                for number, text in enumerate((second, self.pair), start=1)]
        self.assertIsNone(handoff.project(self.request, rows, policy=handoff.CHOICE_POLICY))
        plan = handoff.project(self.request, rows, policy=handoff.MULTI_CHOICE_POLICY)
        self.assertEqual(plan['answer'], '交到哪裡？')
        self.assertEqual(plan['fields']['掃描碼']['choices'], ['BS-24', 'BS-31'])
        self.assertNotIn('BS-31', handoff.source_detail({'policy': handoff.MULTI_CHOICE_POLICY,
                                                        'request': self.request, **plan}))


class LineHandoffReapprovalTests(unittest.TestCase):
    def test_reapproval_uses_the_preceding_named_field_and_preserves_both_source_spans(self):
        withdrawn = '我撤回夏風接駁牌的停放處。'
        approved = '南口已正式核定給夏風接駁牌，代碼不變。'

        def result(*statements, policy=handoff.REAPPROVAL_POLICY):
            rows = [{'message_id': number, 'role': 'user', 'content': text, 'truncated': False}
                    for number, text in enumerate((LineHandoffSpeechTests.initial, *statements), start=1)]
            return handoff.project(LineHandoffSpeechTests.request, rows, policy=policy)

        plan = result(withdrawn + approved)
        self.assertEqual(plan['answer'], '夏風接駁牌｜HH-5｜南口')
        self.assertEqual(plan['fields']['代碼']['original']['id'], 1)
        self.assertEqual(plan['fields']['停放處']['original'], {'id': 2, 'quote': withdrawn + approved})
        other = result(withdrawn + '南口已正式核定給夏風備用牌。')
        self.assertEqual(other['answer'], '停哪裡？')
        self.assertEqual(other['fields']['停放處']['original'], {'id': 2, 'quote': withdrawn})
        self.assertIsNone(result(withdrawn, approved))
        self.assertIsNone(result(withdrawn + approved, policy=handoff.SHORTHAND_POLICY))
        self.assertIsNone(result('我撤回夏風備用牌的停放處。' + approved))
        self.assertIsNone(result(withdrawn + '等到南口已正式核定給夏風接駁牌。'))

    def test_old_place_value_binds_only_a_unique_active_field_of_the_named_item(self):
        request = LineHandoffSpeechTests.request
        initial = LineHandoffSpeechTests.initial.replace('東門', '北窗')
        update = '先撤回夏風接駁牌的北窗。南口已正式核定給夏風接駁牌。'

        def result(*statements, policy=handoff.VALUE_REAPPROVAL_POLICY):
            rows = [{'message_id': number, 'role': 'user', 'content': text, 'truncated': False}
                    for number, text in enumerate(statements, start=1)]
            return handoff.project(request, rows, policy=policy)

        plan = result(initial, update)
        self.assertEqual(plan['answer'], '夏風接駁牌｜HH-5｜南口')
        place = plan['fields']['停放處']
        self.assertEqual(place['original'], {'id': 2, 'quote': update})
        self.assertEqual(place['previous_place'], {'id': 1, 'quote': '夏風接駁牌的代碼是 HH-5，停放處在北窗。'})
        self.assertIsNone(result(initial + '夏風接駁牌的送件台在北窗。', update))
        self.assertIsNone(result(initial + '夏風接駁牌的停放處改成東門。', update))
        self.assertIsNone(result(initial, update, policy=handoff.REAPPROVAL_POLICY))
