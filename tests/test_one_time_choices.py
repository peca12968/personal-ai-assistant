import unittest

from assistant import pending_choices as choices


class OneTimeChoiceTests(unittest.TestCase):
    usual = '散裝盒的標記平常用「褐紋」。'
    pending = '下次也許改用「青松」，我再想想。'
    override = '這一次，散裝盒的標記指定用「鷗，白」。請填散裝盒的標記，只寫原文。'
    regular = '回到平常的版本。請填散裝盒的標記，只寫原文。'

    def context(self, question, history=()):
        return {'current_request': question, 'recent_conversation': [
            {'role': 'user', 'message_id': i + 1, 'content': text, 'truncated': False}
            for i, text in enumerate(history)]}

    def test_exception_and_explicit_return_use_distinct_traceable_sources(self):
        ctx = self.context(self.override, [self.usual, self.pending])
        ctx['decision_sources'] = choices.for_request(ctx)
        self.assertEqual(ctx['decision_sources']['交件原文'], '鷗，白')
        self.assertIn('鷗，白', choices.describe(ctx))
        ctx = self.context(self.regular, [self.usual, self.pending, self.override])
        ctx['decision_sources'] = choices.for_request(ctx)
        self.assertEqual(ctx['decision_sources']['交件原文'], '褐紋')
        self.assertIn(self.override, choices.describe(ctx))
        self.assertIn('褐紋', choices.describe(ctx))
        ctx['decision_sources']['交件原文'] = '舊資料'
        self.assertIsNone(choices.describe(ctx))

    def test_question_must_bind_exactly_one_current_field(self):
        for question in (
            self.override.replace('指定用', '也許用'), self.override.replace('指定用', '不指定用'),
            self.override.replace('請填散裝盒', '請填禮盒'),
            self.override.replace('只寫原文', '只寫原文和原因'),
            '有人說' + self.override, '如果' + self.override,
            self.override + '我還沒確定。', self.override.replace('鷗，白', '鷗」或「白'),
        ):
            with self.subTest(question=question):
                self.assertIsNone(choices.for_request(self.context(question, [self.usual, self.pending])))

    def test_ordinary_value_requires_an_uninterrupted_user_source(self):
        for history in ([self.override], [self.usual, self.override, '原本的設定撤回了。'],
                        ['有人建議散裝盒的標記平常用「褐紋」。', self.override]):
            self.assertIsNone(choices.for_request(self.context(self.regular, history)))
        ctx = self.context(self.regular, [self.usual, self.override])
        ctx['recent_conversation'][0]['truncated'] = True
        self.assertIsNone(choices.for_request(ctx))
        self.assertIsNone(choices.for_request(self.context('請再填散裝盒的標記。', [self.usual, self.override])))

    def test_an_unnamed_sample_uses_only_a_single_verified_field(self):
        question = '今天這件樣品指定用「YP-2」。請填貨箱的批號，只交代碼。'
        regular = '貨箱的批號固定用「CC-7」。'
        self.assertIsNone(choices.for_request(self.context(question)))
        self.assertIsNone(choices.for_request(self.context(question, ['信封的批號固定用「CC-7」。'])))
        self.assertIsNone(choices.for_request(self.context(question, [regular + '信封的批號固定用「LL-6」。'])))
        ctx = self.context(question, [regular])
        self.assertEqual(choices.for_request(ctx)['交件原文'], 'YP-2')
        ctx['recent_conversation'][0]['role'] = 'assistant'
        self.assertIsNone(choices.for_request(ctx))

    def test_other_object_cannot_supply_this_objects_value(self):
        other = '只有這一次，北側的印章改用「圓」。請填南側的印章，只寫原文。'
        self.assertIsNone(choices.for_request(self.context(other)))
        self.assertEqual(choices.for_request(self.context(other, ['南側的印章通常用「方」。']))['交件原文'], '方')
        for question in (other.replace('北側', '南側副本'), other.replace('北側的印章', '表單的大小')):
            self.assertIsNone(choices.for_request(self.context(question, ['南側的印章通常用「方」。'])))
        alias = '只有這一次，主門的門牌改用「B-7」。請填正門的門牌，只交代碼。'
        self.assertIsNone(choices.for_request(self.context(alias, ['正門的門牌固定用「A-8」。'])))
