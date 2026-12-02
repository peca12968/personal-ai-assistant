import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from assistant import conversation_reference, response_delivery
from assistant.backup import create_backup, restore_backup
from assistant.engine import Assistant
from assistant.qwen27_engine import engine_description
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from scripts.daily_expenses import DailyAssistant
from scripts.learning.compare_scoped_turns import grade_pair
from tests.test_pending_choices import LocalDescription


class PairRevisionTests(unittest.TestCase):
    seed = '這次背板，左框寫「山、谷」，右框寫「晴日」。'
    remove = '回到背板。右框的字先撤回。左框照舊。給我右框／左框兩格的內容，空著那格寫「待定」，中間用全形斜線。'
    change = '右框改用「映／日」。照剛才的兩格再給我一次。'

    def context(self, question, *history):
        return {'current_request':question, 'recent_conversation':[
            {'message_id':i, 'role':role, 'content':text, 'truncated':False}
            for i,(role,text) in enumerate(history, 1)]}

    def test_user_values_survive_a_wrong_assistant_answer_and_reversed_columns(self):
        prior = [('user', self.seed), ('assistant', '了解。')]
        result = conversation_reference.for_request(self.context(self.remove, *prior))
        self.assertEqual(result['交件原文'], '待定／山、谷')
        prior.extend([('user', self.remove), ('assistant', '原來是雨天／落日。')])
        result = conversation_reference.for_request(self.context(self.change, *prior))
        self.assertEqual(result['交件原文'], '映／日／山、谷')
        self.assertEqual(result['目前各欄'], {'右框':'映／日', '左框':'山、谷'})
        self.assertEqual((result['起始訊息'], result['撤回訊息']), (1,3))
        reorder = '右框確定用「春光」。這次依左框、右框的順序，只交兩欄，中間用頓號。'
        result = conversation_reference.for_request(self.context(reorder, *prior))
        self.assertEqual(list(result['目前各欄']), ['左框','右框'])
        self.assertEqual(result['交件原文'], '山、谷、春光')

    def test_uncertain_or_unrelated_information_does_not_define_the_row(self):
        for seed,question in [
                (self.seed, self.remove.replace('回到背板', '回到桌布')),
                (self.seed, self.remove.replace('先撤回', '可能撤回')),
                (self.seed, self.remove.replace('的字先撤回', '的數量先撤回')),
                (self.seed, self.remove.replace('右框／左框', '右框／右框')),
                (self.seed, self.remove.replace('中間用全形斜線', '中間用頓號')),
                (self.seed, self.remove + '再推薦一個名字。'),
                (self.seed.replace('左框寫', '左框可能寫'), self.remove)]:
            with self.subTest(seed=seed,question=question):
                self.assertIsNone(conversation_reference.for_request(
                    self.context(question, ('user', seed), ('assistant', '好。'))))
        history = [('user', self.seed), ('assistant', '好的。')]
        for later in ('右框的字換了。', '插播一下，右框在庫房。', '其中一個已經另外決定了。'):
            self.assertIsNone(conversation_reference.for_request(self.context(
                self.remove, *history, ('user',later), ('assistant','好。'))))
        for change in (self.change.replace('右框', '左框'), self.change.replace('改用', '也許改用'),
                       self.change.replace('兩格', '兩欄')):
            self.assertIsNone(conversation_reference.for_request(self.context(
                change, *history, ('user',self.remove), ('assistant','好。'))))
        ctx = self.context(self.remove, *history)
        ctx['recent_conversation'][0]['truncated'] = True
        self.assertIsNone(conversation_reference.for_request(ctx))

    def test_reference_view_rebuilds_the_pair_and_shows_only_user_sources(self):
        ctx = self.context(self.change, ('user',self.seed), ('assistant','好。'),
                           ('user',self.remove), ('assistant','不相干的舊答'))
        ctx['本輪接續'] = conversation_reference.for_request(ctx)
        view = conversation_reference.describe_pair(ctx)
        for original in (self.seed, self.remove, self.change, '映／日／山、谷'):
            self.assertIn(original, view)
        self.assertNotIn('不相干的舊答', view)
        ctx['本輪接續']['目前各欄']['左框'] = '被替換的來源'
        self.assertIsNone(conversation_reference.describe_pair(ctx))

    def test_spoken_staff_replacement_checks_that_the_absent_person_held_the_role(self):
        seed = '早班接待找「書墨」，晚班由「易白」負責。'
        remove = '易白請假了，晚班先留白。把晚班和早班照這個順序給我，用頓號，空位填「待人」。'
        history = [('user',seed), ('assistant','收到。')]
        self.assertEqual(conversation_reference.for_request(self.context(remove,*history))['交件原文'], '待人、書墨')
        for q in (remove.replace('易白請假', '書墨請假'), remove.replace('先留白', '可能先留白')):
            self.assertIsNone(conversation_reference.for_request(self.context(q,*history)))
        self.assertIsNone(conversation_reference.for_request(
            self.context(remove, ('user',seed.replace('書墨','易白')), ('assistant','收到。'))))
        history.extend([('user',remove), ('assistant','晚班、早班')])
        fill = '剛聯絡上「小文」，她來接晚班。再給一次剛才那一行就好。'
        self.assertEqual(conversation_reference.for_request(self.context(fill,*history))['交件原文'], '小文、書墨')
        self.assertIsNone(conversation_reference.for_request(self.context(fill.replace('接晚班','接早班'),*history)))
        wrong_kind = self.context('剛找到「小文」，她來接右框。再給一次剛才那一行就好。',
                                  ('user',self.seed), ('assistant','好。'), ('user',self.remove), ('assistant','好。'))
        self.assertIsNone(conversation_reference.for_request(wrong_kind))

    def test_grading_distinguishes_position_content_and_delimiter(self):
        spec = {'columns':['左框','右框'], 'separator':'／'}
        for answer,score in [('山谷／晴日',(True,True,True)), ('山谷/晴日',(True,True,False)),
                             ('右框：晴日；左框：山谷',(True,True,False)),
                             ('右框/左框  \n晴日/山谷',(True,True,False)),
                             ('右框/晴日\n晴日/山谷',(False,False,False)),
                             ('左框／晴日',(False,True,True)), ('晴日／山谷',(False,False,True)),
                             ('左框：山谷；左框：晴日',(False,False,False)),
                             ('山谷／晴日／落日',(False,False,False))]:
            with self.subTest(answer=answer):
                self.assertEqual(grade_pair(spec,'山谷／晴日',answer),score)
        spec['expected_cells'] = [['山／谷','晴日']]
        self.assertEqual(grade_pair(spec,'山／谷／晴日','左框：山／谷；右框：晴日'), (True,True,False))

    def test_desktop_header_omission_preserves_raw_and_restores_the_reference(self):
        class Model(LocalDescription):
            display_name = '受控本機回覆'
            draft = '右框／左框  \n待定／山、谷'

            def answer(self, prompt, cancel=None):
                return self.draft

        model = Model()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root / 'original' / 'assistant.sqlite3')
            sid = store.new_session()
            store.add_message(sid, 'user', self.seed)
            store.add_message(sid, 'assistant', '收到。')
            app = DailyAssistant(store, DailyLocalEngine(model))
            reply = app.ask(sid, self.remove)
            self.assertEqual(reply['content'], '待定／山、谷')
            ctx = store.answer_context(reply['id'])
            view = conversation_reference.describe_pair(ctx)
            restored = restore_backup(create_backup(store.path)['path'], root / 'copy')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            self.assertEqual(response_delivery.read(copy, reply['id'])['raw_answer'], model.draft)
            self.assertEqual(conversation_reference.describe_pair(copy.answer_context(reply['id'])), view)
            for draft in ('左框／右框\n待定／山、谷', '右框／左框\n舊值／山、谷',
                          '先寫舊值。\n右框／左框\n待定／山、谷'):
                self.assertEqual(conversation_reference.omit_pair_header(ctx,draft), draft)


class RetainedChoiceOrderTests(unittest.TestCase):
    withdrawal = '正式撤回「展牌校對」選定的位置。木格已停用，最後一欄只問要選銀格還是黑格。'
    shown = '{"待確認":"請問你指的是「黑格」還是「銀格」？"}'
    request = '回到展牌校對。用撤回後你列出的第二個。請交單行 JSON，只填位置。'

    def start(self, root, *, shown=None, later=None):
        store = Store(root / 'original' / 'assistant.sqlite3')
        sid = store.new_session()
        before = store.add_message(sid, 'user', self.withdrawal)
        displayed = store.add_message(sid, 'assistant', self.shown if shown is None else shown)
        for index in range(24):
            store.add_message(sid, 'user', f'另一件事，清點插畫第 {index + 1} 套。')
            store.add_message(sid, 'assistant', '已記下套數。')
        if later:
            store.add_message(sid, 'user', later)
            store.add_message(sid, 'assistant', '了解。')
        return store, sid, before, displayed

    def test_ordinal_follows_displayed_order_after_a_long_interruption_and_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, before, displayed = self.start(root)
            restore_backup(create_backup(store.path)['path'], root / 'copy')
            copy = Store(root / 'copy' / 'assistant.sqlite3')
            class BF16(LocalDescription):
                def describe(self):
                    return engine_description()

            reply = Assistant(copy, BF16()).ask(sid, self.request)
            context = copy.answer_context(reply['id'])
            self.assertNotIn(self.shown, [row['content'] for row in context['recent_conversation']])
            reference = context['本輪接續']
            self.assertEqual(reference['該項原文'], '銀格')
            self.assertEqual(reference['撤回訊息'], before)
            self.assertEqual(reference['顯示訊息'], displayed)

    def test_ordinal_does_not_bind_an_unverified_choice_or_another_work(self):
        for shown, later, request in (
                (self.shown.replace('黑格', '木格'), None, self.request),
                (self.shown, '展牌校對改選黑格。', self.request),
                (self.shown, '我已選黑格。', self.request),
                (self.shown, '補充：我就選黑格。', self.request),
                (self.shown, None, self.request.replace('展牌校對', '展牌撤場')),
                (self.shown, None, '請翻譯「' + self.request + '」。')):
            with self.subTest(shown=shown, later=later, request=request), TemporaryDirectory() as folder:
                store, sid, _, _ = self.start(Path(folder), shown=shown, later=later)
                reply = Assistant(store, LocalDescription()).ask(sid, request)
                self.assertNotIn('本輪接續', store.answer_context(reply['id']))

    def test_named_orders_keep_multiple_pending_works_separate(self):
        from assistant.conversation_reference import retained_order, retained_order_request

        notes = [
            ('user', '正式撤回「色卡核對」選定的位置。最後一欄只問要選月臺、東廊還是窗台。'),
            ('assistant', '{"位置":null,"待確認":"請問你指的是「窗台」、「月臺」還是「東廊」？"}'),
            ('user', '正式撤回「色卡核對備份」選定的位置。最後一欄只問要選紅櫃、綠櫃、藍櫃或白櫃。'),
            ('assistant', '{"位置":null,"待確認":"要選藍櫃、白櫃、紅櫃還是綠櫃？"}'),
        ]
        history = [{'id': mid, 'role': role, 'content': text} for mid, (role, text) in enumerate(notes, 1)]
        cases = (
            ('回到色卡核對。用撤回後你列出的第三個。', '東廊', 2),
            ('接續色卡核對備份。採用當時你列出的第４項。', '綠櫃', 4),
            ('接續色卡核對備份。採用當時你列出的最後一項。', '綠櫃', 4),
            ('接續色卡核對。用撤回後你列出的第四個。', None, None),
            ('採用當時你列出的第三個。', None, None),
        )
        for question, expected, displayed in cases:
            with self.subTest(question=question):
                request = retained_order_request({'current_request': question})
                reference = retained_order(request, history) if request else None
                self.assertEqual(reference['該項原文'] if reference else None, expected)
                self.assertEqual(reference['顯示訊息'] if reference else None, displayed)

        request = retained_order_request({'current_request': cases[0][0]})
        self.assertIsNotNone(request)
        for display in (
            notes[1][1].replace('「窗台」', '「東廊」'),
            notes[1][1].replace('「窗台」', '「後院」'),
            notes[1][1].replace('「月臺」', '「月臺」、「月臺」'),
        ):
            with self.subTest(display=display):
                revised = [history[0], {**history[1], 'content': display}, *history[2:]]
                self.assertIsNone(retained_order(request, revised))
