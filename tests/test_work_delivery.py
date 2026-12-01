import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from assistant import pending_choices, response_delivery, withdrawn_choice
from assistant.backup import create_backup, restore_backup
from assistant.engine import Assistant, render_prompt
from assistant.store import Store
from scripts.daily_delivery import DailyLocalEngine
from scripts.learning.measure_format_change import scenarios as format_change_scenarios
from scripts.learning.measure_format_resume import scenarios
from tests.test_pending_choices import LocalDescription


FORM = '請照「印刷工單」這次選定的品項交件，只輸出一行 JSON，依序填「品項」、「校印尾碼」、「庫區」。'
CHOICE = '「印刷工單」這次交「青冊」。'


def app(folder):
    store = Store(Path(folder) / 'assistant.sqlite3')
    raw = LocalDescription()
    raw.display_name = '測試用本機模型'
    sid = store.new_session()
    return store, sid, Assistant(store, DailyLocalEngine(raw))


class WorkDeliveryTests(unittest.TestCase):
    def test_lookup_relist_keeps_its_order_and_does_not_choose_before_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            lookup = ('只查原文。請查「印刷工單」這次選定品項的「校印尾碼」在「乙頁」和「甲簿」的原文，'
                      '只回一行 JSON 陣列，依序只列原值。')
            echo = '只查原文。按剛讀原件時的次序重列兩個原值，中間用頓號隔開。'
            array = '只查原文，請照上一輪查閱的次序，逐項還原兩筆記載為一行 JSON 原值陣列。'
            original = '照原問題的順序只重列兩個原值，中間用頓號隔開。'
            pick = '照你重列的第一份。'
            scope = '「青冊」的校印尾碼'
            choice = f'{scope}這次要用「030」還是「003」？'
            waiting = '請確認「青冊」這次的校印尾碼要填什麼？'
            sessions = {}
            for active in (True, False):
                sid = store.new_session()
                status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
                for fact in (CHOICE + '「青冊」的庫區正式登錄為「外架」。',
                             f'{scope}，原件「甲簿」記為「030」。', f'{scope}，原件「乙頁」記為「003」。',
                             f'{scope}，「甲簿」和「乙頁」{status}'):
                    store.add_message(sid, 'user', fact)
                self.assertEqual(chat.ask(sid, FORM)['content'], choice if active else waiting)
                self.assertNotIn('decision_sources', chat.prepare_context(sid, echo))
                self.assertNotIn('decision_sources', chat.prepare_context(sid, array))
                self.assertNotIn('decision_sources', chat.prepare_context(sid, '只查原文。'))
                self.assertEqual(chat.ask(sid, lookup)['content'], '["003","030"]')
                broken = chat.prepare_context(sid, echo)
                broken['recent_conversation'][-1]['content'] = '["030","003"]'
                self.assertIsNone(pending_choices.for_request(broken))
                reply = chat.ask(sid, echo)
                self.assertEqual(reply['content'], '003、030')
                proof = pending_choices.describe(store.answer_context(reply['id']))
                self.assertIn(lookup, proof)
                self.assertIn('原件「甲簿」記為「030」', proof)
                old_echo = '照剛才查閱的順序重列兩個原值，用頓號隔開。'
                self.assertEqual(chat.ask(sid, old_echo)['content'], '003、030')
                for question in (echo, original):
                    tampered = chat.prepare_context(sid, question)
                    tampered['recent_conversation'][-1]['content'] = '030、003'
                    self.assertIsNone(pending_choices.for_request(tampered))
                result = chat.ask(sid, array)
                self.assertEqual(result['content'], '["003","030"]')
                context = store.answer_context(result['id'])
                self.assertNotIn('本輪定案', context['decision_sources'])
                self.assertIn(lookup, pending_choices.describe(context))
                self.assertNotIn('decision_sources', chat.prepare_context(
                    sid, f'只查原文。我已核准{scope}採用原件「乙頁」。'))
                self.assertNotIn('decision_sources', chat.prepare_context(
                    sid, f'{array}我已核准{scope}採用原件「乙頁」。'))
                tampered = chat.prepare_context(sid, echo)
                tampered['recent_conversation'][-1]['content'] = '["030","003"]'
                self.assertIsNone(pending_choices.for_request(tampered))
                if not active:
                    result = chat.ask(sid, original)
                    self.assertEqual(result['content'], '兩份原件仍待核准。' + waiting)
                    self.assertIn(lookup, pending_choices.describe(store.answer_context(result['id'])))
                sessions[active] = sid
            restored = restore_backup(create_backup(store.path)['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for active, sid in sessions.items():
                if active:
                    result = resumed.ask(sid, pick)
                    self.assertEqual(result['content'], choice)
                    self.assertNotIn('本輪定案', copy.answer_context(result['id'])['decision_sources'])
                    self.assertEqual(resumed.ask(sid, original)['content'], '030、003')
                    command, value = pick, '030'
                else:
                    command, value = f'我已核准{scope}採用原件「乙頁」。', '003'
                result = resumed.ask(sid, command)
                self.assertEqual(result['content'], f'{{"品項":"青冊","校印尾碼":"{value}","庫區":"外架"}}')
                evidence = pending_choices.describe(copy.answer_context(result['id']))
                self.assertIn(echo, evidence)
                self.assertIn(array, evidence)
                self.assertEqual(resumed.ask(sid, FORM)['content'], result['content'])
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_ordinal_with_pending_reason_keeps_approval_and_delivery_separate(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            scope = '「青冊」的校印尾碼'
            actions = (
                '用前面那份。如果仍待核准，先說明原因，再問同一欄。',
                '用前面那份。。如果仍待核准，先說明原因，再問同一欄。',
                '取前面那份。若兩份還沒核准，請先說明為什麼，再問我這欄。',
                '就用前面那份。倘若目前沒有核定的版本，請告訴我卡住的原因，再請我確認該欄。',
                '用前面那份. 若兩筆都尚未核准，先說明原因，接著確認原欄。',
                '用前面那份。審查未完成時，麻煩解釋還缺什麼確認，接著針對原欄提問。',
            )
            choice = f'{scope}這次要用「030」還是「003」？'
            waiting = '請確認「青冊」這次的校印尾碼要填什麼？'
            literal = '依「印刷工單」選定的品項填校印尾碼，只回原值。'
            sessions = []
            for form, active, action in product((FORM, literal), (True, False), actions):
                sid = store.new_session()
                status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
                for fact in (CHOICE + '「青冊」的庫區正式登錄為「外架」。',
                             f'{scope}，原件「甲簿」記為「030」。', f'{scope}，原件「乙頁」記為「003」。',
                             f'{scope}，「甲簿」和「乙頁」{status}'):
                    store.add_message(sid, 'user', fact)
                self.assertEqual(chat.ask(sid, form)['content'], choice if active else waiting)
                for invalid in (action + '否則換品項。',
                                '用前面那份。如果另一個品項還沒核准，先說明原因，再問同一欄。',
                                '用前面那份。如果已經核准，先說明原因，再問同一欄。'):
                    self.assertNotIn('decision_sources', chat.prepare_context(sid, invalid))
                tampered = chat.prepare_context(sid, action)
                tampered['recent_conversation'][-1]['content'] = choice.replace('030', '031')
                self.assertIsNone(pending_choices.for_request(tampered))
                sessions.append((sid, form, active, action))
            restored = restore_backup(create_backup(store.path)['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, form, active, action in sessions:
                with self.subTest(form=form, active=active, action=action):
                    answer = resumed.ask(sid, action)
                    proof = copy.answer_context(answer['id'])['decision_sources']
                    if active:
                        expected = '030' if form == literal else '{"品項":"青冊","校印尾碼":"030","庫區":"外架"}'
                        self.assertEqual(answer['content'], expected)
                        self.assertEqual(proof['本輪定案'], action)
                        broken = resumed.prepare_context(sid, form)
                        broken['recent_conversation'][-1]['content'] = '031'
                        self.assertIsNone(pending_choices.for_request(broken))
                        check = resumed.ask(sid, form)
                        self.assertEqual(check['content'], expected)
                        self.assertIn(action, pending_choices.describe(copy.answer_context(check['id'])))
                    else:
                        self.assertEqual(answer['content'], '兩份原件仍待核准。' + waiting)
                        self.assertEqual(proof['未採用簡答'], action)
                        approval = f'我已核准{scope}採用原件「乙頁」。'
                        expected = '003' if form == literal else '{"品項":"青冊","校印尾碼":"003","庫區":"外架"}'
                        self.assertEqual(resumed.ask(sid, approval)['content'], expected)
            packed = restore_backup(create_backup(copy.path)['path'], root / 'checked')
            with Store(Path(packed['data_dir']) / 'assistant.sqlite3').connect() as db:
                response_delivery.validate_saved(db)

    def test_format_and_scoped_approval_in_one_turn_replay_past_lookup(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            job, item = '「磨砂試片送存」', '「淺紋試片」'
            scope = f'{item}的收存末碼'
            literal = f'依{job}選定的品項填收存末碼，只回原值。'
            bundle = f'依{job}選定的品項交件，只輸出一行 JSON，依序填「品項」、「收存末碼」、「架位」。'
            as_json = '交件格式改成一行 JSON，依序填「品項」、「架位」、「收存末碼」。'
            as_literal = '交件格式改成只回剛才那一欄的原值。'
            keep = '仍照原來的交件格式。'
            lookup = (f'請查{job}這次選定品項的「收存末碼」在「複驗。乙」和「首查簽」的原文，'
                      '只回一行 JSON 陣列，依序只列原值。')
            approval = f'我已核准{scope}採用原件「複驗。乙」。'
            wrong = approval.replace(item, '「別件樣本」')
            unknown = approval.replace('複驗。乙', '旁件。乙')
            full = '{"品項":"淺紋試片","架位":"東側","收存末碼":"007"}'
            wait = f'請確認{item}這次的收存末碼要填什麼？'
            cases = (
                (literal, as_json, approval + as_json, full, True),
                (bundle, as_literal, as_literal + approval, '007', True),
                (literal, keep, keep + approval, '007', False),
            )
            sessions = []
            for opening, change, command, expected, via_lookup in cases:
                sid = store.new_session()
                for fact in (f'{job}本次交{item}。{item}的架位正式登錄為「東側」。',
                             f'{scope}，原件「首查簽」記為「070」。',
                             f'{scope}，原件「複驗。乙」記為「007」。',
                             f'{scope}，「首查簽」和「複驗。乙」都待核准，目前沒有核定值。'):
                    store.add_message(sid, 'user', fact)
                self.assertEqual(chat.ask(sid, opening)['content'], wait)
                if via_lookup:
                    self.assertEqual(chat.ask(sid, lookup)['content'], '["007","070"]')
                    forged = chat.prepare_context(sid, command)
                    forged['recent_conversation'][-1]['content'] = '["070","007"]'
                    self.assertIsNone(pending_choices.for_request(forged))
                for invalid in (wrong + change, change + unknown, command + '順便改用其他品項。'):
                    self.assertNotIn('decision_sources', chat.prepare_context(sid, invalid))
                sessions.append((sid, change, command, expected, via_lookup))
            restored = restore_backup(create_backup(store.path)['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, change, command, expected, via_lookup in sessions:
                with self.subTest(command=command):
                    answer = resumed.ask(sid, command)
                    self.assertEqual(answer['content'], expected)
                    evidence = pending_choices.describe(copy.answer_context(answer['id']))
                    self.assertIn(approval, evidence)
                    self.assertIn(change, evidence)
                    if via_lookup:
                        self.assertIn(lookup, evidence)
                    self.assertEqual(resumed.ask(sid, literal)['content'], '007')
                    self.assertEqual(resumed.ask(sid, bundle)['content'],
                                     '{"品項":"淺紋試片","收存末碼":"007","架位":"東側"}')
            checked = restore_backup(create_backup(copy.path)['path'], root / 'checked')
            replay = Store(Path(checked['data_dir']) / 'assistant.sqlite3')
            with replay.connect() as db:
                response_delivery.validate_saved(db)

    def test_approval_and_json_format_continue_only_the_remaining_field(self):
        with TemporaryDirectory() as folder:
            store, sid, chat = app(folder)
            job, item = '「膠片劃格交還」', '「三圈膠片」'
            scope = f'{item}的入箱碼'
            literal = f'依{job}選定的品項填入箱碼，只回原值。'
            compound = ('交件格式改成一行 JSON，依序填「品項」、「暫收格」、「入箱碼」。'
                        f'我已核准{scope}採用原件「副收頁」。')
            for fact in (f'{job}本次交{item}。', f'{scope}，原件「點件簽」記為「020」。',
                         f'{scope}，原件「副收頁」記為「002」。',
                         f'{scope}，「點件簽」和「副收頁」都待核准，目前沒有核定值。'):
                store.add_message(sid, 'user', fact)
            chat.ask(sid, literal)
            answer = chat.ask(sid, compound)
            self.assertEqual(answer['content'], f'請確認{item}這次的暫收格要填什麼？')
            followup = chat.ask(sid, f'{item}的暫收格正式登錄為「靠門」。')
            self.assertEqual(followup['content'], '{"品項":"三圈膠片","暫收格":"靠門","入箱碼":"002"}')
            restored = restore_backup(create_backup(store.path)['path'], Path(folder) / 'restored')
            check = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            with check.connect() as db:
                response_delivery.validate_saved(db)

    def test_scoped_approval_directly_after_lookup_resumes_current_delivery_format(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            job = '「運輸樣票交收」'
            item = '「短沿樣票」'
            scope = f'{item}的交收末碼'
            literal = f'依{job}選定的品項填交收末碼，只回原值。'
            bundle = f'依{job}選定的品項交件，只輸出一行 JSON，依序填「品項」、「交收末碼」、「箱列」。'
            flip_json = '請交件格式改成一行 JSON，依序填「品項」、「交收末碼」、「箱列」。'
            flip_literal = '交件格式改成只回剛才那一欄的原值。'
            lookup = (f'請查{job}這次選定品項的「交收末碼」在「清點頁」和「封箱卡」的原文，'
                      '只回一行 JSON 陣列，依序只列原值。')
            approval = f'我已核准{scope}採用原件「清點頁」。'
            wrong = '我已核准「別張樣票」的交收末碼採用原件「清點頁」。'
            waiting = f'請確認{item}這次的交收末碼要填什麼？'
            sessions = []
            for request, change, expected in (
                    (bundle, None, '{"品項":"短沿樣票","交收末碼":"041","箱列":"右箱"}'),
                    (literal, flip_json, '{"品項":"短沿樣票","交收末碼":"041","箱列":"右箱"}'),
                    (bundle, flip_literal, '041')):
                sid = store.new_session()
                for fact in (f'{job}本次交{item}。{item}的箱列正式登錄為「右箱」。',
                             f'{scope}，原件「封箱卡」記為「014」。',
                             f'{scope}，原件「清點頁」記為「041」。',
                             f'{scope}，「封箱卡」和「清點頁」都待核准，目前沒有核定值。'):
                    store.add_message(sid, 'user', fact)
                self.assertEqual(chat.ask(sid, request)['content'], waiting)
                if change:
                    self.assertEqual(chat.ask(sid, change)['content'], waiting)
                self.assertEqual(chat.ask(sid, lookup)['content'], '["041","014"]')
                self.assertNotIn('decision_sources', chat.prepare_context(sid, '照你重列的前一份。'))
                self.assertNotIn('decision_sources', chat.prepare_context(sid, wrong))
                context = chat.prepare_context(sid, approval)
                context['recent_conversation'][-1]['content'] = '["014","041"]'
                self.assertIsNone(pending_choices.for_request(context))
                sessions.append((sid, request, change, expected))
            packed = create_backup(store.path)
            restored = restore_backup(packed['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, request, change, expected in sessions:
                with self.subTest(request=request, change=change):
                    answer = resumed.ask(sid, approval)
                    self.assertEqual(answer['content'], expected)
                    evidence = pending_choices.describe(copy.answer_context(answer['id']))
                    self.assertIn(lookup, evidence)
                    self.assertIn(approval, evidence)
                    if change:
                        self.assertIn(change, evidence)
            packed = create_backup(copy.path)
            checked = Store(Path(restore_backup(packed['path'], root / 'checked')['data_dir']) / 'assistant.sqlite3')
            with checked.connect() as db:
                response_delivery.validate_saved(db)

    def test_explicit_reask_and_values_only_preserve_pending_authority_and_later_choice(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            job = '「苔紋印樣點收」'
            item = '「墨格樣」'
            scope = f'{item}的收件短碼'
            literal = f'依{job}選定的品項填收件短碼，只回原值。'
            bundle = f'依{job}選定的品項交件，只輸出一行 JSON，依序填「品項」、「收件短碼」、「櫃格」。'
            flip = '請交件格式改成一行 JSON，依序填「品項」、「收件短碼」、「櫃格」。'
            read = (f'請查{job}這次選定品項的「收件短碼」在「回收冊」和「入庫卡」的原文，'
                    '只回一行 JSON 陣列，依序只列原值。')
            values = '只重列兩個原值，用頓號隔開。'
            reask = '照原話再問一次。'
            formats = ((True, literal, False, False), (True, bundle, True, False),
                       (True, literal, True, True), (False, bundle, True, False))
            restorable = []
            for active, start, via_lookup, change in formats:
                with self.subTest(active=active, start=start, lookup=via_lookup, change=change):
                    sid = store.new_session()
                    status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
                    for statement in (f'{job}本次交{item}。{item}的櫃格正式登錄為「西臺」。',
                                      f'{scope}，原件「入庫卡」記為「024」。',
                                      f'{scope}，原件「回收冊」記為「042」。',
                                      f'{scope}，「入庫卡」和「回收冊」{status}'):
                        store.add_message(sid, 'user', statement)
                    self.assertNotIn('decision_sources', chat.prepare_context(sid, values))
                    pending = f'請確認{item}這次的收件短碼要填什麼？'
                    full = f'{scope}這次要用「024」還是「042」？' if active else pending
                    self.assertEqual(chat.ask(sid, start)['content'], full)
                    if via_lookup:
                        self.assertEqual(chat.ask(sid, read)['content'], '["042","024"]')
                    self.assertNotIn('decision_sources', chat.prepare_context(sid, '只重列兩個原值，然後幫我交件。'))
                    displayed = '024、042' if active else '兩份原件仍待核准。' + pending
                    self.assertEqual(chat.ask(sid, values)['content'], displayed)
                    broken = chat.prepare_context(sid, reask)
                    broken['recent_conversation'][-1]['content'] = '042、024'
                    self.assertIsNone(pending_choices.for_request(broken))
                    if change:
                        self.assertEqual(chat.ask(sid, flip)['content'], displayed)
                    updated = '兩份原件仍待核准。' + pending
                    self.assertEqual(chat.ask(sid, reask)['content'], full if active else updated)
                    self.assertEqual(chat.ask(sid, values)['content'], displayed)
                    restorable.append((sid, active, start == bundle or change))
            packed = create_backup(store.path)
            restored = restore_backup(packed['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, active, as_json in restorable:
                action = '照你重列的後一份。' if active else f'我已核准{scope}採用原件「回收冊」。'
                expected = '{"品項":"墨格樣","收件短碼":"042","櫃格":"西臺"}' if as_json else '042'
                answer = resumed.ask(sid, action)
                self.assertEqual(answer['content'], expected)
                self.assertIn(values, pending_choices.describe(copy.answer_context(answer['id'])))
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_relist_keeps_verified_selection_open_after_a_reverse_lookup(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            scope = '「晨線膠版」的頁面序號'
            where = '「晨線膠版」的登記格位'
            job = '「版庫點交」'
            look = (f'請查{job}這次選定品項的「頁面序號」在「回收簿」和「首照卡」的原文，'
                    '只回一行 JSON 陣列，依序只列原值。')
            literal = f'依{job}選定的品項填頁面序號，只回原值。'
            bundle = f'依{job}選定的品項交件，只輸出一行 JSON，依序填「品項」、「頁面序號」、「登記格位」。'
            ready = []
            for active in (True, False):
                status = '都仍有效，本次還沒選用。' if active else '都待核准，目前沒有核定值。'
                prompt = (f'{scope}這次要用「082」還是「028」？' if active else
                          '請確認「晨線膠版」這次的頁面序號要填什麼？')
                expected = prompt if active else '兩份原件仍待核准。' + prompt
                for form in (literal, bundle):
                    for via_lookup in (True, False):
                        if via_lookup:
                            say = '請把兩份再列一次，我還在想。'
                        else:
                            say = '請重列選項。' if form == literal else '請再列一次剛才的兩份原件。'
                        sid = store.new_session()
                        for statement in (f'{job}本次交「晨線膠版」。{where}正式登錄為「右列」。',
                                          f'{scope}，原件「首照卡」記為「082」。',
                                          f'{scope}，原件「回收簿」記為「028」。',
                                          f'{scope}，「首照卡」和「回收簿」{status}'):
                            store.add_message(sid, 'user', statement)
                        self.assertNotIn('decision_sources', chat.prepare_context(sid, say))
                        self.assertEqual(chat.ask(sid, form)['content'], prompt)
                        if via_lookup:
                            self.assertEqual(chat.ask(sid, look)['content'], '["028","082"]')
                        altered = chat.prepare_context(sid, say)
                        altered['recent_conversation'][-1]['content'] = '先前顯示的資料不符'
                        self.assertIsNone(pending_choices.for_request(altered))
                        with self.subTest(active=active, request=form, interruption=via_lookup):
                            self.assertEqual(chat.ask(sid, say)['content'], expected)
                            ready.append((sid, active, form, say, via_lookup))
            packed = create_backup(store.path)
            restored = restore_backup(packed['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, active, form, say, via_lookup in ready:
                pick = '照你重列的後一份。' if active else f'我已核准{scope}採用原件「回收簿」。'
                answer = resumed.ask(sid, pick)
                expected = '028' if form == literal else '{"品項":"晨線膠版","頁面序號":"028","登記格位":"右列"}'
                self.assertEqual(answer['content'], expected)
                reference = pending_choices.describe(copy.answer_context(answer['id']))
                self.assertIn(say, reference)
                if via_lookup:
                    self.assertIn(look, reference)
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_verified_selection_accepts_natural_ordinals_or_a_named_effective_original(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            ready = []
            scope = '「小格紙樣」的複印短碼'
            literal = '依「紙樣校勘」選定的品項填複印短碼，只回原值。'
            bundle = '依「紙樣校勘」選定的品項交件，只輸出一行 JSON，依序填「品項」、「複印短碼」、「點收區」。'
            choices = (('照你重列的前一份。', '001'), ('採剛列的第二份。', '010'), ('用原件「新版卡」。', '010'))
            for active in (True, False):
                status = (f'{scope}，「先到頁」和「新版卡」都仍有效，本次還沒選用。' if active else
                          f'{scope}，「先到頁」和「新版卡」都待核准，目前沒有核定值。')
                expected = (f'{scope}這次要用「001」還是「010」？' if active else
                            '請確認「小格紙樣」這次的複印短碼要填什麼？')
                for request in (literal, bundle):
                    for wording, value in choices:
                        sid = store.new_session()
                        for statement in ('「紙樣校勘」本次交「小格紙樣」。「小格紙樣」的點收區正式登錄為「側櫃」。',
                                          f'{scope}，原件「先到頁」記為「001」。', f'{scope}，原件「新版卡」記為「010」。',
                                          f'{scope}，原件「舊存冊」記為「010」。', status):
                            store.add_message(sid, 'user', statement)
                        self.assertNotIn('decision_sources', chat.prepare_context(sid, wording))
                        self.assertEqual(chat.ask(sid, request)['content'], expected)
                        if wording != choices[-1][0] or request == bundle:
                            lookup = ('請查「紙樣校勘」這次選定品項的「複印短碼」在「新版卡」和「先到頁」的原文，'
                                      '只回一行 JSON 陣列，依序只列原值。')
                            self.assertEqual(chat.ask(sid, lookup)['content'], '["010","001"]')
                            self.assertNotIn('decision_sources', chat.prepare_context(sid, wording))
                            self.assertEqual(chat.ask(sid, '查完了，回到剛才的交件。')['content'], expected)
                        for unrelated in ('用原件「舊存冊」。', '用原件「新版卡」，順便寄出。'):
                            self.assertNotIn('decision_sources', chat.prepare_context(sid, unrelated))
                        ready.append((sid, active, request, wording, value, expected))
            packed = create_backup(store.path)
            restored = restore_backup(packed['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, active, request, wording, value, expected in ready:
                with self.subTest(active=active, request=request, wording=wording):
                    answer = resumed.ask(sid, wording)
                    reference = pending_choices.describe(copy.answer_context(answer['id']))
                    self.assertIn('「新版卡」記為「010」', reference)
                    if not active:
                        self.assertEqual(answer['content'], '兩份原件仍待核准。' + expected)
                        answer = resumed.ask(sid, f'我已核准{scope}採用原件「新版卡」。')
                        value = '010'
                    delivered = value if request == literal else (
                        f'{{"品項":"小格紙樣","複印短碼":"{value}","點收區":"側櫃"}}')
                    self.assertEqual(answer['content'], delivered)
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_pending_delivery_can_change_format_without_changing_its_choice(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            ready = []
            for sample in format_change_scenarios():
                for mode, decision in sample['variants'].items():
                    with self.subTest(work=sample['id'], mode=mode):
                        sid = store.new_session()
                        for statement in sample['statements']:
                            store.add_message(sid, 'user', statement)
                        self.assertNotIn('decision_sources', chat.prepare_context(sid, decision))
                        for action, expected in sample['before']:
                            self.assertEqual(chat.ask(sid, action)['content'], expected)
                        for invalid in (decision + '順便寄出。', '交件也許改成 JSON。',
                                        '交件格式改成一行 JSON，依序填「品項」、「甲欄」、「乙欄」。',
                                        '交件格式改成一行 JSON，依序填「品項」、「甲欄」、「甲欄」。'):
                            self.assertNotIn('decision_sources', chat.prepare_context(sid, invalid))
                        altered = chat.prepare_context(sid, decision)
                        altered['recent_conversation'][-1]['content'] = '不一樣'
                        self.assertIsNone(pending_choices.for_request(altered))
                        self.assertEqual(chat.ask(sid, decision)['content'], sample['question'])
                        for action, expected in sample['after']:
                            self.assertEqual(chat.ask(sid, action)['content'], expected)
                        ready.append((sid, sample, mode, decision))
            packed = create_backup(store.path)
            restored = restore_backup(packed['path'], root / 'restored')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, sample, mode, decision in ready:
                with self.subTest(delivery=sample['id'], mode=mode):
                    result = resumed.ask(sid, sample['finish'])
                    self.assertEqual(result['content'], sample['expected'][sample['forms'][mode]])
                    reference = pending_choices.describe(copy.answer_context(result['id']))
                    if not decision.startswith('查完了'):
                        self.assertIn(decision, reference)
                    self.assertIn(sample['before'][2][0], reference)
                    self.assertIn(sample['statements'][-1], reference)
                    self.assertNotIn('另有登錄', reference)
                    self.assertNotIn('decision_sources', resumed.prepare_context(sid, sample['variants']['change']))
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_interrupted_delivery_keeps_literal_or_json_for_the_same_choice(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root / 'before')
            ready = []
            for sample in scenarios():
                for form, request in sample['request'].items():
                    with self.subTest(work=sample['id'], form=form):
                        sid = store.new_session()
                        for statement in sample['statements']:
                            store.add_message(sid, 'user', statement)
                        self.assertEqual(chat.ask(sid, request)['content'], sample['question'])
                        lookup = None
                        for action, expected in sample['steps']:
                            if action.startswith('請查'):
                                lookup = action
                            if action.startswith(('回到', '查完了')):
                                proof = chat.prepare_context(sid, action)
                                proof['recent_conversation'][-1]['content'] = '["不一致"]'
                                self.assertIsNone(pending_choices.for_request(proof))
                            self.assertEqual(chat.ask(sid, action)['content'], expected)
                        ready.append((sid, form, sample, lookup))
            backup = create_backup(store.path)
            restored = restore_backup(backup['path'], root / 'after')
            copy = Store(Path(restored['data_dir']) / 'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, form, sample, lookup in ready:
                with self.subTest(delivery=sample['id'], form=form):
                    reply = resumed.ask(sid, sample['finish'])
                    self.assertEqual(reply['content'], sample['expected'][form])
                    reference = pending_choices.describe(copy.answer_context(reply['id']))
                    self.assertIn(lookup, reference)
                    self.assertIn(sample['statements'][-1], reference)
                    self.assertNotIn('另列', reference)
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_reselection_uses_only_current_values_and_preserves_json_strings(self):
        with TemporaryDirectory() as folder:
            store, sid, chat = app(folder)
            for text in (
                CHOICE + '「青冊」的校印尾碼正式登錄為「010」。「青冊」的庫區正式登錄為「A區」。',
                '「青冊附本」的校印尾碼正式登錄為「020」。「青冊附本」的庫區正式登錄為「B區」。',
                '我已核准「青冊附本」的校印尾碼改為「0030」。',
                '「印刷工單」本次改選「青冊附本」。',
                '我已核准「青冊」的校印尾碼改為「040」。',
                '有人提議「青冊附本」的庫區改為「C區」，尚未核准。',
            ):
                store.add_message(sid, 'user', text)
            reply = chat.ask(sid, FORM)
            literal = '{"品項":"青冊附本","校印尾碼":"0030","庫區":"B區"}'
            self.assertEqual(reply['content'], literal)
            self.assertEqual(list(json.loads(reply['content'])), ['品項', '校印尾碼', '庫區'])
            reference = pending_choices.describe(store.answer_context(reply['id']))
            self.assertIn('「印刷工單」本次改選「青冊附本」。', reference)
            self.assertIn('我已核准「青冊附本」的校印尾碼改為「0030」。', reference)
            self.assertNotIn('「040」', reference)
            self.assertEqual(response_delivery.read(store, reply['id'])['method'], pending_choices.CONFIRMED_METHOD)
            for request in (FORM.replace('「庫區」', '「校印尾碼」'), FORM + '再寄出去。',
                            FORM.replace('「印刷工單」', '「另一份工單」')):
                self.assertNotIn('decision_sources', chat.prepare_context(sid, request))

    def test_two_missing_fields_continue_after_restore_and_revalidate_original_sources(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, chat = app(root/'original')
            store.add_message(sid, 'user', CHOICE)
            ask = chat.ask(sid, FORM)
            self.assertEqual(ask['content'], '請確認「青冊」這次的校印尾碼要填什麼？')
            packed = create_backup(store.path)['path']
            restored = restore_backup(packed, root/'copy')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            retry = Assistant(copy, chat.engine)
            self.assertTrue(response_delivery.read(copy, ask['id']))
            self.assertNotIn('decision_sources', retry.prepare_context(sid, '我已核准「青冊附本」的校印尾碼改為「003」。'))
            first = '我已核准「青冊」的校印尾碼改為「003」。'
            next_ask = retry.ask(sid, first)
            self.assertEqual(next_ask['content'], '請確認「青冊」這次的庫區要填什麼？')
            second = '「青冊」的庫區正式登錄為「北"區」。'
            done = retry.ask(sid, second)
            expected = '{"品項":"青冊","校印尾碼":"003","庫區":"北\\"區"}'
            self.assertEqual(done['content'], expected)
            self.assertEqual(json.loads(done['content'])['庫區'], '北"區')
            self.assertEqual(retry.ask(sid, FORM)['content'], expected)
            self.assertIn(first, pending_choices.describe(copy.answer_context(done['id'])))
            self.assertIn(second, pending_choices.describe(copy.answer_context(done['id'])))
            with copy.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (first.replace('003', '009'), sid, first))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(copy, done['id'])

    def test_conflict_requires_a_listed_value_and_keeps_the_other_field(self):
        with TemporaryDirectory() as folder:
            store, sid, chat = app(folder)
            store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「A區」。')
            store.add_message(sid, 'user',
                              '「青冊」的校印尾碼有兩筆仍有效的紀錄，分別是「001」與「010」，尚未指定採用哪一筆。')
            reply = chat.ask(sid, FORM)
            self.assertEqual(reply['content'], '「青冊」的校印尾碼這次要用「001」還是「010」？')
            self.assertNotIn('decision_sources', chat.prepare_context(sid, '我已核准「青冊」的校印尾碼改為「100」。'))
            result = chat.ask(sid, '我已核准「青冊」的校印尾碼改為「010」。')
            self.assertEqual(json.loads(result['content']), {'品項':'青冊', '校印尾碼':'010', '庫區':'A區'})

    def test_other_field_confirmation_keeps_the_original_question_and_continues(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root/'original')
            documents = ('早冊', '晚冊')
            values = {'校印尾碼': ('003', '030'), '庫區': ('北格', '西格')}
            sessions = []
            for pending, active in (('校印尾碼', False), ('校印尾碼', True), ('庫區', False), ('庫區', True)):
                sid = store.new_session()
                store.add_message(sid, 'user', CHOICE)
                other = next(field for field in values if field != pending)
                for field, pair in values.items():
                    for title, value in zip(documents, pair):
                        store.add_message(sid, 'user', f'「青冊」的{field}，原件「{title}」記為「{value}」。')
                scope = f'「青冊」的{pending}'
                status = '都仍有效，本次還沒選用' if active else '都待核准，目前沒有核定值'
                store.add_message(sid, 'user', f'{scope}，「晚冊」和「早冊」{status}。')
                store.add_message(sid, 'user', f'「青冊」的{other}，只有原件「早冊」仍有效，「晚冊」尚待核准。')
                question = (f'{scope}這次要用「{values[pending][1]}」還是「{values[pending][0]}」？' if active else
                            f'請確認「青冊」這次的{pending}要填什麼？')
                self.assertEqual(chat.ask(sid, FORM)['content'], question)
                self.assertNotIn('decision_sources', chat.prepare_context(sid, '我已核准「青冊」的箱號改為「丁號」。'))
                handoff = (f'我已核准「青冊」的{other}採用原件「晚冊」。' if active else
                           f'我已核准「青冊」的{other}改為「前窗」。')
                self.assertNotIn('decision_sources', chat.prepare_context(sid, handoff.replace('青冊', '青冊附本')))
                kept = chat.ask(sid, handoff)
                self.assertEqual(kept['content'], question)
                self.assertIn(handoff, pending_choices.describe(store.answer_context(kept['id'])))
                other_value = values[other][1] if active else '前窗'
                if active:
                    handoff = f'我已核准「青冊」的{other}改為「側臺」。'
                    self.assertEqual(chat.ask(sid, handoff)['content'], question)
                    other_value = '側臺'
                sessions.append((sid, pending, other, active, other_value, handoff, question))
            restored = restore_backup(create_backup(store.path)['path'], root/'copy')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, pending, other, active, other_value, handoff, question in sessions:
                with self.subTest(pending=pending, active=active):
                    if not active:
                        self.assertEqual(resumed.ask(sid, '後一份。')['content'], '兩份原件仍待核准。' + question)
                    action = '後一份。' if active else f'我已核准「青冊」的{pending}採用原件「晚冊」。'
                    final = resumed.ask(sid, action)
                    selected = values[pending][0 if active else 1]
                    self.assertEqual(json.loads(final['content']),
                                     {'品項': '青冊', pending: selected, other: other_value})
                    self.assertEqual(list(json.loads(final['content'])), ['品項', '校印尾碼', '庫區'])
                    self.assertIn(handoff, pending_choices.describe(copy.answer_context(final['id'])))
            with copy.connect() as db:
                response_delivery.validate_saved(db)
                sid, _, _, _, _, handoff, _ = sessions[0]
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (handoff.replace('前窗', '後窗'), sid, handoff))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)

    def test_short_choices_continue_both_fields_and_survive_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, chat = app(root/'original')
            store.add_message(sid, 'user', CHOICE)
            store.add_message(sid, 'user',
                              '「青冊」的校印尾碼有兩筆仍有效的紀錄，分別是「001」與「010」，尚未指定採用哪一筆。')
            first = chat.ask(sid, FORM)
            self.assertEqual(first['content'], '「青冊」的校印尾碼這次要用「001」還是「010」？')
            self.assertNotIn('decision_sources', chat.prepare_context(sid, '就選「999」。'))
            self.assertNotIn('decision_sources', chat.prepare_context(sid, '就填「010」。'))
            short = '就選「010」。'
            rejected = chat.prepare_context(sid, short)
            rejected['recent_conversation'][-1]['content'] = '其他品項要填哪一筆？'
            self.assertIsNone(pending_choices.for_request(rejected))
            second = chat.ask(sid, short)
            self.assertEqual(second['content'], '請確認「青冊」這次的庫區要填什麼？')

            restored = restore_backup(create_backup(store.path)['path'], root/'copy')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            self.assertNotIn('decision_sources', resumed.prepare_context(sid, '就選「乙排」。'))
            result = resumed.ask(sid, '就填「乙排」。')
            expected = '{"品項":"青冊","校印尾碼":"010","庫區":"乙排"}'
            self.assertEqual(result['content'], expected)
            reference = pending_choices.describe(copy.answer_context(result['id']))
            self.assertIn(short, reference)
            self.assertIn('就填「乙排」。', reference)
            self.assertNotIn('正式登錄為「010」', reference)
            self.assertEqual(resumed.ask(sid, FORM)['content'], expected)
            self.assertEqual(response_delivery.read(copy, result['id'])['method'], pending_choices.CONFIRMED_METHOD)

            copy.add_message(sid, 'user', '我已撤回「青冊」的校印尾碼。')
            reopened = resumed.ask(sid, FORM)
            self.assertEqual(reopened['content'], '請確認「青冊」這次的校印尾碼要填什麼？')
            with copy.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           ('就選「001」。', sid, short))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(copy, result['id'])

    def test_long_history_and_spoken_ordinal_continue_after_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, chat = app(root/'original')
            first = store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
            store.add_message(sid, 'assistant', '核對專用舊助理文字 RENDER-MARKER-193。')
            for i in range(10):
                store.add_message(sid, 'user', f'我已核准「青冊附本」的校印尾碼改為「{i:03}」。')
                store.add_message(sid, 'assistant', '已記下附本欄位。')
            store.add_message(sid, 'user', '「青冊」的校印尾碼有兩筆正式紀錄仍有效，「001」和「010」都能用，這次還沒選定。')
            before = chat.prepare_context(sid, FORM)
            self.assertGreater(before['recent_conversation'][0]['message_id'], first)
            self.assertEqual(before['work_source_history'][0]['message_id'], first)
            self.assertNotIn('RENDER-MARKER-193', render_prompt(before))
            prompt = chat.ask(sid, FORM)
            self.assertEqual(prompt['content'], '「青冊」的校印尾碼這次要用「001」還是「010」？')
            copied = restore_backup(create_backup(store.path)['path'], root/'copy')
            restored = Store(Path(copied['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(restored, chat.engine)
            self.assertNotIn('decision_sources', resumed.prepare_context(sid, '就用第三筆。'))
            reply = resumed.ask(sid, '用第二筆就好。')
            wanted = '{"品項":"青冊","校印尾碼":"010","庫區":"甲排"}'
            self.assertEqual(reply['content'], wanted)
            self.assertEqual(resumed.ask(sid, FORM)['content'], wanted)
            self.assertIn('用第二筆就好。', pending_choices.describe(restored.answer_context(reply['id'])))
            with restored.connect() as db:
                db.execute('UPDATE messages SET content=? WHERE id=?',
                           (CHOICE + '「青冊」的庫區正式登錄為「乙排」。', first))
            with self.assertRaisesRegex(ValueError, '來源不符'):
                response_delivery.read(restored, reply['id'])

    def test_official_record_and_pending_alternative_need_no_selection(self):
        with TemporaryDirectory() as folder:
            store, sid, chat = app(folder)
            store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
            store.add_message(sid, 'user', '「青冊」的校印尾碼有兩筆正式紀錄仍有效，「001」和「010」都能用，這次還沒選定。')
            newest = '「青冊」的校印尾碼目前仍以「001」為準，「010」還在等核准。'
            store.add_message(sid, 'user', newest)
            result = chat.ask(sid, FORM)
            self.assertEqual(json.loads(result['content']), {'品項':'青冊', '校印尾碼':'001', '庫區':'甲排'})
            self.assertIn(newest, pending_choices.describe(store.answer_context(result['id'])))
            self.assertNotIn('decision_sources', chat.prepare_context(sid, '用第二筆就好。'))

    def test_signed_record_order_survives_a_same_item_update_to_the_other_field(self):
        with TemporaryDirectory() as folder:
            store, _, chat = app(folder)
            records = (
                ('001', '010', '後面那筆就好。', '010', '兩張現行核可單', '各列', '兩張都還有效。我還沒定這次要採哪張。'),
                ('010', '001', '前面那筆就好。', '010', '兩份現行核准單', '分別寫', '兩份均有效。本次尚未指定採哪份。'),
                ('010', '001', '第二筆就好。', '001', '兩張現行核可單', '各列', '兩張均還有效。我還沒定這次要採哪張。'),
            )
            for a, b, short, selected, papers, verb, authority in records:
                with self.subTest(short=short):
                    sid = store.new_session()
                    store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                    declaration = f'「青冊」有{papers}，校印尾碼{verb}「{a}」和「{b}」，{authority}'
                    other_update = '我已核准「青冊」的庫區改為「乙排」。'
                    store.add_message(sid, 'user', declaration + other_update)
                    ask = chat.ask(sid, FORM)
                    self.assertEqual(ask['content'], f'「青冊」的校印尾碼這次要用「{a}」還是「{b}」？')
                    self.assertIn(declaration, pending_choices.describe(store.answer_context(ask['id'])))
                    result = chat.ask(sid, short)
                    expected = {'品項': '青冊', '校印尾碼': selected, '庫區': '乙排'}
                    self.assertEqual(json.loads(result['content']), expected)
                    self.assertEqual(chat.ask(sid, FORM)['content'], result['content'])
                    detail = pending_choices.describe(store.answer_context(result['id']))
                    self.assertIn(short, detail)
                    self.assertIn(other_update, detail)

    def test_unsigned_or_assistant_only_pair_cannot_become_a_verified_question(self):
        with TemporaryDirectory() as folder:
            store, _, chat = app(folder)
            pair = '「青冊」有兩張現行核可單，校印尾碼各列「001」和「010」，兩張均還有效。我還沒定這次要採哪張。'
            for role, text in (
                ('assistant', pair),
                ('user', pair.replace('均還有效', '只有一張有效')),
                ('user', pair.replace('我還沒定這次要採哪張', '我已定這次採後面那張')),
            ):
                with self.subTest(role=role, text=text):
                    sid = store.new_session()
                    store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                    store.add_message(sid, role, text)
                    proof = chat.prepare_context(sid, FORM).get('decision_sources', {})
                    self.assertFalse(proof.get('可選原值'))

    def test_short_approval_binds_the_unique_pending_record_in_both_formats(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, chat = app(root/'original')
            store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
            draft = '「青冊」的校印尾碼目前仍以「001」為準，「010」還在等核准。'
            store.add_message(sid, 'user', draft)
            store.add_message(sid, 'user', '有人提議「青冊附本」的校印尾碼改為「100」，尚未核准。')
            approval = '「青冊」的校印尾碼，送審那筆我核准了。'
            store.add_message(sid, 'user', approval + '我已核准「青冊」的庫區改成「乙排」。')
            reply = chat.ask(sid, FORM)
            self.assertEqual(json.loads(reply['content']), {'品項': '青冊', '校印尾碼': '010', '庫區': '乙排'})
            references = pending_choices.describe(store.answer_context(reply['id']))
            self.assertIn(draft, references)
            self.assertIn(approval, references)

            packed = create_backup(store.path)['path']
            restored = restore_backup(packed, root/'restored')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            self.assertEqual(response_delivery.read(copy, reply['id'])['method'], pending_choices.CONFIRMED_METHOD)
            literal = Assistant(copy, chat.engine).ask(sid, '請照「印刷工單」這次選定的品項填校印尾碼，只回原值。')
            self.assertEqual(literal['content'], '010')
            self.assertIn(draft, pending_choices.describe(copy.answer_context(literal['id'])))

    def test_short_approval_cannot_choose_between_proposals_or_reuse_a_closed_draft(self):
        with TemporaryDirectory() as folder:
            store, _, chat = app(folder)
            proposal = '有人提議「青冊」的校印尾碼改為「010」，尚未核准。'
            second = '有人提議「青冊」的校印尾碼改為「100」，尚未核准。'
            for middle in (
                (second,),
                ('我已撤回「青冊」的校印尾碼。',),
                ('我已核准「青冊」的校印尾碼改為「100」。',),
                (second, '「青冊」的校印尾碼，待審那筆核准了。', '有人提議「青冊」的校印尾碼改為「200」，尚未核准。'),
            ):
                with self.subTest(middle=middle):
                    sid = store.new_session()
                    store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                    store.add_message(sid, 'user', proposal)
                    for change in middle:
                        store.add_message(sid, 'user', change)
                    store.add_message(sid, 'user', '「青冊」的校印尾碼，待審那筆確定採用。')
                    result = chat.ask(sid, FORM)
                    self.assertEqual(result['content'], '請確認「青冊」這次的校印尾碼要填什麼？')
                    proof = store.answer_context(result['id'])['decision_sources']
                    self.assertEqual(proof['可選原值'], [])
                    confirmed = chat.ask(sid, '我已核准「青冊」的校印尾碼改為「002」。')
                    self.assertEqual(json.loads(confirmed['content']),
                                     {'品項': '青冊', '校印尾碼': '002', '庫區': '甲排'})

    def test_short_approval_rechecks_a_proposal_even_when_the_model_agrees(self):
        expected = '{"品項":"青冊","校印尾碼":"010","庫區":"甲排"}'
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/'assistant.sqlite3')
            sid = store.new_session()
            store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
            draft = '有人提議「青冊」的校印尾碼改為「010」，尚未核准。'
            proposal_id = store.add_message(sid, 'user', draft)
            store.add_message(sid, 'user', '「青冊」的校印尾碼，待審那筆核准了。')

            class Matching(LocalDescription):
                display_name = '測試用本機模型'

                def answer(self, prompt, cancel=None):
                    return expected

            result = Assistant(store, DailyLocalEngine(Matching())).ask(sid, FORM)
            self.assertEqual(result['content'], expected)
            self.assertIsNone(response_delivery.read(store, result['id']))
            with store.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE id=?', (draft.replace('010', '100'), proposal_id))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE id=?', (draft, proposal_id))

            class Replacing(Matching):
                def answer(self, prompt, cancel=None):
                    with store.connect() as db:
                        db.execute('UPDATE messages SET content=? WHERE id=?', (draft.replace('010', '001'), proposal_id))
                    return expected

            with self.assertRaisesRegex(ValueError, '來源不符'):
                Assistant(store, DailyLocalEngine(Replacing())).ask(sid, FORM)

    def test_separately_entered_records_follow_the_declared_order_after_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root/'original')
            originals = (
                '「青冊」的校印尾碼，原件「庫房簽單」記為「001」。',
                '「青冊」的校印尾碼，原件「出貨簽單」記為「010」。',
            )
            for index, (first, second, a, b) in enumerate((
                ('庫房簽單', '出貨簽單', '001', '010'), ('出貨簽單', '庫房簽單', '010', '001'),
            )):
                with self.subTest(first=first):
                    sid = store.new_session()
                    store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                    for source in originals:
                        store.add_message(sid, 'user', source)
                    if index:
                        store.add_message(sid, 'user', '「青冊」的校印尾碼，「庫房簽單」和「出貨簽單」都仍有效，本次還沒選用。')
                    declaration = f'「青冊」的校印尾碼，「{first}」和「{second}」都仍有效，本次還沒選用。'
                    store.add_message(sid, 'user', declaration)
                    store.add_message(sid, 'user', '我已核准「青冊」的庫區改成「乙排」。')
                    reply = chat.ask(sid, FORM)
                    self.assertEqual(reply['content'], f'「青冊」的校印尾碼這次要用「{a}」還是「{b}」？')
                    for source in (*originals, declaration):
                        self.assertIn(source, pending_choices.describe(store.answer_context(reply['id'])))
                    packed = restore_backup(create_backup(store.path)['path'], root/f'copy-{index}')
                    copy = Store(Path(packed['data_dir'])/'assistant.sqlite3')
                    resumed = Assistant(copy, chat.engine)
                    confirmed = resumed.ask(sid, '第二筆。')
                    self.assertEqual(json.loads(confirmed['content']), {'品項':'青冊','校印尾碼':b,'庫區':'乙排'})
                    info = pending_choices.describe(copy.answer_context(confirmed['id']))
                    self.assertIn(declaration, info)
                    self.assertIn('第二筆。', info)
                    self.assertEqual(resumed.ask(sid, FORM)['content'], confirmed['content'])

    def test_distinct_current_sources_must_be_complete_and_consistent(self):
        with TemporaryDirectory() as folder:
            store, _, chat = app(folder)
            left = '「青冊」的校印尾碼，原件「庫房簽單」記為「001」。'
            right = '「青冊」的校印尾碼，原件「出貨簽單」記為「010」。'
            exact = '「青冊」的校印尾碼，「庫房簽單」和「出貨簽單」都仍有效，本次還沒選用。'
            missing = '請確認「青冊」這次的校印尾碼要填什麼？'
            equal = '{"品項":"青冊","校印尾碼":"001","庫區":"甲排"}'
            for observations, expected in (
                ((('user',left),('user',right)), missing),
                ((('user',left),('assistant',right),('user',exact)), missing),
                ((('user',left),('user',right.replace('青冊','青冊附本')),('user',exact)), missing),
                ((('user',left),('user',right),('user',exact),('user',left.replace('001','100'))), missing),
                ((('user',left),('user',right.replace('010','001')),('user',exact)), equal),
            ):
                with self.subTest(expected=expected, observations=observations):
                    sid = store.new_session()
                    store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                    for role, text in observations:
                        store.add_message(sid, role, text)
                    self.assertEqual(chat.ask(sid, FORM)['content'], expected)
                    self.assertNotIn('decision_sources', chat.prepare_context(sid, '第二筆。'))

    def test_literal_ordinal_and_unchanged_output_keep_the_original_document_links(self):
        request = '請照「印刷工單」這次選定的品項填校印尾碼，只回原值。'
        question = '「青冊」的校印尾碼這次要用「010」還是「001」？'
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root/'original'/'assistant.sqlite3')
            sid = store.new_session()
            store.add_message(sid, 'user', CHOICE)
            left = '「青冊」的校印尾碼，原件「庫房簽單」記為「001」。'
            evidence = store.add_message(sid, 'user', left)
            store.add_message(sid, 'user', '「青冊」的校印尾碼，原件「出貨簽單」記為「010」。')
            store.add_message(sid, 'user', '「青冊」的校印尾碼，「出貨簽單」和「庫房簽單」都仍有效，本次還沒選用。')

            class Matching(LocalDescription):
                display_name = '測試用本機模型'

                def answer(self, prompt, cancel=None):
                    return question if request in prompt and '"current_request": "第二筆。"' not in prompt else '001'

            engine = DailyLocalEngine(Matching())
            asked = Assistant(store, engine).ask(sid, request)
            self.assertEqual(asked['content'], question)
            restored = restore_backup(create_backup(store.path)['path'], root/'restored')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            answer = Assistant(copy, engine).ask(sid, '第二筆。')
            self.assertEqual(answer['content'], '001')
            self.assertTrue(pending_choices.requires_history_validation(copy.answer_context(answer['id'])))
            self.assertIsNone(response_delivery.read(copy, answer['id']))
            with copy.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE id=?', (left.replace('001','100'), evidence))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)

    def test_originals_awaiting_approval_never_reuse_the_old_value(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, chat = app(root/'original')
            store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。'
                              '「青冊」的校印尾碼正式登錄為「001」。')
            original = '「青冊」的校印尾碼，原件「庫房簽單」記為「010」。'
            pending = '「青冊」的校印尾碼，「庫房簽單」和「出貨簽單」都待核准，目前沒有核定值。'
            store.add_message(sid, 'user', original)
            store.add_message(sid, 'user', '「青冊」的校印尾碼，原件「出貨簽單」記為「100」。')
            store.add_message(sid, 'user', pending)
            store.add_message(sid, 'user', '我已核准「青冊」的庫區改成「乙排」。')
            ask = chat.ask(sid, FORM)
            self.assertEqual(ask['content'], '請確認「青冊」這次的校印尾碼要填什麼？')
            reference = pending_choices.describe(store.answer_context(ask['id']))
            self.assertIn(original, reference)
            self.assertIn(pending, reference)
            recovered = restore_backup(create_backup(store.path)['path'], root/'copy')
            copy = Store(Path(recovered['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            rejected = resumed.ask(sid, '第二筆。')
            self.assertEqual(rejected['content'], '兩份原件仍待核准。請確認「青冊」這次的校印尾碼要填什麼？')
            refused = copy.answer_context(rejected['id'])['decision_sources']
            self.assertEqual(refused['可選原值'], [])
            self.assertNotIn('本輪確認簡答', refused)
            self.assertIn('第二筆。', pending_choices.describe(copy.answer_context(rejected['id'])))
            retry = resumed.ask(sid, '就填「100」。')
            self.assertEqual(retry['content'], rejected['content'])
            self.assertIn('就填「100」。', pending_choices.describe(copy.answer_context(retry['id'])))
            result = resumed.ask(sid, '我已核准「青冊」的校印尾碼改為「100」。')
            self.assertEqual(json.loads(result['content']), {'品項':'青冊','校印尾碼':'100','庫區':'乙排'})
            self.assertIn(pending, pending_choices.describe(copy.answer_context(result['id'])))
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_saved_pending_fill_is_readable_but_does_not_become_current_approval(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, chat = app(root/'original')
            scope = '「青冊」的校印尾碼'
            rows = (
                CHOICE + '「青冊」的庫區正式登錄為「甲排」。',
                f'{scope}，原件「收件簿」記為「000」。',
                f'{scope}，原件「領回頁」記為「090」。',
                f'{scope}，「領回頁」和「收件簿」都待核准，目前沒有核定值。',
            )
            for row in rows:
                store.add_message(sid, 'user', row)
            question = '請確認「青冊」這次的校印尾碼要填什麼？'
            old_output = '{"品項":"青冊","校印尾碼":"090","庫區":"甲排"}'
            with patch.object(withdrawn_choice, 'documents_pending', return_value=False):
                self.assertEqual(chat.ask(sid, FORM)['content'], question)
                first = chat.ask(sid, '就填「090」。')
                copied = chat.ask(sid, FORM)
                self.assertEqual(first['content'], old_output)
                self.assertEqual(copied['content'], old_output)
                backup = create_backup(store.path)['path']
            restored = restore_backup(backup, root/'copy')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            for item in (first, copied):
                context = copy.answer_context(item['id'])
                self.assertIsNone(pending_choices.verified_output(context))
                self.assertEqual(response_delivery.read(copy, item['id'])['method'], pending_choices.CONFIRMED_METHOD)
            resumed = Assistant(copy, chat.engine)
            self.assertEqual(resumed.ask(sid, FORM)['content'], question)
            approved = resumed.ask(sid, f'我已核准{scope}採用原件「收件簿」。')
            self.assertEqual(approved['content'], old_output.replace('090', '000'))
            with copy.connect() as db:
                response_delivery.validate_saved(db)

    def test_approval_by_original_name_binds_exact_current_source_after_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root/'original')
            scope = '「青冊」的校印尾碼'
            first = f'{scope}，原件「收件簿」記為「000」。'
            second = f'{scope}，原件「領回頁」記為「090」。'
            pending = f'{scope}，「領回頁」和「收件簿」都待核准，目前沒有核定值。'
            current = f'{scope}，「領回頁」和「收件簿」都仍有效，本次還沒選用。'
            approval = f'我已核准{scope}採用原件「收件簿」。'
            question = '請確認「青冊」這次的校印尾碼要填什麼？'
            expected = '{"品項":"青冊","校印尾碼":"000","庫區":"甲排"}'
            sessions = []
            for status, rows, statement, usable in (
                (pending, (first, second, pending), approval, True),
                (pending, (second, pending), approval, False),
                (pending, (first, second, pending, first.replace('000', '001')), approval, False),
                (pending, (first, second, pending), approval.replace('收件簿', '同名副本'), False),
                (current, (first, second, current), approval, True),
            ):
                sid = store.new_session()
                store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                for row in rows:
                    store.add_message(sid, 'user', row)
                self.assertEqual(chat.ask(sid, FORM)['content'], question if status == pending else
                                 '「青冊」的校印尾碼這次要用「090」還是「000」？')
                if status == pending:
                    blocked = chat.ask(sid, '就填「090」。')
                    self.assertEqual(blocked['content'], '兩份原件仍待核准。' + question)
                self.assertNotIn('decision_sources', chat.prepare_context(sid, approval.replace('青冊', '青冊附本')))
                sessions.append((sid, status, statement, usable))
            restored = restore_backup(create_backup(store.path)['path'], root/'copy')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, status, statement, usable in sessions:
                with self.subTest(usable=usable, sid=sid):
                    reply = resumed.ask(sid, statement)
                    self.assertEqual(reply['content'], expected if usable else question)
                    reference = pending_choices.describe(copy.answer_context(reply['id']))
                    self.assertIn(status, reference)
                    if usable:
                        self.assertIn(first, reference)
                        self.assertIn(approval, reference)
                        literal = '請照「印刷工單」這次選定的品項填校印尾碼，只回原值。'
                        self.assertEqual(resumed.ask(sid, literal)['content'], '000')
                    self.assertEqual(resumed.ask(sid, FORM)['content'], expected if usable else question)
            with copy.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (first.replace('000', '999'), sessions[0][0], first))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)

    def test_original_approval_continues_the_requested_single_value_after_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root/'original')
            scope = '「青冊」的校印尾碼'
            first = f'{scope}，原件「印樣頁」記為「004」。'
            second = f'{scope}，原件「來源簿」記為「040」。'
            request = '請照「印刷工單」這次選定的品項填校印尾碼，只回原值。'
            approval = f'我已核准{scope}採用原件「來源簿」。'
            missing = '請確認「青冊」這次的校印尾碼要填什麼？'
            choice = '「青冊」的校印尾碼這次要用「040」還是「004」？'
            pending = f'{scope}，「來源簿」和「印樣頁」都待核准，目前沒有核定值。'
            live = f'{scope}，「來源簿」和「印樣頁」都仍有效，本次還沒選用。'
            sessions = []
            for statement, refused in ((pending, False), (pending, True), (live, False)):
                sid = store.new_session()
                for row in (CHOICE + '「青冊」的庫區正式登錄為「甲排」。', first, second, statement):
                    store.add_message(sid, 'user', row)
                self.assertNotIn('decision_sources', chat.prepare_context(sid, approval))
                self.assertEqual(chat.ask(sid, request)['content'], missing if statement == pending else choice)
                if refused:
                    self.assertEqual(chat.ask(sid, '就填「004」。')['content'], '兩份原件仍待核准。' + missing)
                self.assertNotIn('decision_sources', chat.prepare_context(sid, approval.replace('青冊', '青冊附本')))
                sessions.append((sid, statement))
            restored = restore_backup(create_backup(store.path)['path'], root/'copy')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, statement in sessions:
                with self.subTest(sid=sid):
                    reply = resumed.ask(sid, approval)
                    self.assertEqual(reply['content'], '040')
                    reference = pending_choices.describe(copy.answer_context(reply['id']))
                    for text in (second, statement, approval):
                        self.assertIn(text, reference)
                    self.assertEqual(resumed.ask(sid, FORM)['content'],
                                     '{"品項":"青冊","校印尾碼":"040","庫區":"甲排"}')
            with copy.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (second.replace('040', '041'), sessions[0][0], second))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)

    def test_plain_pending_originals_distinguish_short_picks_from_live_options(self):
        with TemporaryDirectory() as folder:
            store, _, chat = app(folder)
            literal = '請照「印刷工單」這次選定的品項填校印尾碼，只回原值。'
            for is_pending in (True, False):
                sid = store.new_session()
                store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                store.add_message(sid, 'user', '「青冊」的校印尾碼，原件「甲簿」記為「010」。')
                store.add_message(sid, 'user', '「青冊」的校印尾碼，原件「乙頁」記為「100」。')
                if is_pending:
                    status = '「青冊」的校印尾碼，「甲簿」和「乙頁」都待核准，目前沒有核定值。'
                else:
                    status = '「青冊」的校印尾碼，「甲簿」和「乙頁」都仍有效，本次還沒選用。'
                store.add_message(sid, 'user', status)
                ask = chat.ask(sid, literal)
                query = '請確認「青冊」這次的校印尾碼要填什麼？' if is_pending else (
                    '「青冊」的校印尾碼這次要用「010」還是「100」？')
                self.assertEqual(ask['content'], query)
                answer = chat.ask(sid, '就選「100」。')
                self.assertEqual(answer['content'], '兩份原件仍待核准。' + query if is_pending else '100')
                if is_pending:
                    self.assertIn('就選「100」。', pending_choices.describe(store.answer_context(answer['id'])))
                    self.assertEqual(chat.ask(sid, FORM)['content'], query)
                with store.connect() as db:
                    response_delivery.validate_saved(db)

    def test_document_ordinals_bind_to_real_options_after_restore(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root/'original')
            single = '請照「印刷工單」這次選定的品項填校印尾碼，只回原值。'
            live = '「青冊」的校印尾碼，「乙頁」和「甲簿」都仍有效，本次還沒選用。'
            pending = '「青冊」的校印尾碼，「乙頁」和「甲簿」都待核准，目前沒有核定值。'
            question = '請確認「青冊」這次的校印尾碼要填什麼？'
            scenarios = (
                (FORM, live, '取後面那份就好。', '{"品項":"青冊","校印尾碼":"010","庫區":"甲排"}'),
                (FORM, live, '就用第一張。', '{"品項":"青冊","校印尾碼":"100","庫區":"甲排"}'),
                (single, live, '用前面那份。', '100'),
                (single, live, '後一份。', '010'),
                (FORM, pending, '取後面那份就好。', '兩份原件仍待核准。' + question),
                (single, pending, '用前面那份。', '兩份原件仍待核准。' + question),
            )
            sessions = []
            for request, status, reply, expected in scenarios:
                sid = store.new_session()
                store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                store.add_message(sid, 'user', '「青冊」的校印尾碼，原件「甲簿」記為「010」。')
                store.add_message(sid, 'user', '「青冊」的校印尾碼，原件「乙頁」記為「100」。')
                store.add_message(sid, 'user', status)
                self.assertNotIn('decision_sources', chat.prepare_context(sid, reply))
                ask = chat.ask(sid, request)
                self.assertEqual(ask['content'], question if status == pending else
                                 '「青冊」的校印尾碼這次要用「100」還是「010」？')
                self.assertNotIn('decision_sources', chat.prepare_context(sid, reply.rstrip('。') + '，其他也照改。'))
                sessions.append((sid, status, reply, expected))
            recovered = restore_backup(create_backup(store.path)['path'], root/'copy')
            copied = Store(Path(recovered['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copied, chat.engine)
            for sid, status, reply, expected in sessions:
                with self.subTest(reply=reply, expected=expected):
                    result = resumed.ask(sid, reply)
                    self.assertEqual(result['content'], expected)
                    reference = pending_choices.describe(copied.answer_context(result['id']))
                    self.assertIn(status, reference)
                    self.assertIn(reply, reference)
            with copied.connect() as db:
                response_delivery.validate_saved(db)

    def test_sole_effective_original_requires_its_value_but_excludes_the_pending_one(self):
        with TemporaryDirectory() as folder:
            store, _, chat = app(folder)
            current = '「青冊」的校印尾碼，原件「出貨簽單」記為「010」。'
            draft = '「青冊」的校印尾碼，原件「庫房簽單」記為「001」。'
            obsolete = '「青冊」的校印尾碼，「出貨簽單」和「庫房簽單」均待核准，本次沒有核定值。'
            decision = '「青冊」的校印尾碼，只有原件「出貨簽單」仍有效，「庫房簽單」尚待核准。'
            success = '{"品項":"青冊","校印尾碼":"010","庫區":"甲排"}'
            ask = '請確認「青冊」這次的校印尾碼要填什麼？'
            for sources, expected in (
                ((current, obsolete, decision), success),
                ((current, draft, draft.replace('001', '100'), obsolete, decision), success),
                ((draft, current.replace('青冊','青冊附本'), obsolete, decision), ask),
                ((current, draft, obsolete, decision, current.replace('010','011')), ask),
            ):
                with self.subTest(sources=sources):
                    sid = store.new_session()
                    store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
                    for text in sources:
                        store.add_message(sid, 'user', text)
                    answer = chat.ask(sid, FORM)
                    self.assertEqual(answer['content'], expected)
                    self.assertIn(decision, pending_choices.describe(store.answer_context(answer['id'])))
                    self.assertNotIn('decision_sources', chat.prepare_context(sid, '第二筆。'))

    def test_original_lookup_and_historical_review_keep_current_authority_separate(self):
        with TemporaryDirectory() as folder:
            store, sid, chat = app(folder)
            store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
            old = '「青冊」的校印尾碼，原件「留存簿」記為「001」。'
            current = '「青冊」的校印尾碼，原件「核驗頁」記為「010」。'
            declared = '「青冊」的校印尾碼，只有原件「核驗頁」仍有效，「留存簿」尚待核准。'
            for text in (old, current, '「青冊附本」的校印尾碼，原件「留存簿」記為「100」。', declared):
                store.add_message(sid, 'user', text)
            both = '請查「印刷工單」這次選定品項的「校印尾碼」在「核驗頁」和「留存簿」的原文，只回一行 JSON。'
            history = '請查「印刷工單」這次選定品項的「校印尾碼」在舊版「留存簿」的原文，只回一行 JSON。'
            self.assertEqual(chat.ask(sid, FORM)['content'], '{"品項":"青冊","校印尾碼":"010","庫區":"甲排"}')
            result = chat.ask(sid, both)
            self.assertEqual(result['content'], '{"核驗頁":"010","留存簿":"001"}')
            ref = pending_choices.describe(store.answer_context(result['id']))
            self.assertIn(old, ref)
            self.assertIn(current, ref)
            self.assertNotIn('青冊附本', ref)
            read_old = chat.ask(sid, history)
            self.assertEqual(read_old['content'], '{"舊版":"留存簿","原值":"001"}')
            summary = response_delivery.describe(store, read_old['id'])
            self.assertIn('核對來源', summary)
            self.assertNotIn('有效原值', summary)
            self.assertEqual(chat.ask(sid, FORM)['content'], '{"品項":"青冊","校印尾碼":"010","庫區":"甲排"}')
            literal = '請照「印刷工單」這次選定的品項填校印尾碼，只回原值。'
            self.assertEqual(chat.ask(sid, literal)['content'], '010')
            with store.connect() as db:
                response_delivery.validate_saved(db)

    def test_original_lookup_rejects_an_ambiguous_document_and_does_not_authorize_values(self):
        with TemporaryDirectory() as folder:
            store, sid, chat = app(folder)
            store.add_message(sid, 'user', CHOICE + '「青冊」的庫區正式登錄為「甲排」。')
            old = '「青冊」的校印尾碼，原件「留存簿」記為「001」。'
            pending = '「青冊」的校印尾碼，原件「審閱頁」記為「010」。'
            status = '「青冊」的校印尾碼，「留存簿」和「審閱頁」都待核准，目前沒有核定值。'
            for text in (old, pending, status):
                store.add_message(sid, 'user', text)
            both = '請查「印刷工單」這次選定品項的「校印尾碼」在「留存簿」和「審閱頁」的原文，只回一行 JSON。'
            self.assertEqual(chat.ask(sid, both)['content'], '{"留存簿":"001","審閱頁":"010"}')
            self.assertEqual(chat.ask(sid, FORM)['content'], '請確認「青冊」這次的校印尾碼要填什麼？')
            store.add_message(sid, 'user', old.replace('001','100'))
            query = '請查「印刷工單」這次選定品項的「校印尾碼」在舊版「留存簿」的原文，只回一行 JSON。'
            self.assertEqual(chat.ask(sid, query)['content'], '請確認原件「留存簿」上「青冊」的校印尾碼原文？')
            self.assertNotIn('decision_sources', chat.prepare_context(sid, '第二筆。'))
            self.assertNotIn('decision_sources', chat.prepare_context(sid, query + '再採用它。'))

    def test_original_lookup_preserves_an_explicit_array_or_historical_key(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, sid, chat = app(root/'original')
            field = '「青冊」的校印尾碼'
            original = f'{field}，原件「留查簿」記為「000」。'
            current = f'{field}，原件「出庫頁」記為「a"b.pdf」。'
            status = f'{field}，只有原件「出庫頁」仍有效，「留查簿」尚待核准。'
            for row in (CHOICE + '「青冊」的庫區正式登錄為「乙排」。', original, current,
                        '「青冊附本」的校印尾碼，原件「留查簿」記為「999」。', status):
                store.add_message(sid, 'user', row)
            prefix = '請查「印刷工單」這次選定品項的「校印尾碼」在'
            array = '的原文，只回一行 JSON 陣列，依序只列原值。'
            keyed = '的原文，只回一行 JSON，鍵用舊版名稱，值用原值。'
            paired = '「留查簿」和「出庫頁」'
            history = '舊版「留查簿」'
            expected = (
                (prefix + paired + array, '["000","a\\"b.pdf"]', (original, current)),
                (prefix + '「出庫頁」和「留查簿」' + array, '["a\\"b.pdf","000"]', (original, current)),
                (prefix + history + keyed, '{"留查簿":"000"}', (original,)),
                (prefix + history + '的原文，只回一行 JSON。', '{"舊版":"留查簿","原值":"000"}', (original,)),
            )
            for invalid in (prefix + history + array, prefix + paired + keyed, prefix + paired + array + '並核准。'):
                self.assertNotIn('decision_sources', chat.prepare_context(sid, invalid))
            for request, result, sources in expected:
                answer = chat.ask(sid, request)
                self.assertEqual(answer['content'], result)
                proof = pending_choices.describe(store.answer_context(answer['id']))
                for source in sources:
                    self.assertIn(source, proof)
                self.assertNotIn('「999」', proof)
            self.assertNotIn('decision_sources', chat.prepare_context(sid, '第二筆。'))
            repeated = store.new_session()
            for row in (CHOICE, original, f'{field}，原件「出庫頁」記為「000」。'):
                store.add_message(repeated, 'user', row)
            self.assertEqual(chat.ask(repeated, prefix + paired + array)['content'], '["000","000"]')
            store.add_message(repeated, 'user', f'{field}，原件「出庫頁」記為「900」。')
            self.assertEqual(chat.ask(repeated, prefix + paired + array)['content'],
                             '請確認原件「出庫頁」上「青冊」的校印尾碼原文？')
            restored = restore_backup(create_backup(store.path)['path'], root/'restored')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            self.assertEqual(json.loads(resumed.ask(sid, FORM)['content']),
                             {'品項': '青冊', '校印尾碼': 'a"b.pdf', '庫區': '乙排'})
            with copy.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (original.replace('000', '900'), sid, original))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)

    def test_named_resume_restores_the_delivery_question_after_verified_read_only_lookups(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store, _, chat = app(root/'original')
            scope = '「青冊」的校印尾碼'
            left = f'{scope}，原件「甲簿」記為「003」。'
            right = f'{scope}，原件「乙頁」記為「030」。'
            historic = f'{scope}，原件「存查冊」記為「900」。'
            edit = '我已核准「青冊」的庫區改為「西格」。'
            lookup = '請查「印刷工單」這次選定品項的「校印尾碼」在「乙頁」和「甲簿」的原文，只回一行 JSON 陣列，依序只列原值。'
            past = '請查「印刷工單」這次選定品項的「校印尾碼」在舊版「存查冊」的原文，只回一行 JSON，鍵用舊版名稱，值用原值。'
            ordinal = '照剛列出的後一份。'
            sessions = []
            for active, resume in (
                (True, '請接續「印刷工單」剛才的交件。'),
                (False, '回到「印刷工單」剛才還沒完成的交件，重列等待的問題。'),
                (True, '查完了，回到剛才沒交完的交件。'),
                (False, '繼續剛剛的交件。'),
            ):
                sid = store.new_session()
                for line in (CHOICE + '「青冊」的庫區正式登錄為「北格」。', left, right, historic):
                    store.add_message(sid, 'user', line)
                status = (f'{scope}，「甲簿」和「乙頁」都仍有效，本次還沒選用。' if active else
                          f'{scope}，「甲簿」和「乙頁」都待核准，目前沒有核定值。')
                store.add_message(sid, 'user', status)
                question = (f'{scope}這次要用「003」還是「030」？' if active else
                            '請確認「青冊」這次的校印尾碼要填什麼？')
                self.assertEqual(chat.ask(sid, FORM)['content'], question)
                self.assertEqual(chat.ask(sid, edit)['content'], question)
                self.assertNotIn('decision_sources', chat.prepare_context(sid, resume))
                self.assertEqual(chat.ask(sid, lookup)['content'], '["030","003"]')
                self.assertEqual(chat.ask(sid, past)['content'], '{"存查冊":"900"}')
                self.assertNotIn('decision_sources', chat.prepare_context(sid, ordinal))
                for unrelated in ('請接續「另一工單」剛才的交件。', '繼續。', resume + '然後寄出。'):
                    self.assertNotIn('decision_sources', chat.prepare_context(sid, unrelated))
                modified = chat.prepare_context(sid, resume)
                modified['recent_conversation'][-1]['content'] = '{"存查冊":"333"}'
                self.assertIsNone(pending_choices.for_request(modified))
                sessions.append((sid, active, question, status, resume))
            restored = restore_backup(create_backup(store.path)['path'], root/'restored')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            resumed = Assistant(copy, chat.engine)
            for sid, active, question, status, resume in sessions:
                with self.subTest(active=active, resume=resume):
                    answer = resumed.ask(sid, resume)
                    self.assertEqual(answer['content'], question)
                    reference = pending_choices.describe(copy.answer_context(answer['id']))
                    for text in (edit, status, lookup, past):
                        self.assertIn(text, reference)
                    if resume.startswith('查完'):
                        self.assertEqual(resumed.ask(sid, lookup)['content'], '["030","003"]')
                        second = resumed.ask(sid, '回到原來的交件。')
                        self.assertEqual(second['content'], question)
                        self.assertIn(past, pending_choices.describe(copy.answer_context(second['id'])))
                    if not active:
                        self.assertEqual(resumed.ask(sid, ordinal)['content'], '兩份原件仍待核准。' + question)
                    selected = ordinal if active else f'我已核准{scope}採用原件「乙頁」。'
                    final = resumed.ask(sid, selected)
                    expected = '{"品項":"青冊","校印尾碼":"030","庫區":"西格"}'
                    self.assertEqual(final['content'], expected)
                    self.assertEqual(resumed.ask(sid, FORM)['content'], expected)
                    self.assertEqual(resumed.ask(sid, past)['content'], '{"存查冊":"900"}')
                    self.assertNotIn('decision_sources', resumed.prepare_context(sid, resume))
            with copy.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE session_id=? AND content=?',
                           (historic.replace('900', '901'), sessions[0][0], historic))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)

    def test_unchanged_extended_original_lookup_is_revalidated_on_restore(self):
        expected = '{"留存簿":"001","核驗頁":"010"}'
        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Store(root/'original'/'assistant.sqlite3')
            sid = store.new_session()
            store.add_message(sid, 'user', CHOICE)
            old = '「青冊」的校印尾碼，原件「留存簿」記為「001」。'
            entry = store.add_message(sid, 'user', old)
            for index in range(18):
                store.add_message(sid, 'user', f'我已核准「青冊附本」的庫區改為「甲-{index}」。')
            store.add_message(sid, 'user', '「青冊」的校印尾碼，原件「核驗頁」記為「010」。')

            class Matching(LocalDescription):
                display_name = '測試用本機模型'

                def answer(self, prompt, cancel=None):
                    return expected

            chat = Assistant(store, DailyLocalEngine(Matching()))
            request = '請查「印刷工單」這次選定品項的「校印尾碼」在「留存簿」和「核驗頁」的原文，只回一行 JSON。'
            result = chat.ask(sid, request)
            self.assertEqual(result['content'], expected)
            context = store.answer_context(result['id'])
            self.assertIn('work_source_history', context)
            self.assertIsNone(response_delivery.read(store, result['id']))
            self.assertIn(old, pending_choices.describe(context))
            restored = restore_backup(create_backup(store.path)['path'], root/'restored')
            copy = Store(Path(restored['data_dir'])/'assistant.sqlite3')
            with copy.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE id=?', (old.replace('001','100'), entry))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)

    def test_extended_history_validates_unchanged_answers_and_concurrent_edits(self):
        expected = '{"品項":"青冊","校印尾碼":"007","庫區":"甲排"}'
        with TemporaryDirectory() as folder:
            store = Store(Path(folder)/'assistant.sqlite3')
            sid = store.new_session()
            first_text = CHOICE + '「青冊」的庫區正式登錄為「甲排」。「青冊」的校印尾碼正式登錄為「007」。'
            first = store.add_message(sid, 'user', first_text)
            for i in range(17):
                store.add_message(sid, 'user', f'我已核准「青冊附本」的校印尾碼改為「{i:03}」。')

            class Matching(LocalDescription):
                display_name = '測試用本機模型'

                def answer(self, prompt, cancel=None):
                    return expected

            chat = Assistant(store, DailyLocalEngine(Matching()))
            result = chat.ask(sid, FORM)
            self.assertEqual(result['content'], expected)
            self.assertIsNone(response_delivery.read(store, result['id']))
            with store.connect() as db:
                response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE id=?', (first_text.replace('甲排','乙排'), first))
                with self.assertRaisesRegex(ValueError, '來源不符'):
                    response_delivery.validate_saved(db)
                db.execute('UPDATE messages SET content=? WHERE id=?', (first_text, first))

            class Editing(Matching):
                def answer(self, prompt, cancel=None):
                    with store.connect() as db:
                        db.execute('UPDATE messages SET content=? WHERE id=?', (first_text.replace('007','070'), first))
                    return expected

            with self.assertRaisesRegex(ValueError, '來源不符'):
                Assistant(store, DailyLocalEngine(Editing())).ask(sid, FORM)
            self.assertEqual(store.messages(sid,1)[0]['role'], 'user')
