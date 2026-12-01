import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from assistant import local_chat_budget, pending_choices
from assistant.engine import Assistant, render_prompt
from assistant.store import Store


class LocalDescription:
    def describe(self):
        return {'kind': 'local_qwen', 'runs_on_this_computer': True, 'saved_choice_revision': 1}

    def answer(self, prompt, cancel=None):
        return '青，灰'


class PendingChoiceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Store(Path(folder.name) / 'chat.sqlite3')
        self.sid = self.store.new_session('test')
        self.engine = LocalDescription()
        for role, text in [('user', '標籤的顏色平常用「青，灰」。'), ('assistant', '了解。'),
                           ('user', '下週或許改用「米黃」，我再想想。'), ('assistant', '了解。')]:
            self.store.add_message(self.sid, role, text)

    def test_daily_sources_keep_literal_punctuation_and_original_turns(self):
        assistant = Assistant(self.store, self.engine)
        ctx = assistant.prepare_context(self.sid, '請填標籤目前採用的顏色。')
        sources = ctx['decision_sources']
        first, last = ctx['recent_conversation'][::2]
        self.assertEqual(sources['來源'], [{'欄位': '標籤的顏色', '原值': '青，灰', '原句': first['content'][:-1], '訊息': first['message_id']}])
        self.assertEqual(sources['待定訊息'], last['message_id'])
        self.assertEqual(sources['交件原文'], '青，灰')
        self.assertIn(last['content'], pending_choices.describe(ctx))
        self.assertIsNone(pending_choices.describe({**ctx, 'decision_sources': {**sources, '交件原文': '其他'}}))
        full = render_prompt(ctx)
        compact = local_chat_budget.recovery_prompt(full)
        boundary = local_chat_budget.DATA_BOUNDARY
        self.assertEqual(compact.rpartition(boundary)[1:], full.rpartition(boundary)[1:])
        self.assertIn(pending_choices.GUIDANCE, compact.rpartition(boundary)[0])
        self.assertNotIn('米黃', compact.rpartition(boundary)[0])
        self.assertNotIn('decision_sources', assistant.prepare_context(self.sid, '請只寫日本的首都。'))
        for text in ('替我填毛巾的顏色。', '填標籤的候選顏色。', '填標籤的顏色，這次改用白色。'):
            with self.subTest(text=text):
                self.assertNotIn('decision_sources', assistant.prepare_context(self.sid, text))
        for text in ('填標籤的顏色和配送日期。', '填標籤的顏色，並附上收件人。'):
            self.assertIsNone(pending_choices.for_request({**ctx, 'current_request': text}))
        self.assertIsNone(pending_choices.for_request({**ctx, 'documents': {'catalog': [1]}}))
        model_only = Assistant(self.store, self.engine, allow_local_evidence=False)
        self.assertNotIn('decision_sources', model_only.prepare_context(self.sid, '請填標籤目前採用的顏色。'))
        self.store.add_message(self.sid, 'user', '剛才的候選我正式採用了。')
        self.assertNotIn('decision_sources', assistant.prepare_context(self.sid, '請填標籤目前採用的顏色。'))

    def test_mixed_confirmation_updates_only_its_field_and_uses_requested_order(self):
        old = {'message_id': 1, 'role': 'user', 'truncated': False, 'content': '西側的紙色是「青」，東側的紙色是「白」。'}
        new = {'message_id': 3, 'role': 'user', 'truncated': False, 'content': '東側確定改用「灰」。西側或許用「黃」，我再考慮一下。'}
        ctx = {'current_request': '請填東側紙色、西側紙色，中間用頓號。', 'recent_conversation': [old, new]}
        result = pending_choices.for_request(ctx)
        self.assertEqual(result['交件原文'], '灰、青')
        self.assertEqual([r['訊息'] for r in result['來源']], [3, 1])
        for question in ('請填紙色。', '請填東側紙色、西側紙色。', '請填西側紙色、西側紙色和東側紙色，中間用頓號。',
                         '請填東側紙色、西側紙色、紙張尺寸，中間用頓號。'):
            self.assertIsNone(pending_choices.for_request({**ctx, 'current_request': question}))
        for text in ('西側的紙色是「青」，西側的紙色是「白」。', '西側的紙色是「青」，西側的顏色是「白」。'):
            self.assertIsNone(pending_choices.for_request({**ctx, 'recent_conversation': [{**old, 'content': text}, new]}))

    def test_restored_reference_window_shows_the_original_sources(self):
        import tkinter as tk
        from tkinter import ttk
        from assistant.backup import create_backup, restore_backup
        from assistant.context_ui import show_context

        answer = Assistant(self.store, self.engine).ask(self.sid, '請填標籤目前採用的顏色。')
        archive = self.store.path.parent / 'copy.paibackup'
        create_backup(self.store.path, archive)
        directory = self.store.path.parent / 'restored'
        restore_backup(archive, directory)
        restored = Store(directory / 'assistant.sqlite3')
        restored.add_message(self.sid, 'user', '現在確定改成米黃。')
        root = tk.Tk()
        root.withdraw()
        try:
            show_context(root, restored, answer['id'])
            window = next(w for w in root.winfo_children() if isinstance(w, tk.Toplevel))
            notebook = next(w for w in window.winfo_children() if isinstance(w, ttk.Notebook))
            tab = next(t for t in notebook.tabs() if notebook.tab(t, 'text') == '交件來源')
            widget = next(w for w in notebook.nametowidget(tab).winfo_children() if isinstance(w, tk.Text))
            preview = widget.get('1.0', 'end-1c')
            self.assertIn('下週或許改用「米黃」，我再想想。', preview)
            self.assertTrue(preview.endswith('送給模型的交件原文\n青，灰'))
        finally:
            root.destroy()

    def test_unverified_or_quoted_statements_do_not_create_accepted_choices(self):
        ctx = Assistant(self.store, self.engine).prepare_context(self.sid, '請填標籤目前採用的顏色。')
        history = ctx['recent_conversation']
        variants = [(0, {'truncated': True}), (2, {'role': 'assistant'}), (0, {'message_id': None}),
                    (0, {'content': '如果標籤的顏色用「青」，我就出門。'}), (0, {'content': '不是用「青」。'}),
                    (0, {'content': '有人建議用「青」。'}), (2, {'content': '他說或許改用「米黃」，我再想想。'}),
                    (0, {'content': '標籤的候選顏色是「青」。'}), (2, {'content': '確定換成「米黃」，我再想想。'}),
                    (0, {'content': '只有週三的標籤用「青」。'}),
                    (2, {'content': '「或許改用米黃，我再想想」是戲裡的台詞。'}),
                    (2, {'content': '下週或許改用「米黃」，我再想想。後來確定改了。'}),
                    (2, {'content': '我撤回原案。下週或許改用「米黃」，我再想想。'})]
        for i, change in variants:
            with self.subTest(change=change):
                altered = copy.deepcopy(history)
                altered[i].update(change)
                self.assertIsNone(pending_choices.from_history(altered))
