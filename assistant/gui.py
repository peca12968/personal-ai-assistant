import queue
import sqlite3
import threading
from .ui_workers import start_worker
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from .engine import Assistant, MAX_QUESTION_CHARS
from .ui_layout import ScrollableForm

BG, PANEL, FG, MUTED, ACCENT = "#101820", "#192530", "#eef4f7", "#9db0bd", "#52d6ad"


class App:
    def __init__(self, root, store, engine):
        self.root, self.store = root, store
        self.assistant = Assistant(store, engine)
        describe = getattr(engine, 'describe', None)
        self.local_model = callable(describe) and describe().get('runs_on_this_computer') is True
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.busy = False
        self.image_selections = {}
        self.autonomous_windows = []
        self.memory_draft_windows = []
        self.closing = False
        self.reminder_notice = None
        self.reminder_timer = None
        self.last_answer = None
        root.title("個人 AI 助理")
        from .engine import ROOT
        if store.path.parent.resolve() != (ROOT / 'data').resolve():
            root.title('個人 AI 助理 · ' + str(store.path.parent.resolve()))
        if getattr(engine, 'display_name', None):
            root.title(root.title() + ' · ' + engine.display_name)
        root.geometry("1120x780")
        root.minsize(840, 600)
        root.configure(bg=BG)
        root.rowconfigure(1, weight=1)
        root.columnconfigure(0, weight=1)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", font=("Microsoft JhengHei UI", 10), padding=(12, 7))
        style.configure("TCheckbutton", background=PANEL, foreground=FG)
        header = tk.Frame(root, bg=BG, padx=24, pady=18)
        header.grid(row=0, column=0, sticky="ew")
        tk.Label(header, text="個人 AI 助理", bg=BG, fg=FG,
                 font=("Microsoft JhengHei UI", 22, "bold")).pack(side="left")
        ttk.Button(header, text="工作工具", command=self.work_tools).pack(side='right', padx=(12, 0))
        ttk.Button(header, text='本機模型學習' if self.local_model else '自我改進',
                   command=self.learning_queue if self.local_model else self.self_improve).pack(side='right', padx=(8, 0))
        ttk.Button(header, text='自主目標', command=self.autonomous_goals).pack(side='right', padx=(8, 0))
        tk.Label(header, text=getattr(engine, 'display_name', "聊天建議  ·  本機記憶"), bg=BG, fg=ACCENT,
                 font=("Microsoft JhengHei UI", 11)).pack(side="right")
        body = tk.Frame(root, bg=BG, padx=18)
        body.grid(row=1, column=0, sticky="nsew")
        side_shell = tk.Frame(body, bg=PANEL, width=220)
        side_shell.pack(side="left", fill="y", padx=(0, 14))
        side_shell.pack_propagate(False)
        style.configure('Sidebar.TFrame', background=PANEL)
        self.sidebar_layout = ScrollableForm(side_shell, event_root=root)
        self.sidebar_layout.configure(style='Sidebar.TFrame')
        self.sidebar_layout.canvas.configure(bg=PANEL)
        sidebar = self.sidebar_layout.body
        sidebar.configure(style='Sidebar.TFrame', padding=12)
        self.new_btn = ttk.Button(sidebar, text="＋ 新對話", command=self.new_session)
        self.new_btn.pack(fill="x", pady=(0, 14))
        self.review_btn = ttk.Button(sidebar, text='接續與回顧', command=self.review_goals)
        self.review_btn.pack(fill='x', pady=(0, 8))
        tk.Label(sidebar, text="對話紀錄", bg=PANEL, fg=MUTED).pack(anchor="w")
        self.session_list = tk.Listbox(sidebar, bg=PANEL, fg=FG, bd=0,
            selectbackground="#315766", highlightthickness=0, height=5, font=("Microsoft JhengHei UI", 10))
        self.session_list.pack(fill="both", expand=True, pady=10)
        self.session_list.bind("<<ListboxSelect>>", self.select_session)
        self.chat_goal_btn = ttk.Button(sidebar, text='帶入對話建立目標', command=self.goal_from_chat)
        self.chat_goal_btn.pack(fill='x', pady=4)
        ttk.Button(sidebar, text="對話目標與限制", command=self.edit_brief).pack(fill="x", pady=4)
        ttk.Button(sidebar, text="參考文件", command=self.manage_documents).pack(fill="x", pady=4)
        memory_menu = ttk.Menubutton(sidebar, text='記憶與夥伴設定')
        menu = tk.Menu(memory_menu, tearoff=False)
        menu.add_command(label='管理長期記憶', command=self.memories)
        menu.add_command(label='夥伴設定', command=self.companion_settings)
        menu.add_command(label='本機學習佇列', command=self.learning_queue)
        if self.local_model:
            menu.add_command(label='本機溝通短語改進', command=self.self_improve)
        menu.add_command(label='主動回顧提醒', command=self.reminder_settings)
        memory_menu.configure(menu=menu)
        memory_menu.pack(fill='x', pady=4)
        ttk.Button(sidebar, text="從本對話整理記憶", command=self.draft_memories).pack(fill="x", pady=4)
        ttk.Button(sidebar, text="回饋紀錄", command=self.feedback_report).pack(fill="x", pady=4)
        ttk.Button(sidebar, text="匯出目前對話", command=self.export).pack(fill="x", pady=4)
        self.evaluation_btn = ttk.Button(sidebar, text='查看評估報告', command=self.evaluation_reports)
        self.evaluation_btn.pack(fill='x', pady=4)
        self.backup_btn = ttk.Button(sidebar, text="本機備份與還原", command=self.backups)
        self.backup_btn.pack(fill="x", pady=4)
        main = tk.Frame(body, bg=BG)
        main.pack(side="left", fill="both", expand=True)
        main.rowconfigure(0, weight=1)
        main.columnconfigure(0, weight=1)
        chat_frame = tk.Frame(main, bg=PANEL)
        chat_frame.grid(row=0, column=0, sticky="nsew")
        self.chat = tk.Text(chat_frame, bg=PANEL, fg=FG, insertbackground=FG,
            wrap="word", padx=22, pady=20, relief="flat", state="disabled", exportselection=False,
            font=("Microsoft JhengHei UI", 11), spacing3=8, height=12)
        scroll = ttk.Scrollbar(chat_frame, command=self.chat.yview)
        self.chat.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.chat.pack(fill="both", expand=True)
        self.chat.tag_configure("user", foreground=ACCENT, font=("Microsoft JhengHei UI", 11, "bold"))
        self.chat.tag_configure("assistant", foreground="#9ac9ff", font=("Microsoft JhengHei UI", 11, "bold"))
        self.chat.tag_configure("note", foreground=MUTED)
        feedback = tk.Frame(main, bg=BG, pady=8)
        feedback.grid(row=1, column=0, sticky="ew")
        self.good_btn = ttk.Button(feedback, text="有幫助", command=lambda: self.rate(1))
        self.good_btn.pack(side="left")
        self.bad_btn = ttk.Button(feedback, text="需要改進／更正", command=lambda: self.rate(-1))
        self.bad_btn.pack(side="left", padx=6)
        self.context_btn = ttk.Button(feedback, text="查看本次參考", command=self.inspect_context)
        self.context_btn.pack(side="left")
        self.open_chat_goal_btn = ttk.Button(feedback, text='開啟這項工作', command=self.open_chat_goal)
        self.chat_reply_draft_btn = ttk.Button(feedback, text='帶入答覆草稿', command=self.open_chat_reply_draft)
        self.input = tk.Text(main, height=4, bg=PANEL, fg=FG, insertbackground=FG,
            wrap="word", relief="flat", padx=12, pady=10, font=("Microsoft JhengHei UI", 11))
        self.input.grid(row=2, column=0, sticky="ew")
        self.input.bind("<Control-Return>", lambda event: self.send())
        actions = tk.Frame(main, bg=BG, pady=10)
        actions.grid(row=3, column=0, sticky="ew")
        destination = "由本機模型回答" if self.local_model else "參考內容會傳給 Codex"
        tk.Label(actions, text="Ctrl + Enter 傳送  ·  " + destination, bg=BG, fg=MUTED).pack(side="left")
        self.send_btn = ttk.Button(actions, text="傳送", command=self.send)
        self.send_btn.pack(side="right")
        self.stop_btn = ttk.Button(actions, text="停止", command=self.cancel.set, state="disabled")
        self.stop_btn.pack(side="right", padx=6)
        self.retry_btn = ttk.Button(actions, text='重試最後一題', command=self.retry_answer)
        self.retry_btn.pack(side='right', padx=6)
        self.status = tk.StringVar(value="就緒 · 程式版本、記憶與對話保存在本機")
        tk.Label(root, textvariable=self.status, bg=BG, fg=MUTED, anchor="w", padx=24, pady=10).grid(row=3, column=0, sticky="ew")
        self.reminder_frame = tk.Frame(root, bg=PANEL, padx=18, pady=8)
        self.reminder_frame.grid(row=2, column=0, sticky='ew')
        reminder_content = tk.Frame(self.reminder_frame, bg=PANEL);reminder_content.pack(fill='x')
        self.reminder_text = tk.Text(reminder_content, bg=PANEL, fg=FG, wrap='word', height=4, width=40,
                                    state='disabled', relief='flat', font=('Microsoft JhengHei UI',10))
        reminder_scroll = ttk.Scrollbar(reminder_content, command=self.reminder_text.yview)
        self.reminder_text.configure(yscrollcommand=reminder_scroll.set)
        reminder_scroll.pack(side='right',fill='y');self.reminder_text.pack(fill='x',expand=True)
        reminder_controls = tk.Frame(self.reminder_frame, bg=PANEL);reminder_controls.pack(fill='x', pady=(4,0))
        self.reminder_open = ttk.Button(reminder_controls, text='查看全部', command=self.open_reminder);self.reminder_open.pack(side='left')
        self.reminder_snooze = ttk.Button(reminder_controls, text='15分鐘後提醒', command=lambda: self.reminder_action(True));self.reminder_snooze.pack(side='left', padx=6)
        self.reminder_dismiss = ttk.Button(reminder_controls, text='今日關閉', command=lambda: self.reminder_action(False));self.reminder_dismiss.pack(side='left')
        self.reminder_frame.grid_remove()
        sessions = store.sessions()
        self.sid = sessions[0]["id"] if sessions else store.new_session()
        from .chat_draft_ui import DraftEditor
        self.drafts = DraftEditor(self, main)
        image_bar = ttk.Frame(main)
        image_bar.grid(row=5, column=0, sticky='ew')
        self.image_btn = ttk.Button(image_bar, text='聊天圖片…', command=self.choose_images)
        self.image_btn.pack(side='left')
        self.image_notice = tk.StringVar(value='未選取圖片。')
        ttk.Label(image_bar, textvariable=self.image_notice, wraplength=500).pack(side='left', padx=8)
        self.refresh_sessions()
        self.render()
        root.after(100, self.poll)
        self.reminder_timer = root.after(1000, self.poll_reminders)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def self_improve(self):
        from .evolution_ui import EvolutionWindow
        if self.local_model:
            return EvolutionWindow(self.root, local_engine=self.assistant.engine)
        return EvolutionWindow(self.root)

    def goal_from_chat(self):
        if self.busy:
            return
        from .autonomy_ui import AutonomousWindow
        draft = self.input.get('1.0', 'end').strip()
        recent = None
        if not draft:
            from .issued_text import chat_request
            with self.store.connect() as db:
                recent = chat_request(db, self.sid)
            draft = recent[0] if recent else '依照本對話已確認的需求，完成可處理的工作並提供可核對的成果。'
        # A new draft must not overwrite another goal window's unsaved objective.
        view = AutonomousWindow(self.root, self.store, self.sid, self.assistant.engine,
                                from_chat=True, initial_objective=draft, discuss_report=self.discuss_goal_report,
                                revision_preview=recent)
        self.autonomous_windows.append(view)

    def autonomous_goals(self, sid=None, gid=None):
        from .autonomy_ui import AutonomousWindow
        sid = sid or self.sid
        self.autonomous_windows = [window for window in self.autonomous_windows if window.window.winfo_exists()]
        existing = next((window for window in self.autonomous_windows if window.sid == sid), None)
        if existing is None:
            existing = AutonomousWindow(self.root, self.store, sid, self.assistant.engine,
                                        discuss_report=self.discuss_goal_report)
            self.autonomous_windows.append(existing)
        if gid:
            existing.reveal_goal(gid)
        existing.window.lift()
        return existing

    def _refresh_chat_goal(self):
        from .autonomy_status import chat_goal_link
        try:
            link = chat_goal_link(self.store, self.sid, self.last_answer)
        except (ValueError, OSError, sqlite3.Error):
            link = None
        if link:
            self.open_chat_goal_btn.pack(side='left', padx=(6, 0))
        else:
            self.open_chat_goal_btn.pack_forget()
        if link and link['reply_basis']:
            self.chat_reply_draft_btn.pack(side='left', padx=(6, 0))
        else:
            self.chat_reply_draft_btn.pack_forget()
        return link

    def open_chat_goal(self):
        if self.busy or self.closing:
            return
        if link := self._refresh_chat_goal():
            gid = link['goal_id']
            if self.autonomous_goals(self.sid, gid).listing.exists(gid):
                return
        self.status.set('目前無法核對這項工作，請重新查詢。')

    def open_chat_reply_draft(self):
        if self.busy or self.closing:
            return
        from .autonomy_status import chat_reply_draft
        link = self._refresh_chat_goal()
        selected = self.chat.tag_ranges('sel')
        span = self.chat_user_ranges.get(link['user_message_id']) if link else None
        if (not span or len(selected) != 2 or self.chat.compare(selected[0], '<', span[0])
                or self.chat.compare(selected[1], '>', span[1])):
            self.status.set('請在這次回答所對應的使用者訊息中選取答案，再按「帶入答覆草稿」。')
            return
        offset = len(self.chat.get(span[0], selected[0]))
        try:
            draft = chat_reply_draft(self.store, self.sid, self.last_answer, link['user_message_id'],
                                     offset, self.chat.get(*selected))
        except (ValueError, UnicodeError, OSError, sqlite3.Error) as exc:
            self.status.set(str(exc))
            return
        view = self.autonomous_goals(self.sid, draft['goal_id'])
        if view.listing.exists(draft['goal_id']) and view.add_reply(draft=draft):
            self.status.set('請在原工作的答覆視窗核對草稿。')
        else:
            self.status.set('目前無法打開此工作的答覆視窗，請回原工作核對。')

    def discuss_goal_report(self, sid, gid):
        if self.closing or self.busy:
            raise ValueError('請先等候聊天流程結束；關閉期間不能帶入成果。')
        if sid != self.sid:
            raise ValueError('請先在主視窗切換到這項工作的原對話，再帶入成果；目前聊天與草稿保留。')
        if not self.drafts.flush():
            raise ValueError('目前聊天草稿尚未保存或需要核對；請先處理草稿提示，再帶入成果。')
        from .goal_discussion import stage
        saved = stage(self.store, sid, gid, expected_revision=self.drafts.base['revision'])
        self.drafts.base = saved
        self.drafts.replace(saved['content'])
        self.drafts.notice.set('已帶入歷史成果並保留原問題 · 草稿已存本機，請核對後自行送出。')
        self.root.lift()
        self.input.focus_set()

    def refresh_review_count(self):
        from .goal_review import snapshot
        count = snapshot(self.store, limit=1)['visible_count']
        self.review_btn.configure(text=f'接續與回顧（{count}）')

    def review_goals(self):
        from .goal_review_ui import GoalReviewWindow
        GoalReviewWindow(self.root, self.store, self.autonomous_goals, self.refresh_review_count)

    def reminder_settings(self):
        from .reminder_ui import ReminderWindow
        return ReminderWindow(self.root, self.store, self.check_reminders)

    def check_reminders(self):
        from . import reminders
        if self.closing:
            return
        try:
            busy = self.busy or any(window.busy for window in self.autonomous_windows + self.memory_draft_windows)
            self.reminder_notice = reminders.check(self.store, busy=busy)
            if self.reminder_notice:
                content = reminders.describe(self.reminder_notice)
                if content != self.reminder_text.get('1.0','end-1c'):
                    self.reminder_text.configure(state='normal')
                    self.reminder_text.delete('1.0','end');self.reminder_text.insert('1.0',content)
                    self.reminder_text.configure(state='disabled')
                self.reminder_frame.grid()
            else:
                self.reminder_frame.grid_remove()
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.reminder_notice = None
            self.reminder_frame.grid_remove()
            self.status.set('回顧提醒暫時無法檢查：' + str(exc))

    def poll_reminders(self):
        self.reminder_timer = None
        if self.closing:
            return
        self.check_reminders()
        self.reminder_timer = self.root.after(30000, self.poll_reminders)

    def reminder_action(self, snooze):
        from . import reminders
        if not self.reminder_notice:
            return
        try:
            reminders.respond(self.store, self.reminder_notice['token'], snooze=snooze)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.status.set(str(exc))
        self.check_reminders()

    def open_reminder(self):
        self.review_goals()
        self.reminder_action(False)

    def refresh_sessions(self):
        self.session_rows = self.store.sessions()
        self.session_list.delete(0, "end")
        for i, row in enumerate(self.session_rows):
            self.session_list.insert("end", row["title"])
            if row["id"] == self.sid:
                self.session_list.selection_set(i)

    def append(self, role, text):
        self.chat.configure(state="normal")
        label = {"user": "你", "assistant": "助理", "note": "提示"}[role]
        self.chat.insert("end", label + "\n", role)
        start = self.chat.index('end-1c')
        self.chat.insert("end", text)
        end = self.chat.index('end-1c')
        self.chat.insert("end", "\n\n")
        self.chat.configure(state="disabled")
        self.chat.see("end")
        return start, end

    def render(self):
        self.refresh_image_notice()
        self.refresh_review_count()
        from .answer_runs import recover, runs, ERROR_LABELS
        recovery_notice = ''
        try:
            recover(self.store, self.sid)
        except (OSError, sqlite3.Error, ValueError):
            recovery_notice = '目前無法核對本機回答流程的工作鎖；沒有將進行中紀錄改成中斷。'
        attempts = {}
        for run in reversed(runs(self.store, self.sid)):
            attempts[run['user_message_id']] = run
        self.chat.configure(state="normal")
        self.chat.delete("1.0", "end")
        self.chat.configure(state="disabled")
        if recovery_notice:
            self.append('note', recovery_notice)
        rows = self.store.messages(self.sid, 500)
        from .document_calculation import scenario_ids
        document_scenarios = scenario_ids(self.store, rows)
        self.last_answer = None
        self.chat_user_ranges = {}
        if not rows:
            self.append("note", "告訴我你想完成什麼。\n我可以協助釐清需求、規劃步驟、分析問題與檢查解法。\n\n你可以在「管理長期記憶」保存偏好，並對回答留下更正。")
        for row in rows:
            content = row['content']
            if row['id'] in document_scenarios:
                content = f'文件試算回答 #{row["id"]}\n' + content
            span = self.append(row["role"], content)
            if row['role'] == 'user':
                self.chat_user_ranges[row['id']] = span
            attempt = attempts.get(row['id'])
            if attempt and attempt['status'] != 'succeeded':
                self.append('note', '回答狀態：' + ('本機流程尚未保存完成狀態。' if attempt['status'] == 'running' else
                    ERROR_LABELS.get(attempt['error_code'], ERROR_LABELS['unexpected_error'])))
            if row["role"] == "assistant":
                self.last_answer = row["id"]
        if rows and rows[-1]['role'] != 'assistant':
            self.last_answer = None
        self._refresh_chat_goal()

    def new_session(self):
        if self.busy:
            return
        if not self.drafts.flush():
            return
        self.drafts.switch(self.store.new_session())
        self.refresh_sessions()
        self.render()

    def select_session(self, event=None):
        selection = self.session_list.curselection()
        if selection and not self.busy:
            self.drafts.switch(self.session_rows[selection[0]]["id"])
            self.refresh_sessions()
            self.render()

    def set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"
        for widget in (self.send_btn, self.new_btn, self.session_list, self.good_btn, self.bad_btn,
                       self.context_btn, self.open_chat_goal_btn, self.chat_reply_draft_btn,
                       self.retry_btn, self.chat_goal_btn):
            widget.configure(state=state)
        self.stop_btn.configure(state="normal" if busy else "disabled")
        if hasattr(self, 'image_btn'):
            self.image_btn.configure(state=state)

    def refresh_image_notice(self):
        if not hasattr(self, 'image_notice'):
            return
        ids = getattr(self, 'image_selections', {}).get(self.sid, ())
        self.image_notice.set(f'每次傳送會附上 {len(ids)} 張圖片 · 可在圖片視窗取消附圖' if ids else '未選取圖片 · 文字草稿不保存圖片選取')

    def choose_images(self):
        if self.busy or self.closing:
            return
        from .image_ui import ImageWindow
        def apply(sid, ids):
            if self.busy or self.closing or self.sid != sid:
                raise ValueError('聊天狀態或對話已改變，請回原對話重新選取圖片。')
            self.image_selections[sid] = ids
            self.refresh_image_notice()
        return ImageWindow(self.root, self.store, self.sid, self.image_selections.get(self.sid, ()), apply)

    def retry_answer(self):
        if self.busy:
            return
        from .answer_runs import retry_target
        try:
            retry_target(self.store, self.sid)
        except (ValueError, OSError, sqlite3.Error) as exc:
            messagebox.showinfo('無法重試', str(exc), parent=self.root)
            return
        self.cancel.clear()
        self.set_busy(True)
        self.status.set('重試最後一題：如有附圖會沿用原副本，記憶與文件採目前版本；不重複新增問題。')
        sid = self.sid
        def work():
            try:
                self.events.put(('answer', self.assistant.retry(sid, self.cancel)))
            except Exception as exc:
                self.events.put(('error', str(exc)))
        start_worker(work, lambda error: self.events.put(('error', error)), daemon=True)

    def send(self):
        if self.busy:
            return "break"
        question = self.input.get("1.0", "end").strip()
        if not question:
            return "break"
        if len(question) > MAX_QUESTION_CHARS:
            messagebox.showinfo("問題太長", "請將問題縮短至 16000 字內。")
            return "break"
        draft = self.drafts.prepare_send()
        if draft is None:
            return "break"
        self.cancel.clear()
        self.set_busy(True)
        self.status.set("思考中… 可按「停止」中止本次回答")
        sid = self.sid

        def work():
            try:
                self.events.put(("answer", self.assistant.ask(sid, question, self.cancel, draft=draft, **image_options)))
            except Exception as exc:
                self.events.put(("error", {'message': str(exc), 'question': question}))
        selected_images = tuple(getattr(self, 'image_selections', {}).get(sid, ()))
        image_options = {'image_ids': selected_images} if selected_images else {}
        if start_worker(work, lambda error: self.events.put(('error', error)), daemon=True):
            self.input.delete('1.0', 'end')
            self.append('user', question)
        return "break"

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                self.set_busy(False)
                self.drafts.finish()
                self.refresh_sessions()
                self.render()
                if kind == "answer":
                    self.last_answer = value["id"]
                    ids = ", ".join(map(str, value["memory_ids"])) or "無"
                    if value.get('response_mode') == 'local_memory':
                        self.status.set('本機記憶操作已回覆 · 未呼叫模型 · 可查看本次操作紀錄')
                    elif value.get('response_mode') == 'local_calculation':
                        self.status.set('本機精確計算已完成 · 未呼叫模型 ·「查看本次參考」可核對算式與運算紀錄')
                    elif value.get('response_mode') == 'local_document_calculation':
                        self.status.set('文件數值已核對 · 未呼叫模型 ·「查看本次參考」可核對指定來源')
                    elif value.get('response_mode') == 'local_transcription':
                        self.status.set('本機逐字轉錄已完成 · 未呼叫模型 ·「查看本次參考」可核對原文、空白與字元數')
                    elif value.get('response_mode') == 'local_evidence':
                        self.status.set('本機條件核對已完成 ·「查看本次參考」可核對原文、反例及觀察分支')
                    else:
                        self.status.set("回答已存本機 · 記憶：" + ids + f' · 早期摘錄：{len(value["excerpt_ids"])} 則 · 文件：{value["document_count"]} 個 · 圖片：{value.get("image_count",0)} 張')
                else:
                    if isinstance(value, dict):
                        value = value['message']
                    self.append("note", value)
                    self.status.set("本次未完成；可重新提問")
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def rate(self, rating):
        if not self.last_answer:
            return
        correction = ""
        if rating < 0:
            correction = simpledialog.askstring("更正回答", "哪裡需要改善？正確答案或期望做法是什麼？", parent=self.root)
            if correction is None:
                return
        self.store.rate(self.last_answer, rating, correction)
        if correction and messagebox.askyesno("保存經驗", "也把這段更正保存成長期記憶，供相關問題參考？"):
            self.store.remember(correction, "lesson")
        self.status.set("已記錄回饋；這會用於改進流程，不會自動修改模型權重")

    def memories(self):
        from .memory_ui import MemoryWindow
        MemoryWindow(self.root, self.store)

    def draft_memories(self):
        from .memory_draft_ui import MemoryDraftWindow
        self.memory_draft_windows.append(MemoryDraftWindow(self.root,self.store,self.sid,self.assistant.engine))

    def companion_settings(self):
        from .companion_ui import CompanionWindow
        CompanionWindow(self.root, self.store)

    def edit_brief(self):
        from .context_ui import BriefWindow
        BriefWindow(self.root, self.store, self.sid)

    def manage_documents(self):
        if self.closing:
            return
        from .document_ui import DocumentWindow
        DocumentWindow(self.root, self.store, self.sid)

    def evaluation_reports(self):
        if self.closing:
            return
        from .evaluation_ui import EvaluationWindow
        EvaluationWindow(self.root, self.store.path.parent / 'evaluations')

    def backups(self):
        if self.closing:
            return
        from .backup_ui import BackupWindow
        BackupWindow(self.root, self.store)

    def work_tools(self):
        if self.closing:
            return
        from .task_ui import TaskWindow
        TaskWindow(self.root, self.store, self.sid, engine=self.assistant.engine)

    def inspect_context(self):
        from .context_ui import show_context
        show_context(self.root, self.store, self.last_answer)

    def feedback_report(self):
        from .feedback_ui import FeedbackWindow
        FeedbackWindow(self.root, self.store, allow_code_changes=not self.local_model)

    def learning_queue(self):
        from .learning_ui import LearningWindow
        return LearningWindow(self.root, self.store)

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", initialdir=self.store.path.parent,
                                          filetypes=[("JSON", "*.json")])
        if path:
            self.store.export_session(self.sid, path)
            self.status.set("對話已匯出：" + path)

    def close(self):
        if not self.busy and not self.drafts.flush():
            self.closing = False
            self.root._assistant_closing = False
            self.status.set('聊天草稿尚未保存，視窗保留；請核對草稿或修正保存問題後再關閉。')
            if self.reminder_timer is None:
                self.reminder_timer = self.root.after(1000, self.poll_reminders)
            return
        self.closing = True
        self.root._assistant_closing = True
        if self.reminder_timer is not None:
            self.root.after_cancel(self.reminder_timer)
            self.reminder_timer = None
        self.cancel.set()
        for window in self.autonomous_windows + self.memory_draft_windows:
            window.cancel.set()
        evolution_windows = getattr(self.root, '_assistant_evolution_windows', [])
        for window in evolution_windows:
            window.request_shutdown()
        data_windows = list(getattr(self.root, '_assistant_data_windows', []))
        for window in data_windows:
            window.request_shutdown()
        data_active = any(window.active() for window in data_windows)
        if self.busy or data_active or any(window.busy for window in self.autonomous_windows + self.memory_draft_windows + evolution_windows):
            self.status.set('正在等候自我改進停止；已開始的套用／提交會完成後再關閉。'
                            if any(window.busy for window in evolution_windows) else '正在停止工作並等候資料處理收尾…'
                            if data_active else '正在停止推理引擎…')
            self.root.after(200, self.close)
        else:
            self.drafts.stop_timer()
            self.root.destroy()


def run(store, engine):
    root = tk.Tk()
    App(root, store, engine)
    root.mainloop()
