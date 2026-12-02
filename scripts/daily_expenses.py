"""Exact totals for complete, explicitly scoped expense lists in the current message."""
import hashlib
import json
import re
import uuid
from decimal import Decimal

from scripts import daily_conditions, daily_clearance, daily_container_id, daily_counts, daily_deadline, daily_dialogue, daily_criteria, daily_explicit_json, daily_identifiers, daily_meeting, daily_meeting_lookup, daily_necessary, daily_stock
from assistant import answer_runs, approval_ledger, confirmed_answer_read, confirmed_source_chat, document_chat_compare, document_line_copy, expression_math, project_history, project_source, web_ability_review, web_capabilities, web_exact_tools, web_game, web_learning_status
from assistant import chat_message_compare, github_change, github_change_diff, github_followup, github_public, github_review, github_source, previous_reply, project_sync, web_game_revision, web_tool_continue
from assistant import reference_lookup
from assistant import confirmed_json_delivery, document_handoff, document_handoff_choice
from assistant import batch_choice_read
from scripts import daily_repair
from assistant.context import CURRENT_MESSAGE_ONLY, IMPORTED_DOCUMENTS_ONLY, current_message_only, imported_documents_only
from assistant.documents import retrieve_documents
from assistant.engine import IIS_CHAT_INTERFACE, Assistant, EngineError, make_context, render_prompt
from scripts.learning.runtime import chat_timing, chat_token_usage, report_chat_stage, web_chat_routes_allowed, web_lookup_allowed

NAME = r'[\u4e00-\u9fff]{1,12}'
AMOUNT = r'(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,2})?'
ITEM = rf'(?P<name>{NAME})\s*(?P<amount>{AMOUNT})\s*(?P<currency>美元|元)'
STATUS = r'(?:已核准|待核准|待審|已駁回)'
OUTPUT = re.compile(r'(?:請)?只(?:回傳|輸出|回答|回覆)(?:合計的)?(?:阿拉伯)?(數字|整數)[。！]?$')
SCOPE = re.compile(r'(?:核銷規則[：:])?(?:請)?只(?:統計|加總|計入)(?:狀態為)?已核准的?(新台幣)?(?:支出|款項|項目|金額)')
TOTAL = re.compile(r'(?:已)?核准(?:的)?(?:金額|款項)(?:共|合計|總計)?(?:多少|是多少)[？?]?')
UNSAFE_LABEL = re.compile(r'核准|待審|駁回|更正|假設|如果|除非|只|其餘|各|每|扣|折|含稅|未稅|合計|小計|共計|另有|不是|原本|改為|尚未|不要|僅|排除|退費|退款|折讓|抵銷|預估|原價|是否|按|忽略|不|勿|別|預計|上限|至少|最多|幣|美金|日圓|英鎊|歐元|港元|負數')


def rows(text, status=None):
    result = []
    pattern = ITEM if status else ITEM + rf'\s*(?P<status>{STATUS})'
    for raw in re.split(r'[、，,；;與及和]' if status else r'[、，,；;]', text):
        match = re.fullmatch(pattern, raw.strip())
        if not match or UNSAFE_LABEL.search(match['name']):
            return None
        result.append(dict(source=raw.strip(), name=match['name'], amount=match['amount'],
                           currency=match['currency'], status=status or match['status']))
    return result


def parse(question):
    if len(question) > 2048:
        return None
    text = re.sub(r'[，,]\s*(?=(?:請)?只(?:回傳|輸出|回答|回覆))', '。', question.strip())
    fields = re.split(r'[。！？?\n]+', text.rstrip('。！'))
    # The complete message must comprise a list, a scope, optional corrections and a format.
    if not fields or not (output := OUTPUT.fullmatch(fields[-1].strip())):
        return None
    fields = [f.strip() for f in fields[:-1]]
    if len(fields) < 2:
        return None
    scope = SCOPE.fullmatch(fields[0])
    if scope:
        currency = '元' if scope[1] else None
        entries = rows(re.sub(r'^明細[：:]', '', fields[1]))
        edits = fields[2:]
    elif TOTAL.fullmatch(fields[-1]):
        currency = None
        body = fields[0]
        grouped = re.fullmatch(r'(?:(?:修繕|核銷|報支|請款|採購|支出|費用)單)?只核准(.+?)[，,]另有待核准(.+)', body)
        if grouped:
            approved, pending = rows(grouped[1], '已核准'), rows(grouped[2], '待核准')
            entries = approved + pending if approved and pending else None
        else:
            entries = rows(body)
        edits = fields[1:-1]
    else:
        return None
    if not entries or len(entries) > 24 or len(edits) > 8:
        return None
    if currency is None and len({r['currency'] for r in entries}) != 1:
        return None
    changes = []
    for text in edits:
        correction = re.fullmatch(rf'更正[：:]\s*({NAME})\s*改為({STATUS})', text)
        if not correction:
            return None
        matched = [r for r in entries if r['name'] == correction[1]]
        if len(matched) != 1:
            return None
        entry = matched[0]
        changes.append(dict(source=text, name=entry['name'], before=entry['status'], after=correction[2]))
        entry['status'] = correction[2]
    for entry in entries:
        entry['included'] = entry['status'] == '已核准' and (currency is None or currency == entry['currency'])
    return dict(schema='approved_expense_total_v1', currency=currency or entries[0]['currency'],
                rows=entries, changes=changes, output='integer' if output[1]=='整數' else 'decimal')


TARGET = rf'(?:第\s*(?P<position>[1-9][0-9]?)\s*項\s*)?(?P<name>{NAME})\s*改為(?P<status>{STATUS})'
PREVIOUS = re.compile(rf'(?:請)?(?:把|將)上一筆核銷的\s*{TARGET}[，,]\s*(?:請)?(?:重新加總|重算)[。！]?')
CORRECTION = re.compile(rf'更正[：:]\s*{TARGET}[，,]\s*(?:請)?(?:重新加總|重算)(?:上一筆核銷)?[。！]?')


ROW_REPLY = re.compile(r'第\s*([0-9０-９]{1,3})\s*項[。！]?')


def selection_prompt(ledger, pending, total):
    options = [f'第{i}項（{row["amount"]} {row["currency"]}，{row["status"]}）'
               for i, row in enumerate(ledger['rows'], 1) if row['name'] == pending['name']]
    return (f'目前核准總額為 {total}。你要把哪一筆「{pending["name"]}」改為{pending["status"]}？'
            + '、'.join(options) + '。請回覆列號，例如「' + options[0].split('（')[0] + '」。')


def previous_answer(store, sid, before=None):
    # Never skip unrelated messages to find an older calculation.
    with store.connect() as db:
        return db.execute(
            'SELECT a.id,a.content,u.id AS uid,u.content AS question,r.context_json,c.payload FROM messages a '
            'JOIN answer_runs r ON r.answer_message_id=a.id AND r.session_id=a.session_id '
            "JOIN messages u ON u.id=r.user_message_id AND u.session_id=a.session_id AND u.role='user' "
            'JOIN answer_contexts c ON c.message_id=a.id WHERE a.session_id=? '
            'AND a.id=(SELECT id FROM messages WHERE session_id=? AND (? IS NULL OR id<?) ORDER BY id DESC LIMIT 1) '
            "AND a.role='assistant' AND r.status='succeeded'", (sid, sid, before, before)).fetchone()


def source_ref(row):
    return dict(answer_id=row['id'], sha256=hashlib.sha256(row['payload'].encode('utf8')).hexdigest())


def preceding_receipt(store, sid, before=None, *, pending_only=False, allow_pending=True):
    row = previous_answer(store, sid, before)
    if row:
        context = json.loads(row['payload'])
        ledger = context.get('expense_ledger')
        receipt = context.get('calculation', {})
        initial = json.loads(row['context_json'])
        pending = context.get('expense_selection')
        if pending_only and pending is None:
            return None
        if (isinstance(ledger, dict) and ledger.get('schema') == 'approved_expense_total_v1'
                and context.get('response_mode') == 'local_calculation'
                and isinstance(receipt, dict) and receipt.get('schema') == 'approved_expense_calculation_v1'
                and receipt.get('model_called') is False and receipt.get('status') == 'complete'
                and pending == initial.get('expense_selection')
                and row['question'] == context['current_request'] == initial['current_request']
                and ledger == initial.get('expense_ledger') and context.get('expense_source') == initial.get('expense_source')):
            total = receipt['result']['exact']
            if '/' in total:
                total = receipt['result']['decimal']
            expected = total
            if pending is not None:
                if not allow_pending:
                    raise ValueError('核銷選項來源不符，請重新提供明細。')
                origin, source, _ = preceding_receipt(store, sid, row['uid'], allow_pending=False)
                request = PREVIOUS.fullmatch(row['question']) or CORRECTION.fullmatch(row['question'])
                if (source != context.get('expense_source') or origin != ledger or not request
                        or pending != dict(name=request['name'], status=request['status']) or request['position']
                        or sum(r['name'] == pending['name'] for r in ledger['rows']) < 2):
                    raise ValueError('核銷選項或原始明細已變更。')
                expected = selection_prompt(ledger, pending, total)
            if row['content'] == expected:
                return ledger, source_ref(row), pending
    elif pending_only:
        return None
    raise ValueError('請提供本次要更正的核銷明細；這段對話上一則回答沒有可接續的核銷紀錄。')


def apply_followup(ledger, target, question, *, can_prompt=False):
    name, position = target['name'], target['position']
    named = [(i, row) for i, row in enumerate(ledger['rows'], 1) if row['name'] == name]
    if not named:
        raise ValueError('上一筆核銷沒有「' + name + '」。請確認項目原名或重新提供明細。')
    matches = [(i, row) for i, row in named if position is None or int(position) == i]
    if len(matches) != 1:
        if can_prompt and not position:
            return dict(name=name, status=target['status'])
        options = [f'第{i}項{name}（{r["amount"]} {r["currency"]}，{r["status"]}）' for i, r in named]
        raise ValueError('請指定要更正的列：' + '、'.join(options) + '。例如「把上一筆核銷的第'
                         + str(named[0][0]) + '項' + name + '改為' + target['status'] + '，重新加總」。')
    if len(ledger['changes']) >= 32:
        raise ValueError('這份明細已有 32 次更正；請重新提供完整明細。')
    i, row = matches[0]
    ledger['changes'].append(dict(source=question, name=name, position=i, before=row['status'], after=target['status']))
    row['status'] = target['status']
    row['included'] = row['status'] == '已核准' and row['currency'] == ledger['currency']


def stock_clarification_ids(db, sid, context, before):
    """Identify saved clarification answers immediately preceding a quantity-only user turn."""
    history = context['recent_conversation']
    current = dict(role='user', content=context['current_request'], message_id=before)
    checked = []
    for previous, reply in zip(history, [*history[1:], current]):
        if (previous['role'] != 'assistant' or previous['truncated'] or reply['role'] != 'user'
                or not daily_stock.BRIEF_COUNT.fullmatch(reply['content'])):
            continue
        row = db.execute("""SELECT m.id FROM messages m JOIN answer_contexts c ON c.message_id=m.id
            JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id
            WHERE m.id=? AND m.session_id=? AND m.role='assistant' AND m.content=? AND r.status='succeeded'
            AND json_extract(c.payload,'$.response_mode')='verified_inventory'
            AND json_extract(c.payload,'$.inventory_check.schema') IN ('stock_opening_clarification_v1','stock_event_clarification_v1')
            AND json_extract(c.payload,'$.inventory_check.delivered')=m.content
            AND NOT EXISTS (SELECT 1 FROM messages n WHERE n.session_id=m.session_id AND n.id>m.id AND (? IS NULL OR n.id<?))""",
            (previous['message_id'], sid, previous['content'], reply['message_id'], reply['message_id'])).fetchone()
        if row:
            checked.append(row['id'])
    return checked


class DailyAssistant(Assistant):
    def __init__(self, store, engine, *, default_chat=False, **options):
        super().__init__(store, engine, **options)
        self.default_chat = default_chat

    def _web_chat_can_read_imported_documents(self):
        return (self.allow_local_evidence and getattr(self.engine, 'interface', None) == IIS_CHAT_INTERFACE
                and web_chat_routes_allowed())

    def _uses_only_imported_documents(self, question):
        return (imported_documents_only(question) and not current_message_only(question)
                and self._web_chat_can_read_imported_documents())

    def prepare_context(self, sid, question, exclude_message_id=None):
        if self._uses_only_imported_documents(question):
            context = make_context(question, [], [])
            documents = self.store.documents(sid, include_content=True)
            context.update(context_scope=IMPORTED_DOCUMENTS_ONLY, documents=retrieve_documents(question, documents),
                           engine_selection=self.engine.describe())
            return context
        context = super().prepare_context(sid, question, exclude_message_id)
        if (not self.default_chat and self.allow_local_calculation
                and context.get('context_scope') != CURRENT_MESSAGE_ONLY):
            if notice := daily_dialogue.notice_reference(context):
                context['notice_source'] = notice
            if repair := daily_repair.reference(context, retry_user_id=exclude_message_id):
                context['repair_handoff'] = repair
            focus = daily_identifiers.context_focus(context)
            if focus:
                context['identifier_request'] = focus
            if daily_stock.candidate(question):
                with self.store.connect() as db:
                    checked = stock_clarification_ids(db, sid, context, exclude_message_id)
                if checked:
                    context['stock_clarification_ids'] = checked
            inventory = daily_stock.context_hint(context)
            if inventory:
                context['inventory_reasoning'] = inventory
            elif resumed := daily_dialogue.resumed_topic(context):
                context['resumed_topic'] = resumed
            elif update := daily_dialogue.revision_focus(context):
                context['current_revision'] = update
            clearance = daily_clearance.opening_reference(context)
            if clearance:
                context['door_measurements'] = clearance
            elif evidence := daily_dialogue.feasibility_evidence(context):
                context['feasibility_evidence'] = evidence
        return context

    def complete_tool_reply(self, sid, question, origin, cancel, *, retry=None, draft=None):
        if not web_lookup_allowed(lookup_only=True):
            raise ValueError('請從網頁接續工具工作。')
        question = question.strip()
        with self.store.connect() as db:
            db.execute('BEGIN')
            latest = web_tool_continue.resolve(db, sid, question, before=retry['user_message_id'] if retry else None)
        if latest != origin:
            raise ValueError('待補的工具工作已變更，請重新載入對話。')
        plan = web_tool_continue.capture(question, origin, cancel)
        mode = web_tool_continue.mode(plan['draft'])
        field = web_tool_continue.FIELDS[mode]
        context = make_context(question, [], [])
        context.update(response_mode=mode, documents={'catalog': [], 'excerpts': []}, **{field: plan})
        report_chat_stage('chat_finalizing')
        return self._run_recorded(sid, question, context, lambda uid: web_tool_continue.evaluate(plan),
                                  cancel, retry, draft, field)

    def ask_confirmed_field(self, sid, question, parent, cancel=None, *, retry=None, draft=None,
                            schedule_parent=None, current_field_parent=None, line_choice_parent=None,
                            personal_format_reply_parent=None):
        if (not self.allow_local_evidence or getattr(self.engine, 'interface', None) != IIS_CHAT_INTERFACE
                or not web_lookup_allowed(lookup_only=True)):
            raise ValueError('這則查詢需要從本機聊天開啟確認原句查閱。')
        field = confirmed_answer_read.FIELD
        requested = {'parent': parent}
        if schedule_parent is not None:
            requested['schedule_parent'] = schedule_parent
        if current_field_parent is not None:
            requested['current_field_parent'] = current_field_parent
        if line_choice_parent is not None:
            requested['line_choice_parent'] = line_choice_parent
        if personal_format_reply_parent is not None:
            requested['personal_format_reply_parent'] = personal_format_reply_parent
        context = make_context(question, [], [])
        context.update(response_mode=confirmed_answer_read.MODE, documents={'catalog': [], 'excerpts': []},
                       **{field: requested})

        def exact(_):
            report_chat_stage('chat_finalizing')
            plan = context[field]
            return confirmed_answer_read.output(plan), {'plan': plan}

        return self._run_recorded(sid, question, context, exact, cancel, retry, draft, field)

    def read_answer_provenance(self, sid, question, plan, cancel=None, *, retry=None, draft=None):
        from assistant import web_answer_read

        if (not self.allow_local_evidence or getattr(self.engine, 'interface', None) != IIS_CHAT_INTERFACE
                or not web_lookup_allowed(lookup_only=True) or not web_answer_read.pinned_request(question)):
            raise ValueError('請從本機聊天查閱回答紀錄。')
        field = web_answer_read.FIELD
        context = make_context(question, [], [])
        context.update(response_mode=web_answer_read.MODE, documents={'catalog': [], 'excerpts': []}, **{field: plan})

        def read(_):
            report_chat_stage('chat_finalizing')
            return web_answer_read.evaluate(context[field])

        return self._run_recorded(sid, question, context, read, cancel, retry, draft, field)

    def read_web_capability(self, sid, question, plan, cancel=None, *, retry=None, draft=None):
        if (not self.allow_local_evidence or getattr(self.engine, 'interface', None) != IIS_CHAT_INTERFACE
                or not web_lookup_allowed()):
            raise ValueError('請從本機聊天查閱功能說明。')
        field = web_capabilities.FIELD
        context = make_context(question, [], [])
        context.update(response_mode=web_capabilities.MODE, documents={'catalog': [], 'excerpts': []}, **{field: plan})
        report_chat_stage('chat_finalizing')
        return self._run_recorded(sid, question, context, lambda uid: web_capabilities.evaluate(plan),
                                  cancel, retry, draft, field)

    def read_ability_review(self, sid, question, cancel=None, *, retry=None, draft=None):
        if (not self.allow_local_evidence or getattr(self.engine, 'interface', None) != IIS_CHAT_INTERFACE
                or not web_lookup_allowed(lookup_only=True)):
            raise ValueError('請從本機聊天查閱評測。')
        selected = web_ability_review.subject(self.engine.describe())
        with self.store.connect() as db:
            db.execute('BEGIN')
            plan = web_ability_review.capture(db, sid, question, selected)
        context = make_context(question, [], [])
        field = web_ability_review.FIELD
        context.update(response_mode=web_ability_review.MODE, documents={'catalog': [], 'excerpts': []}, **{field: plan})
        report_chat_stage('chat_finalizing')
        return self._run_recorded(sid, question, context, lambda _: web_ability_review.evaluate(plan),
                                  cancel, retry, draft, field, origin='local_tool')

    def ask_confirmed_json(self, sid, question, parent, cancel=None, *, retry=None, draft=None):
        if (not self.allow_local_evidence or getattr(self.engine, 'interface', None) != IIS_CHAT_INTERFACE
                or not web_lookup_allowed(lookup_only=True)):
            raise ValueError('這則 JSON 交件需要從本機聊天核對來源。')
        tool = confirmed_json_delivery
        context = make_context(question, [], [])
        context.update(response_mode=tool.MODE, **{tool.FIELD: {'parent': parent}})

        def deliver(_):
            report_chat_stage('chat_finalizing')
            plan = context[tool.FIELD]
            return tool.output(plan), {'plan': plan}

        return self._run_recorded(sid, question, context, deliver, cancel, retry, draft, tool.FIELD)

    def continue_document_handoff(self, sid, question, parent, cancel=None, *, retry=None, draft=None):
        if (not self.allow_local_evidence or getattr(self.engine, 'interface', None) != IIS_CHAT_INTERFACE
                or not web_lookup_allowed(lookup_only=True)):
            raise ValueError('附檔續交需要從本機聊天核對來源。')
        tool = document_handoff_choice
        context = make_context(question, [], [])
        context.update(response_mode=tool.MODE, **{tool.FIELD: {'parent': parent}})

        def deliver(_):
            report_chat_stage('chat_finalizing')
            plan = context[tool.FIELD]
            return tool.output(plan), {'plan': plan}

        return self._run_recorded(sid, question, context, deliver, cancel, retry, draft, tool.FIELD)

    def read_approval(self, sid, question, cancel=None, *, parent=None, retry=None, draft=None):
        context = make_context(question, [], [])
        context['response_mode'] = approval_ledger.MODE
        if parent is not None:
            context[approval_ledger.FIELD] = {'parent': parent}

        def resolve(_):
            report_chat_stage('chat_finalizing')
            return approval_ledger.evaluate(context[approval_ledger.FIELD])

        return self._run_recorded(sid, question, context, resolve, cancel, retry, draft,
                                  approval_ledger.FIELD, origin="local_tool")

    def read_batch(self, sid, question, cancel=None, *, parent=None, retry=None, draft=None):
        if (not self.allow_local_evidence or getattr(self.engine, 'interface', None) != IIS_CHAT_INTERFACE
                or not web_lookup_allowed()):
            raise ValueError('批次查閱需要從本機聊天核對來源。')
        context = make_context(question, [], [])
        context.update(response_mode=batch_choice_read.MODE, documents={'catalog': [], 'excerpts': []})
        if parent is not None:
            context[batch_choice_read.FIELD] = {'parent': parent}

        def read(_):
            report_chat_stage('chat_finalizing')
            plan = context[batch_choice_read.FIELD]
            return batch_choice_read.output(plan), {'plan': plan}

        return self._run_recorded(sid, question, context, read, cancel, retry, draft, batch_choice_read.FIELD)

    def continue_verified_work(self, sid, question, parent, cancel=None, *, retry=None, draft=None):
        return super()._ask(sid, question, cancel, retry=retry, draft=draft, local_work_parent=parent)

    def _ask(self, sid, question, cancel=None, retry=None, draft=None, image_ids=(), expected_scenario_search=None,
             *, confirmed_source_parent=None, expected_setting_parent=None, repair_upload=None, expected_formal_pending=None):
        question = question.strip()
        if expected_formal_pending is not None:
            return super()._ask(sid, question, cancel=cancel, retry=retry, draft=draft, image_ids=image_ids,
                                expected_formal_pending=expected_formal_pending)
        if (self.allow_local_evidence and getattr(self.engine, 'interface', None) == IIS_CHAT_INTERFACE
                and web_lookup_allowed() and confirmed_source_chat.natural_repair_request(question)):
            return super()._ask(sid, question, cancel, retry=retry, draft=draft, image_ids=image_ids,
                                repair_upload=repair_upload)
        if expected_setting_parent is not None:
            return super()._ask(sid, question, cancel, retry=retry, draft=draft, image_ids=image_ids,
                                expected_setting_parent=expected_setting_parent)
        if (self.allow_local_evidence and getattr(self.engine, 'interface', None) == IIS_CHAT_INTERFACE
                and web_lookup_allowed()):
            batch_parent = None
            if batch_choice_read.reply(question) and not image_ids:
                with self.store.connect() as db:
                    db.execute('BEGIN')
                    before = retry['user_message_id'] if retry else batch_choice_read.MAX_ID
                    batch_parent = batch_choice_read.resolve(db, sid, question, before)
            if batch_choice_read.lookup(question) or batch_parent:
                if image_ids:
                    raise ValueError('批次查閱使用對話中的文字紀錄，請先取消圖片選取。')
                return self.read_batch(sid, question, cancel, parent=batch_parent[0] if batch_parent else None,
                                       retry=retry, draft=draft)
        handoff_request = (self.allow_local_evidence and getattr(self.engine, 'interface', None) == IIS_CHAT_INTERFACE
                           and document_handoff.PREFIX.match(question))
        if handoff_request and retry:
            with self.store.connect() as db:
                previous = db.execute('SELECT context_json FROM answer_runs WHERE id=? AND session_id=?',
                                      (retry['id'], sid)).fetchone()
            handoff_request = previous is not None and json.loads(previous[0]).get('response_mode') == document_handoff.MODE
        if handoff_request:
            from scripts.learning.runtime import require_web_model
            require_web_model('chat')
            selection = self.engine.describe()
            if image_ids or selection.get('model') != 'Qwen3.8-27B':
                raise ValueError('附檔交件使用 Qwen3.8-27B 與文字附件。請先取消圖片選取。')
            context = make_context(question, [], [])
            context.update(response_mode=document_handoff.MODE, context_scope=document_handoff.MODE,
                           engine_selection=selection)

            def handoff(_):
                def reply(kind, data):
                    require_web_model('chat')
                    stage = {'kind': kind, 'data': data}
                    prompt = render_prompt({'current_request': question, 'context_scope': document_handoff.MODE,
                                            'engine_selection': selection, document_handoff.STAGE: stage})
                    return self.engine.answer_raw(prompt, cancel)

                result = document_handoff.produce(context[document_handoff.FIELD], reply)
                require_web_model('chat')
                report_chat_stage('chat_finalizing')
                return result

            return self._run_recorded(sid, question, context, handoff, cancel, retry, draft,
                                      document_handoff.FIELD, model=True)
        scoped_chat = self._web_chat_can_read_imported_documents()
        if confirmed_source_parent is None and scoped_chat and not image_ids:
            confirmed_source_parent = confirmed_source_chat.format_anchor(self.store, sid, question, retry)
        if expected_scenario_search is not None or confirmed_source_parent is not None or (
                scoped_chat and confirmed_source_chat.matches(question)):
            return super()._ask(sid, question, cancel=cancel, retry=retry, draft=draft, image_ids=image_ids,
                                expected_scenario_search=expected_scenario_search, confirmed_source_parent=confirmed_source_parent)
        if self.allow_local_evidence and not image_ids:
            if getattr(self.engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed():
                if previous_reply.numbered_copy_matches(question, store=self.store, sid=sid,
                                                       before=retry['user_message_id'] if retry else 2**63 - 1):
                    context = make_context(question, [], [])
                    context.update(response_mode=previous_reply.NUMBERED_COPY_MODE, documents={'catalog': [], 'excerpts': []})

                    def copy(_):
                        report_chat_stage('chat_finalizing')
                        plan = context[previous_reply.NUMBERED_COPY_FIELD]
                        return previous_reply.numbered_copy_text(plan), {'plan': plan}

                    return self._run_recorded(sid, question, context, copy, cancel, retry, draft,
                                              previous_reply.NUMBERED_COPY_FIELD)
                if chat_message_compare.matches(question, store=self.store, sid=sid,
                                                before=retry['user_message_id'] if retry else 2**63 - 1):
                    context = make_context(question, [], [])
                    context.update(response_mode=chat_message_compare.MODE, documents={'catalog': [], 'excerpts': []})

                    def compare(_):
                        report_chat_stage('chat_finalizing')
                        plan = context[chat_message_compare.FIELD]
                        return chat_message_compare.output(plan, cancel), {'plan': plan}

                    return self._run_recorded(sid, question, context, compare, cancel, retry, draft, chat_message_compare.FIELD)
                if github_change_diff.request(question) is not None:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        origin = github_change_diff.resolve(db, sid, question,
                                                            before=retry['user_message_id'] if retry else None)
                    plan = github_change_diff.capture(question, origin, cancel)
                    context = make_context(question, [], [])
                    context.update(response_mode=github_change_diff.MODE, documents={'catalog': [], 'excerpts': []},
                                   **{github_change_diff.FIELD: plan})
                    return self._run_recorded(sid, question, context, lambda uid: github_change_diff.evaluate(plan, cancel),
                                              cancel, retry, draft, github_change_diff.FIELD)
                if github_change.request(question) is not None:
                    report_chat_stage('chat_context')
                    plan = github_change.capture(question, cancel)
                    context = make_context(question, [], [])
                    context.update(response_mode=github_change.MODE, documents={'catalog': [], 'excerpts': []},
                                   **{github_change.FIELD: plan})
                    return self._run_recorded(sid, question, context, lambda uid: github_change.evaluate(plan),
                                              cancel, retry, draft, github_change.FIELD)
                if github_followup.request(question) is not None:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        mid, selected = github_followup.resolve(db, sid, question,
                                                                before=retry['user_message_id'] if retry else None)
                    source = github_source.read_file(selected, cancel)
                    plan = {'request': question, 'message_id': mid, 'source': source}
                    context = make_context(question, [], [])
                    context.update(response_mode=github_followup.MODE, documents={'catalog': [], 'excerpts': []},
                                   **{github_followup.FIELD: plan})
                    return self._run_recorded(sid, question, context, lambda uid: github_followup.evaluate(plan),
                                              cancel, retry, draft, github_followup.FIELD)
                if web_game_revision.parse(question) is not None:
                    context = make_context(question, [], [])
                    context.update(response_mode=web_game_revision.MODE, documents={'catalog': [], 'excerpts': []})

                    def revise(_):
                        report_chat_stage('chat_finalizing')
                        return web_game_revision.evaluate(context[web_game_revision.FIELD])

                    return self._run_recorded(sid, question, context, revise, cancel, retry, draft, web_game_revision.FIELD)
                if web_learning_status.matches(question):
                    report_chat_stage('chat_context')
                    before = retry['user_message_id'] if retry else 2**63 - 1
                    plan = web_learning_status.capture(self.store, question, self.engine.describe(), sid=sid, before=before)
                    context = make_context(question, [], [])
                    context.update(response_mode=web_learning_status.MODE, documents={'catalog': [], 'excerpts': []},
                                   **{web_learning_status.FIELD: plan})
                    return self._run_recorded(sid, question, context, lambda uid: web_learning_status.evaluate(plan),
                                              cancel, retry, draft, web_learning_status.FIELD, origin='local_tool')
                if (capability := web_capabilities.plan(question)) is not None:
                    return self.read_web_capability(sid, question, capability, cancel, retry=retry, draft=draft)
                for tool in (web_exact_tools, web_game):
                    if (plan := tool.plan(question)) is not None:
                        context = make_context(question, [], [])
                        context.update(response_mode=tool.MODE, documents={'catalog': [], 'excerpts': []},
                                       **{tool.FIELD: plan})
                        report_chat_stage('chat_finalizing')
                        return self._run_recorded(sid, question, context, lambda uid: tool.evaluate(plan),
                                                  cancel, retry, draft, tool.FIELD)
            for lookup in (project_history, project_source, github_public, github_review, github_source, project_sync):
                if lookup.accepts(self.engine, question):
                    report_chat_stage('chat_context')
                    plan = lookup.capture(question, self.store.path.parent, cancel)
                    context = make_context(question, [], [])
                    context.update(response_mode=lookup.MODE, documents={'catalog': [], 'excerpts': []},
                                   **{lookup.FIELD: plan})
                    return self._run_recorded(sid, question, context, lambda uid: lookup.evaluate(plan),
                                              cancel, retry, draft, lookup.FIELD)
        if self.allow_local_evidence and not image_ids:
            if approval_ledger.matches(question):
                return self.read_approval(sid, question, cancel, retry=retry, draft=draft)
            if approval_ledger.reply(question) is not None:
                with self.store.connect() as db:
                    db.execute('BEGIN')
                    parent = approval_ledger.anchor(db, sid, retry['user_message_id'] if retry else 2**63 - 1)
                if parent:
                    return self.read_approval(sid, question, cancel, parent=parent[0], retry=retry, draft=draft)
        if self.allow_local_evidence and not image_ids and document_line_copy.accepts(self.engine, question):
            return self._copy_document_lines(sid, question, cancel, retry, draft)
        if self.allow_local_evidence and not image_ids and document_chat_compare.accepts(self.engine, question):
            return self._compare_document_versions(sid, question, cancel, retry, draft)
        if self._uses_only_imported_documents(question):
            return super()._ask(sid, question, cancel=cancel, retry=retry, draft=draft, image_ids=image_ids)
        local = self.allow_local_calculation and not image_ids
        before = retry['user_message_id'] if retry else None
        prior = {}
        if retry and local:
            with self.store.connect() as db:
                original = db.execute('SELECT context_json FROM answer_runs WHERE id=? AND session_id=?',
                                      (retry['id'], sid)).fetchone()
            prior = json.loads(original[0]) if original else {}
        if local and (not retry or daily_counts.FIELD in prior):
            counted = self._counted_answer(sid, question, cancel, retry, draft, prior)
            if counted is not None:
                return counted
        if local and self.allow_local_evidence and (not retry or daily_deadline.FIELD in prior):
            deadline = self._deadline_answer(sid, question, cancel, retry, draft, prior)
            if deadline is not None:
                return deadline
        if local and self.allow_local_transcription and (not retry or daily_explicit_json.FIELD in prior):
            literal = self._literal_json_answer(sid, question, cancel, retry, draft, prior)
            if literal is not None:
                return literal
        if local and self.allow_local_evidence and (not retry or daily_container_id.FIELD in prior):
            container = self._container_answer(sid, question, cancel, retry, draft, prior)
            if container is not None:
                return container
        if current_message_only(question):
            return super()._ask(sid, question, cancel=cancel, retry=retry, draft=draft, image_ids=image_ids)
        if (local and self.allow_local_evidence and (not retry or reference_lookup.FIELD in prior)
                and reference_lookup.accepts_turn(question)):
            reference = self._reference_answer(sid, question, cancel, retry, draft, prior)
            if reference is not None:
                return reference
        if local and self.allow_local_evidence and (not retry or daily_meeting_lookup.FIELD in prior):
            matches = self._meeting_lookup_answer(sid, question, cancel, retry, draft, prior)
            if matches is not None:
                return matches
        if local and self.allow_local_evidence and (not retry or daily_meeting_lookup.CHOICE_FIELD in prior):
            selected = self._meeting_lookup_choice(sid, question, cancel, retry, draft, prior)
            if selected is not None:
                return selected
        if self.allow_local_calculation and not image_ids:
            from assistant import document_calculation, mixed_trial
            if (mixed_trial.request(question) or mixed_trial.followup(question)
                    or document_calculation.accepts_pending_quantity(self.store, sid, question, before)
                    or document_calculation.matches_original_followup(question)
                    or document_calculation.matches_scenario_revision(question)
                    or document_calculation.matches_scenario_comparison(question)
                    or document_calculation.matches_scenario_search(question)
                    or document_calculation.scenario_selection_applicable(
                        self.store, sid, question, before, prior.get(document_calculation.FIELD))
                    or document_calculation.parse_live_request(question) is not None):
                return super()._ask(sid, question, cancel=cancel, retry=retry, draft=draft, image_ids=image_ids)
        from assistant.chat_evidence import matches_request
        if self.allow_local_evidence and matches_request(question):
            return super()._ask(sid, question, cancel=cancel, retry=retry, draft=draft, image_ids=image_ids)
        if self.allow_local_transcription and not image_ids:
            from assistant.chat_transcription import parse_request
            if parse_request(question) is not None:
                return super()._ask(sid,question,cancel=cancel,retry=retry,draft=draft,image_ids=image_ids)
        anchor = None
        explicit_conditions = daily_necessary.matches_revision(question)
        if (self.allow_local_calculation and self.allow_local_evidence
                and (explicit_conditions or (local and daily_necessary.matches_inquiry(question)))):
            required = explicit_conditions or daily_necessary.FIELD in prior
            try:
                if image_ids or prior.get('image_inputs') or self.store.documents(sid, include_content=False):
                    if required and (not self.default_chat or daily_necessary.FIELD in prior):
                        raise ValueError('沿用必要條件只接受純文字，請重新列出本輪需要的條件。')
                elif not retry or required:
                    anchor = daily_necessary.previous(self.store, sid, before, required=required)
            except ValueError as exc:
                raise EngineError(str(exc), 'evidence_invalid') from None
        if (anchor is None and local and self.allow_local_evidence
                and (not retry or prior.get(daily_necessary.FIELD, {}).get('schema') in
                     (daily_necessary.RESOLVE_PLAN, daily_necessary.MULTI_REFERENCE_STEP))
                and daily_necessary.reference_choice(question)
                and not self.store.documents(sid, include_content=False)):
            try:
                pending = daily_necessary.previous(self.store, sid, before, required=bool(retry),
                                                   clarification_only=True)
                if pending and daily_necessary.accepts_reference_choice(question, pending[0], bool(retry)):
                    anchor = pending
            except ValueError as exc:
                raise EngineError(str(exc), 'evidence_invalid') from None
        if anchor is not None:
            try:
                plan = daily_necessary.carry_forward(question, *anchor)
                if retry and prior.get(daily_necessary.FIELD) != plan:
                    raise ValueError('重試的來源或必要條件請求已變更。')
            except ValueError as exc:
                raise EngineError(str(exc), 'evidence_invalid') from None
            context = make_context(question, [], [])
            context.update(response_mode=daily_necessary.MODE, documents={'catalog': [], 'excerpts': []},
                           **{daily_necessary.FIELD: plan})

            def recalculate(uid):
                try:
                    result = daily_necessary.evaluate(plan, cancel)
                    if (daily_necessary.previous(self.store, sid, uid) != anchor
                            or self.store.documents(sid, include_content=False)):
                        raise ValueError('提交前的必要條件來源已變更。')
                    return result
                except ValueError as exc:
                    raise EngineError(str(exc), 'evidence_invalid') from None

            return self._run_recorded(sid, question, context, recalculate, cancel, retry, draft, daily_necessary.FIELD)
        if local and self.allow_local_evidence and (not retry or daily_necessary.FIELD in prior):
            necessary = daily_necessary.parse(question)
            if ((necessary or daily_necessary.has_observation_reference(question))
                    and not self.store.documents(sid, include_content=False)):
                if necessary is None:
                    if retry and prior[daily_necessary.FIELD]['schema'] == daily_necessary.CLARIFY_PLAN:
                        necessary = daily_necessary.clarification(question)
                    else:
                        necessary = daily_necessary.plan_reference(question, cancel)
            else:
                necessary = None
            if necessary:
                if retry and prior[daily_necessary.FIELD] != necessary:
                    raise EngineError('必要條件的原始規約已變更。', 'evidence_invalid')
                context = make_context(question, [], [])
                context.update(response_mode=daily_necessary.MODE,
                               documents={'catalog': [], 'excerpts': []},
                               **{daily_necessary.FIELD: necessary})

                def evaluate_necessary(_):
                    if self.store.documents(sid, include_content=False):
                        raise EngineError('提交前已加入附件，請重新提供本輪條件。', 'evidence_invalid')
                    return daily_necessary.evaluate(necessary, cancel)

                return self._run_recorded(sid, question, context, evaluate_necessary,
                                          cancel, retry, draft, daily_necessary.FIELD)
            if daily_necessary.FIELD in prior:
                raise EngineError('目前無法核對原先的必要條件，請重新提供純文字條件。', 'evidence_invalid')
        if self.default_chat:
            if local and self.allow_local_evidence and (not retry or 'option_plan' in prior):
                result = self._option_answer(sid, question, cancel, retry, draft, prior)
                if result is not None:
                    return result
            result = self._meeting_answer(sid, question, cancel, retry, draft, image_ids, prior)
            if result is not None:
                return result
            return super()._ask(sid, question, cancel=cancel, retry=retry, draft=draft, image_ids=image_ids)
        followup = PREVIOUS.fullmatch(question) or CORRECTION.fullmatch(question)
        choice = ROW_REPLY.fullmatch(question)
        selection = preceding_receipt(self.store, sid, before, pending_only=True) if self.allow_local_calculation and choice else None
        if retry and local and choice and not selection and prior.get('expense_source'):
            raise ValueError('原先的核銷選項已變更，請重新提供明細。')
        if (local and hasattr(self.engine, 'answer_raw') and daily_conditions.COUNT.search(question)
                and daily_conditions.CHOICE.fullmatch(question)
                and not prior.get('image_inputs') and (not retry or prior.get('response_mode') == 'capacity_comparison')):
            context = self.prepare_context(sid, question, exclude_message_id=before)
            if retry:
                # The retried question itself is the current DB tail.
                context['conversation_tail'] = prior.get('conversation_tail')
            focus = daily_conditions.capacity_trial(context)
            if retry and focus != prior.get('capacity_trial'):
                raise ValueError('可用名額的來源已變更，請重新提供條件。')
            if focus:
                context.update(response_mode='capacity_comparison', capacity_trial=focus)

                def compare_capacity(uid):
                    with self.store.connect() as db:
                        latest = db.execute('SELECT MAX(id) FROM messages WHERE session_id=? AND id<?', (sid, uid)).fetchone()[0]
                    if latest != (context.get('conversation_tail') or {}).get('message_id'):
                        raise ValueError('送出前對話已變更，請重新確認名額條件。')
                    trial = self.engine.answer_raw(daily_conditions.trial_prompt(focus), cancel)
                    labels = daily_conditions.branch_labels(trial)
                    receipt = dict(schema='capacity_comparison_v1', trial_answer=trial, branches=labels)
                    if labels:
                        answer = labels[0] if labels[0] == labels[1] else '資料不足'
                    else:
                        if cancel and cancel.is_set():
                            raise EngineError('已停止回答。', 'cancelled')
                        raw = self.engine.answer_raw(render_prompt(daily_conditions.ordinary_context(context)), cancel)
                        receipt['fallback_answer'] = raw
                        answer = daily_dialogue.short_label(context, raw) or raw
                    receipt['delivered'] = answer
                    return answer, receipt

                return self._run_recorded(sid, question, context, compare_capacity, cancel, retry, draft, 'capacity_check')
        measured = daily_clearance.measured_choice(question) if local else None
        if (local and hasattr(self.engine, 'answer_raw') and (daily_clearance.proof_format(question) or measured)
                and not prior.get('image_inputs') and (not retry or prior.get('response_mode') == 'verified_clearance')):
            context = self.prepare_context(sid, question, exclude_message_id=before)
            source = None
            if measured:
                row = previous_answer(self.store, sid, before)
                if row and daily_clearance.proof_format(row['question']):
                    saved = json.loads(row['payload'])
                    if retry:
                        context['conversation_tail'] = dict(message_id=row['id'], role='assistant')
                    ref = daily_clearance.opening_reference(context)
                    if (saved.get('response_mode') == 'verified_clearance' and saved.get('current_request') == row['question']
                            and saved.get('clearance_check', {}).get('delivered') == row['content'] and ref
                            and ref.get('來源使用者訊息') == row['uid']
                            and ('阻礙原因' in ref or Decimal(ref['本輪淨寬毫米']) != Decimal(ref['箱邊毫米']))):
                        source = source_ref(row)
                        context.update(door_measurements=ref, clearance_source=source)
                if retry and (not source or source != prior.get('clearance_source')):
                    raise ValueError('原先的門口條件已變更，請重新提供尺寸。')
            if context.get('door_measurements') and (not measured or source):
                context['response_mode'] = 'verified_clearance'

                def verify_clearance(uid):
                    if source:
                        current = previous_answer(self.store, sid, uid)
                        if (not current or source_ref(current) != source or current['uid'] != row['uid']
                                or current['content'] != row['content'] or current['question'] != row['question']):
                            raise ValueError('送出前門口的來源回答已變更，請重新確認。')
                    raw = self.engine.answer_raw(render_prompt(context), cancel)
                    return daily_clearance.verified_answer(context, raw)

                return self._run_recorded(sid, question, context, verify_clearance, cancel, retry, draft, 'clearance_check')
        if (local and daily_stock.candidate(question) and hasattr(self.engine, 'answer_raw')
                and not prior.get('image_inputs') and (not retry or prior.get('response_mode') == 'verified_inventory')):
            context = self.prepare_context(sid, question, exclude_message_id=before)
            if retry:
                with self.store.connect() as db:
                    tail = db.execute('SELECT id,role FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1',
                                      (sid, before)).fetchone()
                context['conversation_tail'] = dict(message_id=tail['id'],role=tail['role']) if tail else None
                context.pop('inventory_reasoning', None)
                hint = daily_stock.context_hint(context)
                if hint:
                    context['inventory_reasoning'] = hint
                if prior.get('inventory_reasoning') != hint:
                    raise ValueError('庫存來源已變更，請重新提供異動明細。')
            if 'inventory_reasoning' in context:
                context['response_mode'] = 'verified_inventory'

                def verify_stock(uid):
                    ids = context['inventory_reasoning']['來源訊息編號']
                    if ids:
                        with self.store.connect() as db:
                            if context.get('stock_clarification_ids', []) != stock_clarification_ids(db, sid, context, uid):
                                raise ValueError('庫存追問已變更，請重新確認數量。')
                            latest = db.execute('SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1',
                                                (sid, uid)).fetchone()
                            if not latest or latest['id'] != context['conversation_tail']['message_id']:
                                raise ValueError('送出前庫存對話已變更，請重新確認異動明細。')
                            for entry in context['recent_conversation']:
                                if entry['message_id'] in ids:
                                    source = db.execute("SELECT content FROM messages WHERE session_id=? AND id=? AND role='user'",
                                                        (sid,entry['message_id'])).fetchone()
                                    if not source or source['content'] != entry['content']:
                                        raise ValueError('庫存異動來源已變更。')
                    raw = self.engine.answer_raw(render_prompt(context), cancel)
                    return daily_stock.verified_answer(context, raw)

                return self._run_recorded(sid, question, context, verify_stock, cancel, retry, draft, 'inventory_check')
        if local and (not retry or 'option_plan' in prior):
            result = self._option_answer(sid, question, cancel, retry, draft, prior)
            if result is not None:
                return result
        if not (followup or choice):
            result = self._meeting_answer(sid, question, cancel, retry, draft, image_ids, prior)
            if result is not None:
                return result
        ledger = parse(question) if local and not (followup or selection) else None
        pending = None
        source = None
        if self.allow_local_calculation and (followup or selection) and (image_ids or self.store.documents(sid, include_content=False)):
            raise ValueError('這個更正指令只能接續純文字核銷紀錄。若要核對附件，請說明要採用的明細。')
        if not local or (ledger is None and not (followup or selection)) or (ledger and self.store.documents(sid, include_content=False)):
            return super()._ask(sid, question, cancel, retry=retry, draft=draft, image_ids=image_ids)
        if cancel and cancel.is_set():
            raise EngineError('已停止本機核銷計算。', 'cancelled')
        if retry and 'expense_ledger' not in prior:
            return super()._ask(sid, question, cancel, retry=retry, draft=draft, image_ids=image_ids)
        if selection:
            ledger, source, offered = selection
            apply_followup(ledger, {**offered, 'position': choice[1]}, question)
        elif followup:
            ledger, source, offered = preceding_receipt(self.store, sid, before)
            pending = apply_followup(ledger, followup, question, can_prompt=offered is None)
        if retry and (prior['expense_ledger'] != ledger or prior.get('expense_source') != source
                      or prior.get('expense_selection') != pending):
            raise ValueError('原先選取的核銷明細已變更，請重新提交更正。')
        values = [r['amount'] for r in ledger['rows'] if r['included']]
        command = dict(expression=' + '.join(values) or '0', output=ledger['output'])
        context = make_context(question, [], [])
        context.update(response_mode='local_calculation', expense_ledger=ledger, calculation=command,
                       documents={'catalog': [], 'excerpts': []})
        if pending:
            context['expense_selection'] = pending
        if source:
            context['expense_source'] = source

        def calculate(uid):
            if source and preceding_receipt(self.store, sid, uid)[1] != source:
                raise ValueError('送出更正前對話或核銷明細已變更，請確認後再提交。')
            tree = dict(operation='sum', values=values or ['0'])
            result = expression_math.calculate({'expression': tree}, cancel)
            if ledger['output'] == 'integer' and '/' in result['exact']:
                raise EngineError('精確核准金額不是整數，請改為只輸出數字。', 'calculation_invalid')
            answer = result['decimal'] if '/' in result['exact'] else result['exact']
            receipt = dict(**command, schema='approved_expense_calculation_v1', status='complete',
                           tree=tree, result=result, model_called=False)
            if pending:
                answer = selection_prompt(ledger, pending, answer)
            return answer, receipt

        return self._run_recorded(sid, question, context, calculate, cancel, retry, draft)

    def _copy_document_lines(self, sid, question, cancel, retry, draft):
        context = make_context(question, [], [])
        context['response_mode'] = document_line_copy.MODE

        def copy(_):
            report_chat_stage('chat_finalizing')
            plan = context[document_line_copy.FIELD]
            return document_line_copy.output(plan), {'plan': plan}

        return self._run_recorded(sid, question, context, copy, cancel, retry, draft, document_line_copy.FIELD)

    def _compare_document_versions(self, sid, question, cancel, retry, draft):
        context = make_context(question, [], [])
        context['response_mode'] = document_chat_compare.MODE

        def compare(_):
            report_chat_stage('chat_finalizing')
            plan = context[document_chat_compare.FIELD]
            return document_chat_compare.output(plan, cancel), {'plan': plan}

        return self._run_recorded(sid, question, context, compare, cancel, retry, draft, document_chat_compare.FIELD)

    def _counted_answer(self, sid, question, cancel, retry, draft, prior):
        plan = daily_counts.parse(question)
        has_sources = plan is not None and self.store.documents(sid, include_content=False)
        empty_documents = {'catalog': [], 'excerpts': []}
        if retry and (plan is None or has_sources or prior[daily_counts.FIELD] != plan or prior.get('image_inputs')
                      or prior.get('response_mode') != daily_counts.MODE or prior.get('documents') != empty_documents):
            raise ValueError('重試所需的數量原文或資料範圍已變更，請重新提供完整條件。')
        if plan is None or has_sources:
            return None
        context = make_context(question, [], [])
        context.update(response_mode=daily_counts.MODE, documents=empty_documents,
                       **{daily_counts.FIELD: plan})

        def calculate(_):
            if self.store.documents(sid, include_content=False):
                raise ValueError('計算前已加入附件，請重新指定要使用的資料。')
            return daily_counts.evaluate(plan)

        return self._run_recorded(sid, question, context, calculate, cancel, retry, draft, daily_counts.FIELD)

    def _deadline_answer(self, sid, question, cancel, retry, draft, prior):
        plan = daily_deadline.parse(question)
        has_sources = plan is not None and self.store.documents(sid, include_content=False)
        empty_documents = {'catalog': [], 'excerpts': []}
        if retry and (plan is None or has_sources or prior[daily_deadline.FIELD] != plan
                      or prior.get('image_inputs') or prior.get('documents') != empty_documents
                      or prior.get('response_mode') != daily_deadline.MODE):
            raise EngineError('重試所需的期限原文或資料範圍已變更。', 'evidence_invalid')
        if plan is None or has_sources:
            return None
        context = make_context(question, [], [])
        context.update(response_mode=daily_deadline.MODE, documents=empty_documents,
                       **{daily_deadline.FIELD: plan})

        def compare(_):
            if self.store.documents(sid, include_content=False):
                raise EngineError('提交前已加入附件，請重新提供期限與同日時間。', 'evidence_invalid')
            return daily_deadline.evaluate(plan)

        return self._run_recorded(sid, question, context, compare, cancel, retry, draft, daily_deadline.FIELD)

    def _reference_answer(self, sid, question, cancel, retry, draft, prior):
        before = retry['user_message_id'] if retry else None
        plan = reference_lookup.capture(self.store, sid, question, before)
        if plan is not None and self.store.documents(sid, include_content=False):
            plan = None
        if retry and (plan is None or prior.get(reference_lookup.FIELD) != plan or prior.get('response_mode') != reference_lookup.MODE):
            raise EngineError('重試的指代查詢來源已變更。', 'evidence_invalid')
        if plan is None:
            return None
        context = make_context(question, [], [])
        context.update(response_mode=reference_lookup.MODE, documents={'catalog': [], 'excerpts': []}, **{reference_lookup.FIELD: plan})

        def resolve(uid):
            if reference_lookup.capture(self.store, sid, question, uid) != plan or self.store.documents(sid, include_content=False):
                raise EngineError('提交前的指代查詢來源已變更。', 'evidence_invalid')
            return reference_lookup.evaluate(plan)

        return self._run_recorded(sid, question, context, resolve, cancel, retry, draft, reference_lookup.FIELD)

    def _container_answer(self, sid, question, cancel, retry, draft, prior):
        plan = None
        if daily_container_id.parse(question) and not self.store.documents(sid, include_content=False):
            before = retry['user_message_id'] if retry else None
            plan = daily_container_id.capture(self.store, sid, question, before)
        empty_documents = {'catalog': [], 'excerpts': []}
        if retry and (plan is None or plan != prior[daily_container_id.FIELD] or prior.get('image_inputs')
                      or prior.get('documents') != empty_documents or prior.get('response_mode') != daily_container_id.MODE):
            raise EngineError('重試的編號來源已變更，請重新提供本輪要採用的資料。', 'evidence_invalid')
        if plan is None:
            return None
        context = make_context(question, [], [])
        context.update(response_mode=daily_container_id.MODE, documents=empty_documents,
                       **{daily_container_id.FIELD: plan})

        def resolve(uid):
            if (daily_container_id.capture(self.store, sid, question, uid) != plan
                    or self.store.documents(sid, include_content=False)):
                raise EngineError('提交前的編號來源已變更。', 'evidence_invalid')
            return daily_container_id.evaluate(plan)

        return self._run_recorded(sid, question, context, resolve, cancel, retry, draft, daily_container_id.FIELD)

    def _literal_json_answer(self, sid, question, cancel, retry, draft, prior):
        plan = daily_explicit_json.parse(question)
        has_documents = plan is not None and self.store.documents(sid, include_content=False)
        empty_documents = {'catalog': [], 'excerpts': []}
        if retry and (plan is None or has_documents or plan != prior[daily_explicit_json.FIELD]
                      or prior.get('image_inputs') or prior.get('documents') != empty_documents
                      or prior.get('response_mode') != daily_explicit_json.MODE):
            raise EngineError('重試的 JSON 欄位或資料範圍已變更。', 'literal_output_invalid')
        if plan is None or has_documents:
            return None
        context = make_context(question, [], [])
        context.update(response_mode=daily_explicit_json.MODE, documents=empty_documents,
                       **{daily_explicit_json.FIELD: plan})

        def serialize(_):
            if self.store.documents(sid, include_content=False):
                raise EngineError('提交前已加入附件，請重新提供 JSON 欄位。', 'literal_output_invalid')
            return daily_explicit_json.evaluate(plan)

        return self._run_recorded(sid, question, context, serialize, cancel, retry, draft, daily_explicit_json.FIELD)

    def _option_answer(self, sid, question, cancel, retry, draft, prior):
        def capture(before):
            return daily_criteria.capture(self.store, sid, question, before, allow_review=self.allow_local_evidence)

        state = capture(retry['user_message_id'] if retry else None)
        if retry and state is None:
            raise ValueError('已無法核對原先的方案紀錄，請重新提供條件。')
        if state is None:
            return None
        if retry and not daily_criteria.fields_equal(state, {key: prior[key] for key in daily_criteria.FIELDS if key in prior}):
            raise ValueError('重試所需的方案來源已變更。')
        context = make_context(question, [], [])
        context.update(response_mode='local_calculation', documents={'catalog': [], 'excerpts': []}, **state)

        def resolve_options(uid):
            if not daily_criteria.fields_equal(capture(uid), state):
                raise ValueError('提交前方案來源已變更，請重新核對。')
            return daily_criteria.render(state)

        return self._run_recorded(sid, question, context, resolve_options, cancel, retry, draft)

    def _meeting_lookup_answer(self, sid, question, cancel, retry, draft, prior):
        field = daily_meeting_lookup.FIELD
        saved = prior.get(field, {})
        schema = saved.get('schema', daily_meeting_lookup.CURRENT_PLAN) if isinstance(saved, dict) else None
        if not daily_meeting_lookup.parse(question, schema=schema):
            if field in prior:
                raise EngineError('重試的會議查詢已無法核對。', 'evidence_invalid')
            return None
        if self.store.documents(sid, include_content=False):
            if field in prior:
                raise EngineError('重試的會議查詢來源已變更。', 'evidence_invalid')
            return None
        before = retry['user_message_id'] if retry else None
        plan = daily_meeting_lookup.capture(self.store, sid, question, before, cancel, schema=schema)
        if retry and prior.get(field) != plan:
            raise EngineError('重試的會議查詢來源已變更。', 'evidence_invalid')
        context = make_context(question, [], [])
        context.update(response_mode=daily_meeting_lookup.MODE, documents={'catalog': [], 'excerpts': []},
                       **{field: plan})

        def search(uid):
            if (self.store.documents(sid, include_content=False)
                    or daily_meeting_lookup.capture(self.store, sid, question, uid, cancel, schema=schema) != plan):
                raise EngineError('提交前的會議查詢來源已變更。', 'evidence_invalid')
            return daily_meeting_lookup.evaluate(plan)

        return self._run_recorded(sid, question, context, search, cancel, retry, draft, field)

    def _meeting_lookup_choice(self, sid, question, cancel, retry, draft, prior):
        field = daily_meeting_lookup.CHOICE_FIELD
        if not daily_meeting_lookup.CHOICE.fullmatch(question) or self.store.documents(sid, include_content=False):
            if field in prior:
                raise ValueError('重試的會議選擇已無法核對。')
            return None
        before = retry['user_message_id'] if retry else None
        plan = daily_meeting_lookup.capture_choice(self.store, sid, question, before, cancel)
        if retry and prior.get(field) != plan:
            raise ValueError('重試的會議查詢來源已變更。')
        if plan is None:
            return None
        context = make_context(question, [], [])
        context.update(response_mode=daily_meeting_lookup.MODE, documents={'catalog': [], 'excerpts': []},
                       **{field: plan})

        def select(uid):
            if (self.store.documents(sid, include_content=False)
                    or daily_meeting_lookup.capture_choice(self.store, sid, question, uid, cancel) != plan):
                raise ValueError('提交前的會議查詢來源已變更，請重新查詢。')
            return daily_meeting_lookup.evaluate_choice(plan)

        return self._run_recorded(sid, question, context, select, cancel, retry, draft, field)

    def _meeting_answer(self, sid, question, cancel, retry, draft, image_ids, prior):
        if not self.allow_local_calculation or (retry and 'meeting_plan' not in prior):
            return None
        change = daily_meeting.revision_parts(question)
        answer_id = change[1] if change else None
        reply_kind = daily_meeting.reply_kind(question)
        observation = daily_meeting.recorded_observation(prior.get('meeting_plan'))
        meeting = (daily_meeting.parse(question, observation=observation, use_local_clock=not retry)
                   if not change and not image_ids else None)
        if not change and not meeting and not reply_kind:
            if retry and 'meeting_plan' in prior:
                raise ValueError('重試所需的會議來源已變更，請重新提供空檔。')
            return None
        if image_ids or prior.get('image_inputs') or self.store.documents(sid, include_content=False):
            if answer_id is not None or (change and not self.default_chat) or 'meeting_plan' in prior:
                raise ValueError('會議更正需要純文字的原始時段；若要參考附件，請重新提供完整條件。')
            return None
        origin = None
        date_edit = None
        if change or reply_kind:
            before = retry['user_message_id'] if retry else None
            previous = daily_meeting.previous(
                self.store, sid, before, choice_kind=reply_kind, answer_id=answer_id,
                required=bool(retry or answer_id is not None or (change and not self.default_chat)))
            if previous is None:
                return None
            parent, origin = previous
            if reply_kind == 'name' and not retry and not daily_meeting.accepts_name_reply(question, parent):
                return None
            meeting = parent['meeting_plan']
            date_edit = daily_meeting.apply_followup(meeting, question, parent)
        else:
            meeting = daily_meeting.bind_named_zones(meeting, prior.get('meeting_plan'), fresh=not retry)
        if retry and (prior.get('meeting_plan') != meeting or prior.get('meeting_source') != origin
                      or prior.get(daily_meeting.DATE_EDIT) != date_edit):
            raise ValueError('重試所需的會議來源已變更，請重新提供空檔。')
        context = make_context(question, [], [])
        context.update(response_mode='local_calculation', meeting_plan=meeting, documents={'catalog': [], 'excerpts': []})
        if origin:
            context['meeting_source'] = origin
        if date_edit is not None:
            context[daily_meeting.DATE_EDIT] = date_edit

        def resolve_meeting(uid):
            result = daily_meeting.evaluate_followup(meeting, date_edit)
            if origin and daily_meeting.previous(
                    self.store, sid, uid, choice_kind=reply_kind, answer_id=answer_id)[1] != origin:
                raise ValueError('提交前會議來源已變更，請核對後再更正。')
            if self.store.documents(sid, include_content=False):
                raise ValueError('提交前已加入會議附件，請重新提供本輪要採用的資料。')
            return result

        return self._run_recorded(sid, question, context, resolve_meeting, cancel, retry, draft)

    def _run_recorded(self, sid, question, context, calculate, cancel, retry, draft, receipt_key='calculation', *,
                      model=False, origin=None):
        if cancel and cancel.is_set():
            raise EngineError('已停止本機計算。', 'cancelled')
        answer_runs.recover(self.store, sid)
        if retry:
            context['retry_of'] = dict(run_id=retry['id'], previous_status=retry['status'], uses_current_references=True)
        run_id = uuid.uuid4().hex
        with answer_runs.lease(self.store, run_id):
            uid = answer_runs.begin(self.store, sid, run_id, question, context, retry, draft=draft)
            try:
                answer, receipt = calculate(uid)
                context[receipt_key] = receipt
                if cancel and cancel.is_set():
                    raise EngineError('已停止本機計算。', 'cancelled')
                completion = {'origin': origin} if origin else {}
                if model:
                    completion = {'origin': 'model', 'usage': chat_token_usage(), 'timing': chat_timing(),
                                  'model_source_check': getattr(self.engine, 'model_source_check', None)}
                mid = answer_runs.finish(self.store, run_id, answer, context, [], **completion)
            except Exception as exc:
                answer_runs.fail(self.store, run_id, getattr(exc, 'code', 'unexpected_error'),
                                 timing=chat_timing() if model else None,
                                 process_diagnostic=getattr(exc, 'process_diagnostic', None))
                raise
        return dict(id=mid, content=answer, memory_ids=[r['id'] for r in context['memories']],
                    excerpt_ids=[r['message_id'] for r in context['earlier_user_excerpts']],
                    document_count=len(context['documents']['catalog']),
                    citation_checks=[], run_id=run_id, user_message_id=uid, response_mode=context['response_mode'],
                    **{receipt_key:receipt})
