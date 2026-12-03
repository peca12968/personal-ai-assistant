"""Durable answer states with a live SQLite lease; no automatic model retries."""
import json
import re
import sqlite3
from contextlib import contextmanager


ORIGIN_FIELD = 'answer_origin'
USAGE_FIELD = 'answer_token_usage'
TIMING_FIELD = 'answer_timing'
PROCESS_DIAGNOSTIC_FIELD = 'answer_process_diagnostic'

CUDA_PROCESS_ERRORS = {
    'local_workspace_io': '27B 本機暫存或 CUDA 快取準備失敗。',
    'local_loopback_io': '27B 本機推理連接埠準備失敗。',
    'local_launch_io': '27B CUDA 推理程序啟動失敗。',
    'local_loading_io': '27B CUDA 程序載入期間的狀態讀取失敗。',
    'local_health_http': '27B CUDA 程序的就緒檢查收到非預期的 HTTP 狀態。',
    'local_health_invalid': '27B CUDA 程序的就緒回應格式不符。',
    'local_start_failed': '27B CUDA 程序在完成載入前已退出。',
    'local_runtime_io': '27B CUDA 程序在載入後發生讀寫錯誤。',
    'local_cleanup_io': '27B CUDA 程序結束或資源清理核對失敗。',
}
_PROCESS_CODE_LABELS = {'windows': 'Windows 錯誤碼', 'errno': '系統 errno', 'exit': '程序結束碼',
                        'http': 'HTTP 狀態碼'}
_STARTUP_REPORTS = {'model_short_read': '推理程序回報，模型檔案在讀完前提早結束。',
                    'cuda_allocation': '推理程序回報，CUDA 裝置記憶體配置失敗。',
                    'context_init': '推理程序回報，初始化推理環境失敗。'}


def checked_token_usage(value):
    fields = ('input_tokens', 'output_tokens', 'model_calls')
    if (not isinstance(value, dict) or not set(fields) <= value.keys() <= {*fields, 'initial_input_tokens'}
            or any(type(value[key]) is not int or not 0 < value[key] < 2**53 for key in fields)):
        return None
    if 'initial_input_tokens' in value:
        initial = value['initial_input_tokens']
        if (value['model_calls'] != 1 or type(initial) is not int
                or not value['input_tokens'] <= initial < 2**53):
            return {key: value[key] for key in fields}
    return value


def checked_timing(value):
    fields = {'total_ms', 'stages'}
    if not isinstance(value, dict) or not fields <= set(value) <= fields | {'inference'}:
        return None
    from scripts.learning.runtime import CHAT_STAGES

    total, stages = value['total_ms'], value['stages']
    if type(total) is not int or not 0 <= total < 2**53 or not isinstance(stages, list) or not 2 <= len(stages) <= 64:
        return None
    known = CHAT_STAGES | {'queued'}
    stage_fields = {'stage', 'elapsed_ms'}
    for row in stages:
        if (not isinstance(row, dict) or not stage_fields <= row.keys() <= stage_fields | {'load_percent'}
                or not isinstance(row['stage'], str) or row['stage'] not in known
                or type(row['elapsed_ms']) is not int or not 0 <= row['elapsed_ms'] <= total):
            return None
        if 'load_percent' in row and (row['stage'] != 'chat_loading' or type(row['load_percent']) is not int
                                     or not 1 <= row['load_percent'] <= 100):
            return None
    if stages[0]['stage'] != 'queued' or sum(row['elapsed_ms'] for row in stages) != total:
        return None
    inference = value.get('inference')
    if 'inference' in value and (not isinstance(inference, dict) or set(inference) != {'input_ms', 'generation_ms'}
            or any(type(ms) is not int or not 0 <= ms <= total for ms in inference.values())):
        return {'total_ms': total, 'stages': stages}
    return value


ERROR_LABELS = {
    'evidence_invalid': '本機條件核對未完成，請用相同命題名稱分別寫明規則、觀察和待判問題。',
    'transcription_invalid': '本機逐字轉錄未完成；來源、格式或輸出核對失敗，沒有保存完成答案。',
    'local_system_memory': 'Windows 回報記憶體／分頁檔可用額度不足（1455），本機模型未完成作答，沒有保存完成答案。',
    'local_gpu_busy': '本機顯示卡推理鎖由其他工作持有，這次沒有保存完成答案。',
    'local_generation_limit': '本機模型達到回覆 token 上限，未能完成作答',
    'local_input_too_large': '本機引擎輸入超過 token 上限，這次沒有保存完成答案。',
    'local_document_citation_invalid': '本機文件問答有無法核對的引用範圍，沒有保存完成答案。',
    'local_document_partial_invalid': '本機文件部分回答的內容或來源代號無法核對，沒有保存完成答案。',
    'calculation_invalid': '本機精確計算的算式、範圍或輸出要求不符，沒有保存完成答案；未呼叫模型。請修正算式或要求後重新提問。',
    'document_calculation_invalid': '本機文件計算的來源或算式核對失敗，沒有保存完成答案。',
    'confirmed_feedback_changed': '作答期間的確認資料有變動。重試時會讀取目前的資料。',
    'local_adapter_source_changed': '作答期間使用的 LoRA 確認來源已變更或無法核對。請選用有效模型，再重試原問題。',
    'confirmed_source_table_format': '回覆未符合指定的 Markdown 表格格式。可按重試保留原問題及來源。',
    'confirmed_source_table_value': '表格的確認代碼或待確認狀態與來源不符。可按重試。',
    'confirmed_source_table_citation_rows': '表格的引用未放在原文對應的對象。可按重試。',
    'confirmed_source_quote': '引文與所引用的原行不符，或未符合指定 JSON。可按重試保留原問題及來源。',
    'confirmed_source_document_table_values': '表格的文件數量或待確認狀態與原件不符。可按重試。',
    'confirmed_source_table_quantity': '表格的確認數量、單位或待確認狀態與來源不符。可按重試。',
    'handoff_delivery_incomplete': '交件缺少指定的工作列或欄位。補答已保存，可以重試最後一題。',
    'temp_cleanup_failed': '推理暫存資料未能完全清理，沒有保存完成答案；此狀態本身不證明雲端請求已停止。',
    'timeout': '上次回答逾時，沒有保存完成答案。',
    'cancelled': '這次回答已取消，沒有保存完成答案。',
    'process_failed': '推理引擎未正常完成；確切登入、網路或額度原因未確認。',
    'launch_failed': '本機未能啟動推理引擎。',
    'empty_response': '引擎沒有傳回可用的非空答案。',
    'invalid_response': '引擎回覆不是有效文字。',
    'input_too_large': '本次輸入超過引擎限制。',
    'output_too_large': '引擎輸出超過限制，未保存成完成答案。',
    'local_io': '本機推理資料讀寫失敗。',
    'cleanup_unconfirmed': '已要求停止，但未能確認推理子程序結束。',
    'invalid_input': '推理輸入格式無效。',
    'owner_lost': '先前本機流程已沒有工作鎖，且未保存完成狀態；可能曾中斷，雲端請求是否結束未確認。',
    'unexpected_error': '回答流程發生未分類錯誤，沒有保存完成答案。',
    **CUDA_PROCESS_ERRORS,
}


def checked_process_diagnostic(code, value):
    if code not in CUDA_PROCESS_ERRORS or code == 'local_health_invalid' or not isinstance(value, dict):
        return None
    kind = value.get('kind')
    if code == 'local_health_http':
        number = value.get('number')
        return (value if kind == 'http' and set(value) == {'kind', 'number'} and type(number) is int
                and 100 <= number <= 599 and number not in (200, 503) else None)
    if kind == 'timeout' and code != 'local_start_failed' and set(value) == {'kind'}:
        return value
    if type(number := value.get('number')) is not int:
        return None
    if code == 'local_start_failed':
        fields = {'kind', 'number'}
        report = value.get('report')
        valid_report = (set(value) == fields or (set(value) == fields | {'report'}
                        and isinstance(report, str) and report in _STARTUP_REPORTS))
        return value if valid_report and kind == 'exit' and -(2**31) <= number < 2**32 else None
    return value if set(value) == {'kind', 'number'} and kind in ('windows', 'errno') and 0 < number < 2**32 else None


def failure_explanation(code, diagnostic=None):
    explanation = ERROR_LABELS.get(code, ERROR_LABELS['unexpected_error'])
    if (detail := checked_process_diagnostic(code, diagnostic)) is None:
        return explanation
    if detail['kind'] == 'timeout':
        return explanation + '作業逾時。'
    report = _STARTUP_REPORTS.get(detail.get('report'), '')
    return f'{explanation}{_PROCESS_CODE_LABELS[detail["kind"]]} {detail["number"]}。{report}'


class LeaseBusy(RuntimeError):
    pass


class RetryConflict(ValueError):
    pass


class ConfirmedFeedbackChanged(ValueError):
    code = 'confirmed_feedback_changed'

    def __init__(self):
        super().__init__(ERROR_LABELS[self.code])


class AdapterSourceChanged(ValueError):
    code = 'local_adapter_source_changed'

    def __init__(self, *, source_state=None):
        self.source_state = source_state
        super().__init__(ERROR_LABELS[self.code])


class HandoffDeliveryIncomplete(ValueError):
    code = 'handoff_delivery_incomplete'

    def __init__(self):
        super().__init__(ERROR_LABELS[self.code])


@contextmanager
def lease(store, run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r'[0-9a-f]{32}', run_id):
        raise ValueError('回答紀錄編號無效。')
    folder = store.path.parent / 'answer-locks'
    folder.mkdir(exist_ok=True)
    db = sqlite3.connect(folder / (run_id + '.sqlite3'), timeout=0, isolation_level=None)
    try:
        try:
            db.execute('BEGIN EXCLUSIVE')
        except sqlite3.OperationalError as exc:
            if (getattr(exc, 'sqlite_errorcode', 0) & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise LeaseBusy('這次回答仍由另一個本機流程持有。') from None
            raise
        yield
    finally:
        db.close()  # OS releases the lock on process exit as well; never delete a locked file.


def runs(store, sid, limit=None):
    with store.connect() as db:
        sql = '''SELECT id,session_id,user_message_id,answer_message_id,status,error_code,started_at,finished_at
                 FROM answer_runs WHERE session_id=? ORDER BY rowid DESC'''
        return [dict(row) for row in db.execute(sql + (' LIMIT ?' if limit else ''), (sid, limit) if limit else (sid,))]


def recover(store, sid):
    """Only an acquired exclusive lease can establish that the local owner is absent."""
    with store.connect() as db:
        active = [dict(row) for row in db.execute("SELECT id FROM answer_runs WHERE session_id=? AND status='running'", (sid,))]
    for row in active:
        try:
            with lease(store, row['id']), store.connect() as db:
                db.execute("UPDATE answer_runs SET status='interrupted',error_code='owner_lost',finished_at=CURRENT_TIMESTAMP WHERE id=? AND status='running'", (row['id'],))
        except LeaseBusy:
            continue


def retry_target(store, sid, *, expected_id=None):
    recover(store, sid)
    with store.connect() as db:
        db.execute('BEGIN')
        try:
            target = retry_snapshot(db, sid)
        except ValueError as exc:
            if expected_id is None:
                raise
            raise RetryConflict('最後一題已變更。請重新核對對話後再重試。') from exc
        if expected_id is not None and expected_id != target['id']:
            raise RetryConflict('最後一題已變更。請重新核對對話後再重試。')
        if target.get('plan_sources_changed'):
            from .web_plan import SOURCE_CHANGED
            raise RetryConflict(SOURCE_CHANGED)
        return target


def retry_snapshot(db, sid):
    row = db.execute('''SELECT id,session_id,user_message_id,answer_message_id,status,error_code,started_at,finished_at,context_json
                        FROM answer_runs WHERE session_id=? ORDER BY rowid DESC LIMIT 1''', (sid,)).fetchone()
    if not row or row['status'] not in {'failed', 'cancelled', 'interrupted'}:
        raise ValueError('目前沒有可重試的最後一題；進行中或已完成的回答不會重送。')
    message = db.execute('SELECT id,role,content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 1', (sid,)).fetchone()
    if not message or message['id'] != row['user_message_id'] or message['role'] != 'user':
        raise ValueError('這題之後已有其他對話；請將需要的問題重新送出，不在新對話後補插舊答案。')
    target = dict(row)
    payload = target.pop('context_json')
    try:
        context = json.loads(payload)
    except (ValueError, TypeError, RecursionError):
        context = None
    if isinstance(context, dict) and (timing := checked_timing(context.get(TIMING_FIELD))) is not None:
        target.update(timing=timing, timing_selection=context.get('engine_selection'))
    if isinstance(context, dict) and (detail := checked_process_diagnostic(
            target['error_code'], context.get(PROCESS_DIAGNOSTIC_FIELD))) is not None:
        target['process_diagnostic'] = detail
    from . import confirmed_answer_read, confirmed_source_chat, current_chat_field, current_handoff_context, current_handoff_reply, current_line_delivery, personal_format_delivery, numbered_handoff, permission_revision, resource_planning, scoped_handoff_table, web_plan
    if isinstance(context, dict):
        for tool in (resource_planning, permission_revision, numbered_handoff):
            if context.get('response_mode') == tool.MODE:
                target[tool.FIELD] = context.get(tool.FIELD)
    if isinstance(context, dict) and context.get(scoped_handoff_table.FIELD) is True:
        target[scoped_handoff_table.FIELD] = True
    if isinstance(context, dict) and context.get('response_mode') == confirmed_answer_read.MODE:
        plan = context.get(confirmed_answer_read.FIELD)
        if isinstance(plan, dict) and plan.get('policy') == current_handoff_context.LOCAL_POLICY:
            target['paired_handoff_opening'] = True
        if isinstance(plan, dict) and type(plan.get('parent')) is int:
            target['named_confirmation_parent'] = plan['parent']
        if isinstance(plan, dict) and plan.get('policy') in (*current_chat_field.REPLY_POLICIES, current_handoff_reply.POLICY):
            binding = plan.get('anchor')
            if isinstance(binding, dict) and type(binding.get('answer')) is int:
                target['current_field_reply_parent'] = binding['answer']
        if isinstance(plan, dict) and plan.get('policy') in current_line_delivery.REPLY_POLICIES:
            target['line_choice_parent'] = plan.get('choice_question_id')
        if isinstance(plan, dict) and plan.get('policy') in personal_format_delivery.REPLY_POLICIES:
            target['personal_format_reply_parent'] = plan['question_id']
    if (isinstance(context, dict) and context.get('context_scope') == confirmed_source_chat.SCOPE
            and confirmed_source_chat.natural_quantity_followup(message['content'])):
        parent = context.get(confirmed_source_chat.FIELD, {}).get('followup', {}).get('answer_id')
        if type(parent) is int and parent > 0:
            target['quantity_parent'] = parent
    if isinstance(context, dict) and context.get('context_scope') == web_plan.SCOPE:
        catalog = context.get('documents', {}).get('catalog', [])
        if changed := web_plan.changed_sources(db, sid, catalog):
            target['plan_sources_changed'] = changed
    return {**target, 'question': message['content']}


def begin(store, sid, run_id, question, context, retry=None, draft=None, *, confirmed_source_parent=None,
          require_document_prose=False, require_local_document=False, repair_upload=None):
    from . import closing_evidence, numbered_handoff, permission_revision, resource_planning
    from .chat_history import assert_active
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        assert_active(db, sid)
        if db.execute("SELECT 1 FROM answer_runs WHERE session_id=? AND status='running'", (sid,)).fetchone():
            raise ValueError('目前對話已有尚未完成的回答流程，請先等候或停止。')
        if 'image_inputs' in context:
            from .image_inputs import check_references
            check_references(db, sid, context['image_inputs'], historical=retry is not None)
        from . import approval_ledger, confirmed_answer_read, confirmed_json_delivery, document_calculation, document_chat_compare, document_line_copy, named_setting_read, previous_reply, profile_tone_read, setting_followup, web_answer_read
        from . import chat_message_compare, confirmed_source_chat, github_change_diff, github_followup, mixed_trial, web_capabilities, web_game_revision, web_plan, web_tool_continue
        if context.get('response_mode') == profile_tone_read.MODE:
            context[profile_tone_read.FIELD] = profile_tone_read.capture(db, question)
        goals = context.get('autonomous_goals', {})
        if any(key in goals for key in ('saved_field', 'saved_work_fields', 'saved_reply_check', 'delivery_field', 'delivery_comparison', 'issued_transfer', 'issued_table', 'issued_text_revision')) or goals.get('reference', {}).get('selection'):
            from .autonomy_status import verify_reference
            verify_reference(db, sid, question, goals, retry['user_message_id'] if retry else None, store)
        if retry:
            latest = db.execute('SELECT id,status,user_message_id,context_json FROM answer_runs WHERE session_id=? ORDER BY rowid DESC LIMIT 1',
                                (sid,)).fetchone()
            message = db.execute('SELECT id,role,content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT 1', (sid,)).fetchone()
            if (not latest or latest['id'] != retry['id'] or latest['status'] not in {'failed','cancelled','interrupted'} or
                    not message or message['id'] != latest['user_message_id'] or message['role'] != 'user' or message['content'] != question):
                raise ValueError('對話或重試狀態已變更，沒有重送。')
            uid = latest['user_message_id']
        else:
            uid = db.execute("INSERT INTO messages(session_id,role,content) VALUES(?,'user',?)", (sid, question)).lastrowid
            from .chat_drafts import consume
            consume(db, sid, question, draft, uid)
            db.execute("UPDATE sessions SET title=? WHERE id=? AND title='新對話'", (question[:50], sid))
        if context.get('context_scope') == closing_evidence.SCOPE:
            closing_evidence.validate_origin(db, sid, uid, context[closing_evidence.FIELD], current=True)
        feedback = context.get('answer_feedback', {})
        if action := feedback.get('form_action'):
            from scripts.learning.runtime import web_chat_routes_allowed
            from . import answer_feedback, topic_window

            if web_chat_routes_allowed() and context.get('engine_selection', {}).get('precision') in ('BF16', 'Q8_0'):
                reference = answer_feedback.form_reference_for(
                    db, sid, question, action, uid, since=context.get(topic_window.FIELD, 0))
                if reference is not None:
                    context['answer_feedback'] = {**feedback, 'form_reference': reference}
        if (len(question) <= 160 and not context.get('response_mode') and not context.get('context_scope')
                and not context.get('image_inputs')
                and context.get('engine_selection', {}).get('precision') in ('BF16', 'Q8_0')):
            from scripts.learning.runtime import web_chat_routes_allowed
            from . import form_choices

            if web_chat_routes_allowed() and (choice := form_choices.capture(store, db, sid, question, uid)):
                context['context_scope'] = form_choices.scope_for(choice)
                context[form_choices.FIELD] = choice
        if context.get('response_mode') == named_setting_read.MODE:
            context[named_setting_read.FIELD] = named_setting_read.capture(db, sid, question, before=uid)
        if context.get('response_mode') == setting_followup.MODE:
            expected = context.get(setting_followup.FIELD, {}).get('expected_parent')
            context[setting_followup.FIELD] = setting_followup.capture(db, sid, question, before=uid, expected_parent=expected)
        if context.get('response_mode') == web_capabilities.MODE:
            plan = context[web_capabilities.FIELD]
            if retry:
                initial = json.loads(latest['context_json'])
                old_plan = initial.get(web_capabilities.FIELD)
                if (initial.get('response_mode') == web_capabilities.MODE and isinstance(old_plan, dict)
                        and 'parent' in old_plan and old_plan['parent'] != plan.get('parent')):
                    raise RetryConflict(web_capabilities.COST_SOURCE_CHANGED)
            web_capabilities.validate_origin(db, sid, uid, plan)
        if context.get('response_mode') == web_answer_read.MODE:
            field = web_answer_read.FIELD
            plan = web_answer_read.capture(db, sid, uid, question)
            if web_answer_read.pinned_request(question):
                previous = json.loads(latest['context_json']).get(field) if retry else context.get(field)
                if plan != context.get(field) or plan != previous:
                    raise RetryConflict(web_answer_read.ERROR)
            context[field] = plan
        if context.get('response_mode') == web_game_revision.MODE:
            context[web_game_revision.FIELD] = web_game_revision.capture(db, sid, question, before=uid)
        if context.get('response_mode') == github_followup.MODE:
            github_followup.validate_origin(db, sid, uid, context[github_followup.FIELD])
        if context.get('response_mode') == github_change_diff.MODE:
            github_change_diff.validate_origin(db, sid, uid, context[github_change_diff.FIELD])
        if (field := web_tool_continue.FIELDS.get(context.get('response_mode'))) is not None:
            web_tool_continue.validate_origin(db, sid, uid, context[field])
        if previous_reply.active(context):
            field = previous_reply.source_field(context)
            if retry and field == previous_reply.LINES_FIELD:
                key = previous_reply.LINE_POLICY_FIELD
                previous = json.loads(latest['context_json'])
                if key in previous:
                    context[key] = previous[key]
                else:
                    context.pop(key, None)
            source = previous_reply.capture_scope(db, sid, uid, context)
            if retry and field == previous_reply.LINES_FIELD and context.get(field) != source:
                raise ValueError('重試所指的訊息原文已變更，請重新指定。')
            if retry and field == previous_reply.TURN_FIELD and context.get(field) != source:
                raise ValueError('重試所指的上一輪問答已變更，請重新指定。')
            context[field] = source
        if context.get('response_mode') == previous_reply.COPY_MODE:
            context[previous_reply.COPY_FIELD] = previous_reply.capture_copy(db, sid, uid, question)
        if context.get('response_mode') in (previous_reply.NUMBERED_COPY_MODE, chat_message_compare.MODE):
            previous = json.loads(latest['context_json']) if retry else None
            if context['response_mode'] == chat_message_compare.MODE:
                field = chat_message_compare.FIELD
                plan = chat_message_compare.capture(db, sid, uid, question)
            else:
                field = previous_reply.NUMBERED_COPY_FIELD
                if isinstance(previous, dict) and isinstance(saved := previous.get(field), dict):
                    plan = previous_reply.capture_numbered_copy(
                        db, sid, uid, question, line_policy=saved.get(previous_reply.LINE_POLICY_FIELD))
                else:
                    plan = previous_reply.capture_numbered_copy(db, sid, uid, question)
            if retry:
                if not isinstance(previous, dict) or previous.get(field) != plan:
                    raise ValueError('重試所指的訊息原文已變更或無法核對，請重新指定。')
            context[field] = plan
        if context.get('response_mode') == confirmed_answer_read.MODE:
            requested = context.get(confirmed_answer_read.FIELD) or {}
            parent = requested.get('parent')
            format_parent = requested.get('personal_format_reply_parent')
            if format_parent is None:
                plan = confirmed_answer_read.capture(store, db, sid, question,
                                                     repeat=confirmed_answer_read.repeating(requested),
                                                     before=uid, named_parent_id=parent)
            else:
                from . import personal_format_delivery
                plan = personal_format_delivery.capture_reply(db, sid, question, uid)
                if (plan is None or plan['policy'] not in personal_format_delivery.REPLY_POLICIES
                        or plan['question_id'] != format_parent):
                    raise ValueError(personal_format_delivery.PARENT_CHANGED)
            if (schedule_parent := requested.get('schedule_parent')) is not None:
                from . import schedule_intent
                if (plan is None or plan['policy'] != schedule_intent.POLICY
                        or (plan.get('anchor') or {}).get('answer') != schedule_parent):
                    raise ValueError(schedule_intent.SOURCE_CHANGED)
            if (field_parent := requested.get('current_field_parent')) is not None:
                from . import current_chat_field, current_handoff_reply
                if (plan is None or plan['policy'] not in (current_chat_field.FOLLOWUP_POLICY, *current_chat_field.REPLY_POLICIES,
                                                          current_handoff_reply.POLICY)
                        or plan['anchor']['answer'] != field_parent):
                    raise ValueError(current_chat_field.PARENT_CHANGED)
            if (line_parent := requested.get('line_choice_parent')) is not None:
                from . import current_line_delivery
                if (plan is None or plan['policy'] not in current_line_delivery.REPLY_POLICIES
                        or plan['choice_question_id'] != line_parent):
                    raise ValueError(current_line_delivery.PARENT_CHANGED)
            if retry and retry.get('paired_handoff_opening'):
                previous = json.loads(latest['context_json']).get(confirmed_answer_read.FIELD)
                if plan != previous:
                    from . import current_handoff_context
                    raise RetryConflict(current_handoff_context.ERROR)
            if plan is None:
                if parent is not None:
                    raise ValueError(confirmed_answer_read.NAMED_PARENT_CHANGED)
                raise ConfirmedFeedbackChanged()
            context[confirmed_answer_read.FIELD] = plan
        from . import batch_choice_read, document_handoff, document_handoff_choice
        if context.get('response_mode') == batch_choice_read.MODE:
            field = batch_choice_read.FIELD
            context[field] = batch_choice_read.capture(db, sid, question, uid,
                                                       expected_parent=context.get(field, {}).get('parent'))
        if context.get('response_mode') == document_handoff_choice.MODE:
            field = document_handoff_choice.FIELD
            plan = document_handoff_choice.capture(db, sid, question, before=uid,
                                                   expected_parent=context[field]['parent'])
            context.update({field: plan, 'documents': plan['documents']})
        if context.get('response_mode') == document_handoff.MODE:
            plan = document_handoff.capture(db, sid, question, before=uid)
            context[document_handoff.FIELD] = plan
            context['documents'] = {'catalog': document_handoff.catalog(plan), 'excerpts': []}
        if context.get('response_mode') == approval_ledger.MODE:
            parent = context.get(approval_ledger.FIELD, {}).get('parent')
            plan = approval_ledger.capture(db, sid, question, before=uid, expected_parent=parent)
            if retry:
                original = json.loads(latest['context_json']).get(approval_ledger.FIELD)
                if original is not None and original != plan:
                    raise ValueError('重試需要原先的決議紀錄，請重新指定來源。')
            context.update({approval_ledger.FIELD: plan, 'documents': plan['documents']})
        if context.get('response_mode') == document_line_copy.MODE:
            plan = document_line_copy.capture(db, sid, question, before=uid)
            context.update({document_line_copy.FIELD: plan, 'documents': plan['documents']})
        if context.get('response_mode') == confirmed_json_delivery.MODE:
            parent = context[confirmed_json_delivery.FIELD]['parent']
            plan = confirmed_json_delivery.capture(db, sid, question, uid, expected_parent=parent)
            context.update({confirmed_json_delivery.FIELD: plan, 'documents': plan['documents']})
        continuations = {tool.MODE: tool for tool in (resource_planning, permission_revision, numbered_handoff)}
        if tool := continuations.get(context.get('response_mode')):
            field = tool.FIELD
            original = context[field]
            selection = {'expected_parent': original['parent']}
            if tool is resource_planning:
                selection['schema'] = original['schema']
            plan = tool.capture(db, sid, question, uid, **selection)
            expected = original if retry or original['parent'] is not None else {**original, 'root': uid}
            if plan != expected or (retry is not None and retry.get(field) != plan):
                raise ValueError(tool.STALE)
            context[field] = plan
        if context.get('context_scope') == confirmed_source_chat.SCOPE:
            if retry:
                previous = db.execute('SELECT context_json FROM answer_runs WHERE id=?', (retry['id'],)).fetchone()
                saved = json.loads(previous[0])
                plan = saved.get(confirmed_source_chat.FIELD)
                if plan is None and saved.get('context_scope') != confirmed_source_chat.SCOPE and confirmed_source_chat.documents_only(question):
                    plan = confirmed_source_chat.capture(store, db, sid, question, uid)
                else:
                    confirmed_source_chat.verify_current(store, db, sid, question, uid, plan)
            else:
                plan = confirmed_source_chat.capture(store, db, sid, question, uid, repair_upload=repair_upload)
            if confirmed_source_parent is not None and plan.get('followup', {}).get('answer_id') != confirmed_source_parent:
                raise ValueError(confirmed_source_chat.SOURCE_CHANGED)
            context.update({confirmed_source_chat.FIELD: plan, 'documents': plan['documents']})
            if spec := context.get(confirmed_source_chat.TABLE_FIELD):
                context[confirmed_source_chat.TABLE_FIELD] = confirmed_source_chat.table_receipt(db, plan, spec, question)
            elif (confirmed_source_chat.QUOTE_FIELD not in context
                  and (prose := confirmed_source_chat.prose_receipt(context))):
                context[confirmed_source_chat.PROSE_FIELD] = prose
        if require_local_document and confirmed_source_chat.local_document_answer(context) is None:
            raise ValueError('指定原文無法直接核對成所需格式。請補上可逐項核對的原文，或開啟使用模型並解除本輪 0 模型 tokens 後再送出。')
        if focus := confirmed_source_chat.repair_handoff(context):
            context[confirmed_source_chat.REPAIR_HANDOFF] = focus
        referenced_quantity = context.get(confirmed_source_chat.FIELD, {}).get('followup', {}).get('quantity_reference')
        if ((require_document_prose or referenced_quantity) and confirmed_source_chat.PROSE_FIELD not in context
                and not confirmed_source_chat.is_named_quote(context)):
            if context[confirmed_source_chat.FIELD].get(confirmed_source_chat.SOURCE_POLICY) != confirmed_source_chat.DOCUMENTS_ONLY:
                raise ValueError('上一則同時使用更正與文件。請明確指定要離線核對的文件行。')
            raise ValueError('無法從指定文件行核對這個數值要求。本輪限 0 模型 tokens，草稿已保留。')
        if context.get('context_scope') == web_plan.SCOPE:
            if retry:
                previous = db.execute('SELECT context_json FROM answer_runs WHERE id=?', (retry['id'],)).fetchone()
                sources = json.loads(previous[0]).get('documents')
                if not web_plan.sources_match(db, sid, question, sources):
                    raise RetryConflict(web_plan.SOURCE_CHANGED)
            else:
                sources = web_plan.capture_sources(db, sid, question)
            context['documents'] = sources
        if context.get('response_mode') == document_chat_compare.MODE:
            plan = document_chat_compare.capture(db, sid, question, before=uid)
            context.update({document_chat_compare.FIELD: plan, 'documents': plan['documents']})
        if context.get('response_mode') == document_calculation.MODE:
            plan = context[document_calculation.FIELD]
            if (plan['schema'] == mixed_trial.FOLLOWUP_PLAN and mixed_trial.pending_quantity(question)
                    and document_calculation.formal_pending_state(db, sid, uid) != {'id': plan['formal_source']['answer_id']}):
                raise ValueError(mixed_trial.PENDING_CHANGED)
            if (plan['schema'] == document_calculation.SCENARIO_SELECTION_PLAN
                    and document_calculation.scenario_search_id(db, sid, before=uid) != plan['search_source']['answer_id']):
                raise ValueError('文件試算清單已變更，請重新查詢後再選擇。')
        from .companion_profile import TONE_SCOPE, validate_tone_source
        if TONE_SCOPE in context:
            validate_tone_source(db, sid, uid, context)
        from . import current_handoff_context, historical_handoff_context, named_topics, scoped_handoff_reply, scoped_handoff_table, scoped_named_topics, work_delivery
        if retry:
            previous = json.loads(latest['context_json'])
            field = scoped_handoff_reply.FIELD
            if isinstance(previous, dict) and field in previous and previous[field] != context.get(field):
                raise RetryConflict('重試所需的交件來源或補答已變更，請核對後重新送出。')
            for handoff in (historical_handoff_context, current_handoff_context):
                field = handoff.FIELD
                if isinstance(previous, dict) and field in previous and previous[field] != context.get(field):
                    raise RetryConflict(handoff.ERROR)
            field = current_handoff_context.CHECK_FIELD
            if isinstance(previous, dict) and field in previous and previous[field] != context.get(field):
                raise RetryConflict(current_handoff_context.ERROR)
            if (isinstance(previous, dict) and work_delivery.LOCAL_PARENT in previous
                    and previous[work_delivery.LOCAL_PARENT] != context.get(work_delivery.LOCAL_PARENT)):
                raise RetryConflict(work_delivery.PARENT_CHANGED)
        if named_topics.is_bound(context.get(named_topics.FIELD)):
            named_topics.validate_origin(db, sid, uid, context)
        if scoped_named_topics.FIELD in context:
            scoped_named_topics.validate_origin(db, sid, uid, context)
        if scoped_handoff_reply.FIELD in context:
            scoped_handoff_reply.validate_origin(db, sid, uid, context)
        if scoped_handoff_table.FIELD in context:
            scoped_handoff_table.validate_origin(db, sid, uid, context)
        if historical_handoff_context.FIELD in context:
            historical_handoff_context.validate_origin(db, sid, uid, context)
        if current_handoff_context.FIELD in context or current_handoff_context.CHECK_FIELD in context:
            current_handoff_context.validate_origin(db, sid, uid, context)
        work_delivery.check_local_parent(db, context, sid, uid)
        if {'待釐清欄位', '正式欄位'}.intersection(context.get('decision_sources', {})):
            from .response_delivery import check_clarification_history
            check_clarification_history(db, context, sid, uid)
        db.execute('INSERT INTO answer_runs(id,session_id,user_message_id,status,context_json) VALUES(?,?,?,\'running\',?)',
                   (run_id, sid, uid, json.dumps(context, ensure_ascii=False)))
    return uid


def finish(store, run_id, answer, context, checks, *, delivery=None, origin=None, usage=None, timing=None,
           check_scoped_feedback=False, model_source_check=None):
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute("SELECT session_id,user_message_id FROM answer_runs WHERE id=? AND status='running'",
                         (run_id,)).fetchone()
        if row is None:
            raise ValueError('回答狀態已改變，沒有另存答案。')
        from . import form_choices
        if form_choices.FIELD in context:
            choice = context[form_choices.FIELD]
            question = context['current_request']
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if (origin != 'local_tool' or checks or usage is not None or delivery is not None
                    or initial.get(form_choices.FIELD) != choice
                    or form_choices.capture(store, db, row['session_id'], question, row['user_message_id']) != choice
                    or answer != form_choices.output(choice)):
                raise ValueError('舊值選擇來源已變更，沒有另存答案。')
        from . import current_handoff_context, historical_handoff_context, named_topics, numbered_handoff, permission_revision, resource_planning, scoped_handoff_reply, scoped_handoff_table, scoped_named_topics
        continuations = {tool.MODE: tool for tool in (resource_planning, permission_revision, numbered_handoff)}
        if tool := continuations.get(context.get('response_mode')):
            field = tool.FIELD
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            plan = tool.validate(context[field], answer, context['current_request'])['plan']
            latest = db.execute('SELECT MAX(id) FROM messages WHERE session_id=?', (row['session_id'],)).fetchone()[0]
            if (origin != 'local_tool' or delivery is not None or checks or usage is not None
                    or initial.get('response_mode') != tool.MODE or initial.get(field) != plan
                    or latest != row['user_message_id']):
                raise ValueError(tool.ERROR)
            tool.validate_origin(db, row['session_id'], row['user_message_id'], plan)
        if named_topics.is_bound(context.get(named_topics.FIELD)):
            named_topics.validate_origin(db, row['session_id'], row['user_message_id'], context)
            if (expected := named_topics.clarification(context)) is not None and (
                    origin != 'local_tool' or answer != expected or delivery is not None or checks or usage is not None):
                raise ValueError(named_topics.SOURCE_CHANGED)
        if scoped_named_topics.FIELD in context:
            scoped_named_topics.validate_origin(db, row['session_id'], row['user_message_id'], context)
        if historical_handoff_context.FIELD in context:
            historical_handoff_context.validate_origin(db, row['session_id'], row['user_message_id'], context)
        current_handoff_fields = (current_handoff_context.FIELD, current_handoff_context.CHECK_FIELD)
        if any(field in context for field in current_handoff_fields):
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            latest_user = db.execute('''SELECT MAX(id) FROM messages WHERE session_id=? AND role='user'
                                        AND id NOT IN (SELECT message_id FROM local_memory_messages)''',
                                     (row['session_id'],)).fetchone()[0]
            if (any(initial.get(field) != context.get(field) for field in current_handoff_fields)
                    or latest_user != row['user_message_id']):
                raise ValueError(current_handoff_context.ERROR)
            current_handoff_context.validate_origin(db, row['session_id'], row['user_message_id'], context)
        if (current_handoff_context.CHECK_FIELD in context
                or (delivery and delivery['method'] == current_handoff_context.METHOD)):
            current_handoff_context.validate_delivery(context, answer, delivery, origin)
        if delivery and delivery['method'] == historical_handoff_context.METHOD and (
                origin != 'model' or historical_handoff_context.clarify_delivery(context, delivery['raw_answer']) != answer):
            raise ValueError(historical_handoff_context.ERROR)
        if scoped_handoff_reply.FIELD in context:
            scoped_handoff_reply.validate_origin(db, row['session_id'], row['user_message_id'], context)
            if (expected := scoped_handoff_reply.next_question(context)) is not None and (
                    origin != 'local_tool' or answer != expected or delivery is not None or checks):
                raise ValueError('下一個缺欄問題與本輪已核對的補答不符。')
        if scoped_handoff_table.FIELD in context:
            scoped_handoff_table.validate_origin(db, row['session_id'], row['user_message_id'], context)
            initial = db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0]
            last_user = db.execute('SELECT MAX(id) FROM messages WHERE session_id=?', (row['session_id'],)).fetchone()[0]
            if (origin != 'local_tool' or delivery is not None or checks or answer != scoped_handoff_table.answer(context)
                    or last_user != row['user_message_id'] or initial != json.dumps(context, ensure_ascii=False)):
                raise ValueError('本機交接表格與本輪已保存的來源不符。')
        if delivery and delivery['method'] in scoped_handoff_reply.DELIVERY_METHODS and (
                origin != 'model' or scoped_handoff_reply.replay_delivery(context, delivery['raw_answer'], delivery['method'])
                != answer):
            raise ValueError('交件整理與本輪原始格式、補答或模型原答不符。')
        if origin == 'model' and scoped_handoff_reply.FIELD in context and scoped_handoff_reply.invalid_final_output(context, answer):
            raise HandoffDeliveryIncomplete()
        from . import approval_ledger, confirmed_answer_read, confirmed_json_delivery, document_chat_compare, document_line_copy, named_setting_read, previous_reply, setting_followup, web_answer_read
        from . import chat_message_compare, confirmed_source_chat, github_change, github_change_diff, github_followup, web_capabilities, web_game_revision, web_plan, web_tool_continue
        from . import web_ability_review, web_learning_status
        from .response_delivery import SCOPED_TOOLS, check_scoped_tool
        if (tool := SCOPED_TOOLS.get(context.get('context_scope'))) is not None:
            source = db.execute('''SELECT r.context_json,q.content FROM answer_runs r
                JOIN messages q ON q.id=r.user_message_id AND q.session_id=r.session_id AND q.role='user'
                WHERE r.id=?''', (run_id,)).fetchone()
            if source is None or json.loads(source[0]).get(tool.FIELD) != context.get(tool.FIELD):
                raise ValueError(tool.BINDING_ERROR)
            check_scoped_tool(tool, context, source[1], answer, delivery)
            from . import closing_evidence
            if tool is closing_evidence:
                tool.validate_origin(db, row['session_id'], row['user_message_id'], context[tool.FIELD], current=True)
        if context.get('context_scope') in previous_reply.VERIFIED_SCOPES:
            previous_reply.validate_bound_origin(db, row['session_id'], row['user_message_id'], context)
        if context.get('response_mode') == previous_reply.COPY_MODE:
            receipt = previous_reply.validate_copy(context[previous_reply.COPY_FIELD], answer, context['current_request'])
            previous_reply.validate_copy_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        if context.get('response_mode') == previous_reply.NUMBERED_COPY_MODE:
            field = previous_reply.NUMBERED_COPY_FIELD
            receipt = previous_reply.validate_numbered_copy(context[field], answer, context['current_request'])
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if not isinstance(initial, dict) or initial.get(field) != receipt['plan']:
                raise ValueError('逐字重貼與當時保存的來源不符。')
            previous_reply.validate_numbered_copy_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        if context.get('response_mode') == chat_message_compare.MODE:
            field = chat_message_compare.FIELD
            receipt = chat_message_compare.validate(context[field], answer, context['current_request'])
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if not isinstance(initial, dict) or initial.get(field) != receipt['plan']:
                raise ValueError('訊息比較與當時保存的來源不符。')
            chat_message_compare.validate_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        if context.get('response_mode') == confirmed_answer_read.MODE:
            receipt = confirmed_answer_read.validate(context[confirmed_answer_read.FIELD], answer, context['current_request'])
            if not confirmed_answer_read.still_current(store, db, row['session_id'], receipt['plan'], row['user_message_id']):
                raise ConfirmedFeedbackChanged()
        if context.get('response_mode') == confirmed_json_delivery.MODE:
            field = confirmed_json_delivery.FIELD
            question = context['current_request']
            plan = confirmed_json_delivery.validate(context[field], answer, question)['plan']
            current = confirmed_json_delivery.capture(db, row['session_id'], question, row['user_message_id'],
                                                      expected_parent=plan['parent'])
            if current != plan or plan['documents'] != context['documents']:
                raise ValueError(confirmed_json_delivery.SOURCE_ERROR)
        if context.get('response_mode') in (named_setting_read.MODE, setting_followup.MODE):
            tool = setting_followup if context['response_mode'] == setting_followup.MODE else named_setting_read
            field = tool.FIELD
            receipt = tool.validate(context[field], answer, context['current_request'])
            plan = receipt['plan']
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if (origin != 'local_tool' or initial.get(field) != plan or checks or usage is not None or delivery is not None):
                raise ValueError('具名助理設定與當時保存的來源不符。')
            tool.validate_origin(db, row['session_id'], row['user_message_id'], plan)
        if context.get('response_mode') == web_capabilities.MODE:
            receipt = web_capabilities.validate(context[web_capabilities.FIELD], answer, context['current_request'])
            web_capabilities.validate_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        if (context.get('response_mode') == web_learning_status.MODE
                and web_learning_status.correction_target(context['current_request']) is not None):
            field = web_learning_status.FIELD
            plan = web_learning_status.validate(context[field], answer, context['current_request'])['plan']
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if (origin != 'local_tool' or initial.get(field) != plan or checks or usage is not None or delivery is not None):
                raise ValueError('這筆更正的學習查閱與原提問不符。')
            web_learning_status.validate_origin(db, row['session_id'], row['user_message_id'], plan, historical=False, store=store)
        if context.get('response_mode') == web_ability_review.MODE:
            field = web_ability_review.FIELD
            plan = web_ability_review.validate(context[field], answer, context['current_request'])['plan']
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if (origin != 'local_tool' or initial.get(field) != plan or checks or usage is not None or delivery is not None):
                raise ValueError(web_ability_review.SOURCE_CHANGED)
            web_ability_review.validate_origin(db, row['session_id'], row['user_message_id'], plan, historical=False)
        if context.get('response_mode') == web_answer_read.MODE:
            receipt = web_answer_read.validate(context[web_answer_read.FIELD], answer, context['current_request'])
            web_answer_read.validate_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        if context.get('response_mode') == web_game_revision.MODE:
            receipt = web_game_revision.validate(context[web_game_revision.FIELD], answer, context['current_request'])
            web_game_revision.validate_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        if context.get('response_mode') == github_followup.MODE:
            receipt = github_followup.validate(context[github_followup.FIELD], answer, context['current_request'])
            github_followup.validate_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        operation = context.get('response_mode')
        continuation_field = web_tool_continue.FIELDS.get(operation)
        if continuation_field or operation in (github_change.MODE, github_change_diff.MODE):
            tool = github_change if operation == github_change.MODE else github_change_diff
            field = continuation_field or tool.FIELD
            validate = web_tool_continue.validator(operation) if continuation_field else tool.validate
            receipt = validate(context[field], answer, context['current_request'])
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if not isinstance(initial, dict) or initial.get(field) != receipt['plan']:
                raise ValueError('工作與當時保存的來源不符。')
            if continuation_field or tool is github_change_diff:
                source_tool = web_tool_continue if continuation_field else tool
                source_tool.validate_origin(db, row['session_id'], row['user_message_id'], receipt['plan'])
        from . import batch_choice_read, document_handoff, document_handoff_choice
        if context.get('response_mode') == batch_choice_read.MODE:
            field = batch_choice_read.FIELD
            plan = batch_choice_read.validate(context[field], answer, context['current_request'])['plan']
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if not isinstance(initial, dict) or initial.get(field) != plan:
                raise ValueError(batch_choice_read.INVALID)
            batch_choice_read.validate_origin(db, row['session_id'], row['user_message_id'], plan, current=True)
        if context.get('response_mode') == document_handoff_choice.MODE:
            field = document_handoff_choice.FIELD
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            plan = document_handoff_choice.validate(context[field], answer, context['current_request'])['plan']
            if initial.get(field) != plan or context['documents'] != plan['documents']:
                raise ValueError(document_handoff_choice.PARENT_CHANGED)
            document_handoff_choice.validate_origin(db, row['session_id'], row['user_message_id'], plan, current=True)
        if context.get('response_mode') == document_handoff.MODE:
            source = db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()
            initial = json.loads(source[0])
            receipt = document_handoff.validate(context[document_handoff.FIELD], answer, context['current_request'])
            plan = receipt['plan']
            if (origin != 'model' or initial.get('context_scope') != document_handoff.MODE
                    or initial.get(document_handoff.FIELD) != plan
                    or initial.get('engine_selection') != context.get('engine_selection')
                    or (usage is not None and usage['model_calls'] != len(receipt['trace']))):
                raise ValueError('附檔交件與啟動時保存的來源不符。')
            document_handoff.validate_origin(db, row['session_id'], row['user_message_id'], plan, current=True)
        if context.get('response_mode') == approval_ledger.MODE:
            receipt = approval_ledger.validate(context[approval_ledger.FIELD], answer, context['current_request'])
            plan = receipt['plan']
            original = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            if (origin != 'local_tool' or original.get(approval_ledger.FIELD) != plan
                    or plan['documents'] != context.get('documents') or checks or usage is not None or delivery is not None):
                raise ValueError('決議核對與當時保存的來源不符。')
            approval_ledger.validate_origin(db, row['session_id'], row['user_message_id'], plan)
        if context.get('response_mode') == document_line_copy.MODE:
            question = context['current_request']
            receipt = document_line_copy.validate(context[document_line_copy.FIELD], answer, question)
            if document_line_copy.capture(db, row['session_id'], question, before=row['user_message_id']) != receipt['plan']:
                raise ValueError('文件來源已在逐字查閱期間變更，請重新指定。')
        if context.get('context_scope') == web_plan.SCOPE and context['documents']['excerpts']:
            if not web_plan.sources_match(db, row['session_id'], context['current_request'], context['documents']):
                raise ValueError('文件來源已在規劃期間變更，請重新指定。')
        if context.get('context_scope') == confirmed_source_chat.SCOPE:
            initial = json.loads(db.execute('SELECT context_json FROM answer_runs WHERE id=?', (run_id,)).fetchone()[0])
            plan = context[confirmed_source_chat.FIELD]
            if (initial.get(confirmed_source_chat.FIELD) != plan or context['documents'] != plan['documents']
                    or initial.get(confirmed_source_chat.TABLE_FIELD) != context.get(confirmed_source_chat.TABLE_FIELD)
                    or initial.get(confirmed_source_chat.PROSE_FIELD) != context.get(confirmed_source_chat.PROSE_FIELD)
                    or initial.get(confirmed_source_chat.QUOTE_FIELD) != context.get(confirmed_source_chat.QUOTE_FIELD)):
                raise ValueError(confirmed_source_chat.SOURCE_CHANGED)
            confirmed_source_chat.verify_current(store, db, row['session_id'], context['current_request'],
                                                 row['user_message_id'], plan)
            if (confirmed_source_chat.QUOTE_FIELD in context
                    and checks != confirmed_source_chat.reply_citations(context, answer)):
                raise ValueError(confirmed_source_chat.QuoteMismatch.message)
            if confirmed_source_chat.is_named_quote(context) and origin != 'local_tool':
                raise ValueError(confirmed_source_chat.SOURCE_CHANGED)
            if confirmed_source_chat.REPAIR_HANDOFF in context and (
                    origin != 'model' or not delivery or delivery['method'] != confirmed_source_chat.REPAIR_METHOD
                    or confirmed_source_chat.repair_handoff_output(context, delivery['raw_answer']) != answer):
                raise ValueError(confirmed_source_chat.SOURCE_CHANGED)
            if local := confirmed_source_chat.local_document_answer(context):
                if origin != 'local_tool' or answer != local or checks != confirmed_source_chat.reply_citations(context, answer):
                    raise ValueError(confirmed_source_chat.SOURCE_CHANGED)
            if confirmed_source_chat.PROSE_FIELD in context:
                if origin != 'local_tool':
                    raise ValueError(confirmed_source_chat.SOURCE_CHANGED)
                confirmed_source_chat.validate_prose(context, answer)
        if context.get('response_mode') == document_chat_compare.MODE:
            original = context[document_chat_compare.FIELD]['plan']
            if document_chat_compare.capture(db, row['session_id'], context['current_request'],
                                             before=row['user_message_id']) != original:
                raise ValueError('文件來源已在比較期間變更，請重新指定。')
        if check_scoped_feedback and 'answer_feedback' in context:
            from .answer_feedback import scoped_feedback_current
            from .topic_window import FIELD
            if not scoped_feedback_current(store, db, row['session_id'], context['answer_feedback'],
                                           context.get('current_request', ''), since=context.get(FIELD, 0),
                                           before=row['user_message_id']):
                raise ConfirmedFeedbackChanged()
        from .pending_choices import requires_history_validation, verified_output
        if requires_history_validation(context):
            from . import work_delivery
            from .response_delivery import check_clarification_history
            result = verified_output(context)
            if not result or result[0] != answer:
                raise ValueError('交付答案與核對過的來源不符，沒有另存答案。')
            question = db.execute('''SELECT role,content FROM messages WHERE id=? AND session_id=? AND id=(
                    SELECT MAX(id) FROM messages WHERE session_id=? AND id NOT IN (SELECT message_id FROM local_memory_messages)
                )''', (row['user_message_id'], row['session_id'], row['session_id'])).fetchone()
            if question is None or tuple(question) != ('user',context['current_request']):
                raise ValueError('交付所需的對話已變更，沒有另存答案。')
            check_clarification_history(db, context, row['session_id'], row['user_message_id'])
            work_delivery.check_local_parent(db, context, row['session_id'], row['user_message_id'])
        if model_source_check is not None:
            model_source_check(store, db, context.get('engine_selection'))
        mid = db.execute("INSERT INTO messages(session_id,role,content) VALUES(?,'assistant',?)", (row['session_id'], answer)).lastrowid
        saved_context = {**context, ORIGIN_FIELD: origin} if origin is not None else context
        if origin == 'model' and (metrics := checked_token_usage(usage)) is not None:
            saved_context[USAGE_FIELD] = metrics
        if (timing := checked_timing(timing)) is not None:
            saved_context = {**saved_context, TIMING_FIELD: timing}
        db.execute('INSERT INTO answer_contexts(message_id,payload) VALUES(?,?)', (mid, json.dumps(saved_context, ensure_ascii=False)))
        db.execute('INSERT INTO answer_checks(message_id,payload) VALUES(?,?)', (mid, json.dumps(checks, ensure_ascii=False)))
        if delivery is not None:
            from .response_delivery import save
            save(db, mid, answer, delivery)
        db.execute("UPDATE answer_runs SET status='succeeded',answer_message_id=?,finished_at=CURRENT_TIMESTAMP WHERE id=?", (mid, run_id))
    return mid


def fail(store, run_id, code, *, timing=None, process_diagnostic=None):
    code = code if code in ERROR_LABELS and code != 'owner_lost' else 'unexpected_error'
    details = {}
    if (timing := checked_timing(timing)) is not None:
        details[TIMING_FIELD] = timing
    if (process_diagnostic := checked_process_diagnostic(code, process_diagnostic)) is not None:
        details[PROCESS_DIAGNOSTIC_FIELD] = process_diagnostic
    recorded = json.dumps(details, ensure_ascii=False) if details else None
    with store.connect() as db:
        db.execute('''UPDATE answer_runs SET status=?,error_code=?,finished_at=CURRENT_TIMESTAMP,
                         context_json=CASE WHEN ? IS NULL OR NOT json_valid(context_json)
                                           THEN context_json ELSE json_patch(context_json, ?) END
                      WHERE id=? AND status='running' ''',
                   ('cancelled' if code == 'cancelled' else 'failed', code, recorded, recorded, run_id))


def context_status(store, sid, *, since=0):
    return [{**row, 'explanation': ('本機只記錄尚未完成，不能據此確認雲端推理仍在運作。' if row['status'] == 'running' else
                                  '答案已保存。' if row['status'] == 'succeeded' else ERROR_LABELS.get(row['error_code'], ERROR_LABELS['unexpected_error']))}
            for row in runs(store, sid, 3) if row['user_message_id'] >= since]


def conversation_tail(store, sid):
    with store.connect() as db:
        row = db.execute('''SELECT m.id AS message_id,m.role,
            EXISTS(SELECT 1 FROM local_memory_messages l WHERE l.message_id=m.id) AS local_memory
            FROM messages m WHERE session_id=? ORDER BY m.id DESC LIMIT 1''', (sid,)).fetchone()
    return dict(row) if row else None
