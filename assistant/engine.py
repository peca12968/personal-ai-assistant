from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .context import (CURRENT_MESSAGE_ONLY, correction_context, current_message_only, followup_query,
                      make_context, select_excerpts)
from .documents import check_citations, retrieve_documents
from .tasks import task_context
from .communication import conversation_style
from .evolution_status import improvement_context
from .memory_commands import handle_command, parse_command
from . import (answer_feedback, confirmed_document_table_values, confirmed_source_chat, confirmed_table_citations,
               confirmed_table_quantities, confirmed_table_values)
from . import answer_runs, conversation_reference, named_topics, pending_choices, scoped_handoff_reply, scoped_named_topics, withdrawn_choice, work_delivery
from . import chat_message_compare, closing_evidence, historical_handoff_context, previous_reply, project_review, topic_window, web_game, web_game_choice, web_permission_plan, web_plan, web_tool_task
from . import current_handoff_context, form_choices
from .memory_aliases import GUIDANCE as MEMORY_ALIAS_GUIDANCE
from .autonomy_status import goal_context
from .companion_profile import GUIDANCE as COMPANION_GUIDANCE, TONE_SCOPE, get_profile, saved_setting_read, tone_guidance, tone_scope

ROOT = Path(__file__).resolve().parents[1]
MAX_QUESTION_CHARS = 16000
MAX_PROMPT_BYTES = 2 * 1024 * 1024
MAX_ANSWER_BYTES = 2 * 1024 * 1024
IIS_CHAT_INTERFACE = 'local_iis_chat'


def is_iis_chat(context):
    selection = context.get('engine_selection')
    return isinstance(selection, dict) and selection.get('interface') == IIS_CHAT_INTERFACE


def iis_runtime_guide():
    return (ROOT / 'prompts/iis-runtime.txt').read_text(encoding='utf-8').rstrip('\n')


class EngineError(RuntimeError):
    def __init__(self, message, code='engine_error', *, process_diagnostic=None):
        super().__init__(message)
        self.code = code
        self.process_diagnostic = process_diagnostic


@contextmanager
def answer_directory(workdir):
    temporary = tempfile.TemporaryDirectory(prefix='answer-', dir=workdir)
    original_error = None
    try:
        yield temporary.name
    except Exception as exc:
        original_error = exc
        raise
    finally:
        # Windows may briefly retain a file handle after process exit. Retry only
        # cleanup of this owned directory, with a short finite bound.
        for attempt in range(5):
            try:
                temporary.cleanup()
                break
            except PermissionError:
                if attempt < 4:
                    time.sleep(0.1)
                    continue
            except OSError:
                pass
            prefix = str(original_error) + ' ' if isinstance(original_error, EngineError) else ''
            raise EngineError(prefix + '推理暫存資料未能完全清理；本次不標記完成。', 'temp_cleanup_failed') from None


def find_codex():
    executable = shutil.which("codex")
    if executable:
        return executable
    root = Path(os.environ.get("LOCALAPPDATA", "")) / "OpenAI/Codex/bin"
    candidates = list(root.glob("*/codex.exe")) if root.is_dir() else []
    if candidates:
        return str(max(candidates, key=lambda p: p.stat().st_mtime))
    raise EngineError("找不到 Codex CLI。請先安裝 Codex 並執行 codex login。")


def render_prompt_parts(context):
    private_fields = {work_delivery.HISTORY_KEY, work_delivery.BATCH_LOOKUPS,
                      answer_runs.ORIGIN_FIELD, answer_runs.USAGE_FIELD, answer_runs.TIMING_FIELD,
                      topic_window.FIELD}
    if private_fields.intersection(context):
        context = {key: value for key, value in context.items() if key not in private_fields}
    isolated = context.get('context_scope') == CURRENT_MESSAGE_ONLY
    if isolated and 'retry_of' in context:
        # This is local run provenance, not a source for a standalone answer.
        context = {key: value for key, value in context.items() if key != 'retry_of'}
    web_chat = is_iis_chat(context)
    from . import document_handoff
    from .response_delivery import SCOPED_TOOLS, scoped_prompt_data
    if web_chat and context.get('context_scope') == document_handoff.MODE and document_handoff.STAGE in context:
        from .local_chat_budget import DATA_BOUNDARY
        guide = document_handoff.messages(context)[0]['content']
        return guide, DATA_BOUNDARY + scoped_prompt_data(context)
    if web_chat and context.get('context_scope') == confirmed_source_chat.SCOPE:
        from .local_chat_budget import DATA_BOUNDARY
        return confirmed_source_chat.source_guidance(context), DATA_BOUNDARY + scoped_prompt_data(context)
    if web_chat and context.get('context_scope') == web_plan.SCOPE and web_plan.objective(context.get('current_request')):
        from .local_chat_budget import DATA_BOUNDARY
        return web_plan.GUIDANCE, DATA_BOUNDARY + scoped_prompt_data(context)
    if web_chat and (tool := SCOPED_TOOLS.get(context.get('context_scope'))) is not None:
        from .local_chat_budget import DATA_BOUNDARY
        return tool.GUIDANCE, DATA_BOUNDARY + scoped_prompt_data(context)
    if web_chat and context.get('context_scope') == previous_reply.LINES_SCOPE:
        from .local_chat_budget import DATA_BOUNDARY
        return previous_reply.LINES_GUIDANCE, DATA_BOUNDARY + scoped_prompt_data(context)
    system_file = 'iis-chat.txt' if web_chat else 'system.txt'
    instructions = (ROOT / 'prompts' / system_file).read_text(encoding='utf-8')
    from .response_delivery import (GUIDANCE, PROMPT_MARKER, FOCUSED_GUIDANCE, POLICY_MARKER, WEB_GUIDANCE,
                                    focused_help, policy_reference)
    from .prompt_scope import (TRANSCRIPTION_GUIDANCE, transcription_focus, transcription_format,
                              OUTER_GUIDANCE, transcription_source, SOURCE_GUIDANCE, transcription_block)
    policy = policy_reference(context)
    copy_focus = transcription_focus(context)
    copy_format = transcription_format(context) if copy_focus else None
    copy_source = transcription_source(context) if copy_focus else None
    if 'transcription_format' in context and context['transcription_format'] != copy_format:
        copy_focus = False
    if 'transcription_source' in context and context['transcription_source'] != copy_source:
        copy_focus = False
    if copy_focus:
        instructions = TRANSCRIPTION_GUIDANCE
    else:
        instructions = (FOCUSED_GUIDANCE if policy is not None and focused_help(context)
                        else instructions.replace(PROMPT_MARKER, WEB_GUIDANCE if web_chat else GUIDANCE))
        if web_chat:
            marker = '{{iis_runtime_guidance}}'
            runtime = iis_runtime_guide()
            instructions = instructions.replace(marker, runtime) if marker in instructions else instructions + '\n' + runtime
    instructions += '\n' + (ROOT / 'prompts/communication.txt').read_text(encoding='utf-8')
    instructions += '\n' + COMPANION_GUIDANCE
    if not copy_focus:
        instructions += tone_guidance(context)
    instructions += '\n' + answer_feedback.GUIDANCE
    instructions += answer_feedback.scope_guidance(context.get('answer_feedback', {}))
    instructions += '\n' + MEMORY_ALIAS_GUIDANCE
    if policy is not None:
        instructions += POLICY_MARKER + json.dumps(policy, ensure_ascii=False)
    instructions += ('\n交付檢查：遵守本輪明確格式；逐字照抄或轉錄只輸出指定內容，界定範圍的引號不算內容。'
                     '精簡仍須回答各個所問部分，包括適用範圍與判斷所需證據。')
    if isolated:
        instructions += ('\n本輪依這則訊息和本輪實際提供的圖片回答。'
                         '所需資料未在本輪提供時，按使用者指定的格式指出缺漏。')
    if previous_reply.active(context):
        instructions += '\n' + previous_reply.scope_guidance(context)
    if scoped_handoff_reply.FIELD in context:
        instructions += scoped_handoff_reply.reply_guidance(context)
    elif scoped_named_topics.FIELD in context:
        instructions += scoped_handoff_reply.scoped_guidance(context)
    elif named_topics.valid_reference(context.get('current_request'), context.get('named_topic')):
        instructions += named_topics.GUIDANCE
        if named_topics.CHOICE in context[named_topics.FIELD]:
            instructions += '\n' + named_topics.CHOICE_GUIDANCE
    if context.get('decision_sources'):
        instructions += pending_choices.GUIDANCE
    elif context.get('本輪接續'):
        instructions += conversation_reference.guidance(context)
    if historical_handoff_context.FIELD in context:
        instructions += historical_handoff_context.guidance(context)
    if copy_focus and copy_format is not None:
        instructions += '\n' + OUTER_GUIDANCE[copy_format['outer_quotes']]
    literal_data = ''
    if copy_focus and copy_source is not None and context.get('transcription_source') == copy_source:
        instructions += '\n' + SOURCE_GUIDANCE
        literal_data = transcription_block(context) or ''
    data = literal_data + "\n\n以下 JSON 是使用者資料與當前問題：\n" + json.dumps(context, ensure_ascii=False)
    return instructions, data


def render_prompt(context):
    return ''.join(render_prompt_parts(context))


def build_prompt(question, history, memories, brief=None, excerpts=None):
    return render_prompt(make_context(question, history, memories, brief, excerpts))


class CodexEngine:
    def __init__(self, data_dir: Path, timeout=240):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('引擎逾時需為有限的正秒數。')
        # CLI -C and output paths must remain valid after Popen changes cwd.
        self.workdir = Path(data_dir).resolve() / "engine-workspace"
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout

    def command(self, output):
        cmd = [find_codex(), "exec", "--ignore-user-config", "--ephemeral",
               "--skip-git-repo-check", "--sandbox", "read-only", "--color", "never",
               "-c", 'approval_policy="never"', "-c", 'web_search="disabled"',
               "-c", "project_doc_max_bytes=0",
               "-C", str(self.workdir), "--output-last-message", str(output)]
        # Model output is text only. Scoped autonomy tools are dispatched by the host.
        for feature in ("shell_tool", "unified_exec", "apps", "plugins", "multi_agent",
                        "browser_use", "computer_use", "image_generation", "skill_search"):
            cmd.extend(["--disable", feature])
        return cmd + ["-"]

    @staticmethod
    def stop(process):
        if process.poll() is not None:
            return
        if os.name == "nt":
            try:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW, timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass  # Still try to terminate the exact process we created.
        if process.poll() is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass

    def answer_images(self, prompt, images, cancel=None):
        return self.answer(prompt, cancel, images=images)

    def answer(self, prompt, cancel: threading.Event | None = None, *, images=()):
        deadline = time.monotonic() + self.timeout

        def check_running():
            if cancel and cancel.is_set():
                raise EngineError('已停止這次回答。', 'cancelled')
            if time.monotonic() >= deadline:
                raise EngineError('回答逾時（含啟動與傳送問題），請稍後重試或縮短內容。', 'timeout')

        check_running()
        if not isinstance(prompt, str):
            raise EngineError('推理輸入必須是文字。', 'invalid_input')
        try:
            payload = prompt.encode('utf-8')
        except UnicodeError:
            raise EngineError('推理輸入包含無效文字。', 'invalid_input') from None
        if len(payload) > MAX_PROMPT_BYTES:
            raise EngineError('本次參考內容超過 2 MiB，請減少文件或縮短內容。', 'input_too_large')
        from .image_inputs import MAX_ATTACHMENTS, inspect_bytes
        if not isinstance(images, (tuple, list)) or len(images) > MAX_ATTACHMENTS:
            raise EngineError('每次最多附上4張圖片。', 'invalid_input')
        if images:
            images = tuple(images)
            for data in images:
                check_running()
                inspect_bytes(data)
        try:
            return self._answer(payload, check_running, images) if images else self._answer(payload, check_running)
        except OSError:
            raise EngineError('無法讀寫本機推理暫存資料，請檢查磁碟空間與存取權限。', 'local_io') from None

    def _answer(self, payload, check_running, images=()):
        from scripts.learning.runtime import ModelPowerRequired, require_web_model
        try:
            require_web_model('chat')
        except ModelPowerRequired as exc:
            raise EngineError(str(exc), 'web_power_required') from None
        with answer_directory(self.workdir) as tmp:
            output = Path(tmp) / "answer.txt"
            # A seekable stdin file avoids a blocked parent-side pipe write when the
            # child never reads. All temporary prompt/output files close before cleanup.
            with tempfile.TemporaryFile(dir=tmp) as source, (Path(tmp) / "stdout.log").open("wb") as stdout, (Path(tmp) / "stderr.log").open("wb") as stderr:
                source.write(payload)
                source.seek(0)
                check_running()
                command = self.command(output)
                if images:
                    from .image_inputs import inspect_bytes
                    if command[-1] != '-':
                        raise EngineError('圖片引擎命令缺少標準輸入位置。', 'invalid_input')
                    flags = []
                    for position, data in enumerate(images, 1):
                        check_running()
                        extension = 'png' if inspect_bytes(data)['format'] == 'PNG' else 'jpg'
                        target = Path(tmp) / f'image-{position:02}.{extension}'
                        target.write_bytes(data)
                        # Generated relative names avoid CLI comma splitting of original paths.
                        flags.extend(['--image', str(target.relative_to(self.workdir))])
                    command = command[:-1] + flags + ['--', '-']
                check_running()
                try:
                    process = subprocess.Popen(command, stdin=source,
                        stdout=stdout, stderr=stderr, cwd=self.workdir,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                except OSError:
                    raise EngineError('無法啟動推理引擎，請確認 Codex CLI 仍可執行，或執行 --doctor 檢查。', 'launch_failed') from None
                try:
                    while process.poll() is None:
                        check_running()
                        time.sleep(0.15)
                    check_running()  # Cancellation/timeout also wins over a just-finished output.
                    if process.returncode != 0:
                        raise EngineError(f'推理引擎提前結束（退出碼 {process.returncode}），沒有保存答案。請檢查登入、網路或使用額度；目前無法確認具體原因。', 'process_failed')
                    if not output.exists():
                        raise EngineError('推理引擎未傳回答案，請重試。', 'empty_response')
                    with output.open('rb') as result:
                        raw = result.read(MAX_ANSWER_BYTES + 1)
                    if len(raw) > MAX_ANSWER_BYTES:
                        raise EngineError('引擎回覆超過 2 MiB，未保存為完成答案；請縮小需求。', 'output_too_large')
                    try:
                        answer = raw.decode('utf-8').strip()
                    except UnicodeError:
                        raise EngineError('引擎回覆不是有效 UTF-8 文字，未保存答案。', 'invalid_response') from None
                    if not answer:
                        raise EngineError('推理引擎傳回空白答案，請重試。', 'empty_response')
                    check_running()
                    return answer
                finally:
                    try:
                        self.stop(process)
                        process.wait(timeout=10)
                    except (OSError, subprocess.TimeoutExpired):
                        raise EngineError('已要求停止引擎，但尚無法確認程序結束；本次不標記完成。', 'cleanup_unconfirmed') from None


class Assistant:
    def __init__(self, store, engine, *, allow_local_calculation=True, allow_local_transcription=True,
                 allow_local_evidence=True):
        self.store, self.engine = store, engine
        self.allow_local_calculation = allow_local_calculation
        if type(allow_local_transcription) is not bool:
            raise ValueError('本機轉錄開關需為布林值。')
        self.allow_local_transcription = allow_local_transcription
        if type(allow_local_evidence) is not bool:
            raise ValueError('本機條件核對開關需為布林值。')
        self.allow_local_evidence = allow_local_evidence

    def prepare_context(self, sid, question, exclude_message_id=None):
        isolated = current_message_only(question)
        describe = getattr(self.engine, 'describe', None)
        selection = describe() if callable(describe) else None
        if isolated:
            context = make_context(question, [], [])
            context.update(context_scope=CURRENT_MESSAGE_ONLY, documents={'catalog': [], 'excerpts': []},
                           communication=conversation_style(question, []))
        else:
            context, followup = self._conversation_context(sid, question, exclude_message_id, selection)
        if callable(describe):
            context['engine_selection'] = selection
        if not isolated and not is_iis_chat(context):
            from .learning_queue import help_context
            learning_help = help_context(question + ('\n' + followup if followup else ''))
            if learning_help is not None:
                from .idle_learning import capabilities
                learning_help.update(capabilities())
                context['learning_capabilities'] = learning_help
            from .response_delivery import help_context as delivery_help_context
            if delivery_help := delivery_help_context(question):
                context['delivery_capabilities'] = delivery_help
        if not self.allow_local_calculation:
            context['calculation_mode'] = 'model_only_evaluation'
        if not self.allow_local_transcription:
            context['transcription_mode'] = 'model_only_evaluation'
        from .prompt_scope import transcription_focus, transcription_format, transcription_source
        if copy_format := transcription_format(context):
            context['transcription_format'] = copy_format
        if copy_source := transcription_source(context):
            context['transcription_source'] = copy_source
        if self.allow_local_evidence and not isolated and not transcription_focus(context):
            from scripts.learning.runtime import web_lookup_allowed

            def verify_setting_read(mid):
                with self.store.connect() as db:
                    return saved_setting_read(db, sid, mid)

            if ((not is_iis_chat(context) or web_lookup_allowed())
                    and (scope := tone_scope(context, lookup_verified=verify_setting_read))):
                context[TONE_SCOPE] = scope
        selection = context.get('engine_selection')
        if self.allow_local_evidence and not isolated and isinstance(selection, dict) and (
                selection.get('precision') == 'Q8_0' and is_iis_chat(context)):
            from scripts.learning.runtime import web_chat_routes_allowed
            from .qwen27_engine import (WORK_RECORD_RESUME, ordinary_iis_context,
                                        work_record_resume, work_record_resume_requested)
            if (web_chat_routes_allowed() and work_record_resume_requested(question, context['recent_conversation'])
                    and ordinary_iis_context(context) is not None):
                history = self.store.messages(sid, 64, exclude_local=True, exclude_message_id=exclude_message_id)
                rows = [{'message_id': row['id'], 'role': row['role'], 'content': row['content'][:6000],
                         'truncated': len(row['content']) > 6000} for row in history]
                if resume := work_record_resume({'current_request': question, 'recent_conversation': rows}):
                    context[WORK_RECORD_RESUME] = resume
        if self.allow_local_evidence and not isolated and isinstance(selection, dict):
            if selection.get('kind') == 'local_qwen':
                return self._add_conversation_sources(sid, context, exclude_message_id)
            if selection.get('model') == 'Qwen3.8-27B' and selection.get('engine') == 'llama.cpp CUDA':
                reference = self._retained_choice_order(sid, context, exclude_message_id)
                if reference:
                    context['本輪接續'] = reference
                elif (is_iis_chat(context) and not context.get('named_topic')
                      and scoped_named_topics.FIELD not in context and scoped_handoff_reply.FIELD not in context
                      and historical_handoff_context.requested_choices(question)):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        earlier = historical_handoff_context.capture(db, sid, exclude_message_id or 2**63 - 1, context)
                    if earlier is not None:
                        context[historical_handoff_context.FIELD] = earlier
                elif (is_iis_chat(context) and not context.get('named_topic')
                      and scoped_named_topics.FIELD not in context and scoped_handoff_reply.FIELD not in context
                      and current_handoff_context.requested_fields(question)):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        evidence = current_handoff_context.capture_evidence(db, sid, exclude_message_id or 2**63 - 1, context)
                    if evidence is not None:
                        context[current_handoff_context.CHECK_FIELD] = evidence
                        if not current_handoff_context.sources_visible(context, evidence):
                            context[current_handoff_context.FIELD] = evidence
        return context

    def _retained_choice_order(self, sid, context, exclude_message_id):
        request = conversation_reference.retained_order_request(context)
        if not request:
            return None
        history = self.store.messages(sid, 64, exclude_local=True, exclude_message_id=exclude_message_id,
                                      since=context.get(topic_window.FIELD, 0))
        return conversation_reference.retained_order(request, history)

    def _add_conversation_sources(self, sid, context, exclude_message_id):
        verified_delivery = self.allow_local_calculation and callable(getattr(self.engine, 'answer_with_delivery', None))
        candidate = work_delivery.with_verified_batch_lookups(self.store, sid, context) if verified_delivery else context
        sources = pending_choices.for_request(candidate)
        if withdrawn_choice.has_linked_sources(sources) and not verified_delivery:
            sources = None
        if not sources and verified_delivery and work_delivery.accepts_history(context['current_request']):
            history = self.store.messages(sid, work_delivery.HISTORY_LIMIT, exclude_local=True,
                                          exclude_message_id=exclude_message_id, since=context.get(topic_window.FIELD, 0))
            extra = work_delivery.extended_context(context, history)
            if extra:
                candidate = work_delivery.with_verified_batch_lookups(self.store, sid, extra)
                sources = pending_choices.for_request(candidate)
        if sources:
            context = candidate
            context['decision_sources'] = sources
        else:
            reference = (conversation_reference.for_request(context)
                         or self._retained_choice_order(sid, context, exclude_message_id))
            if reference:
                context['本輪接續'] = reference
        return context

    def _conversation_context(self, sid, question, exclude_message_id, selection=None):
        since = (topic_window.lower_bound(self.store, sid, question, exclude_message_id)
                 if getattr(self.engine, 'interface', None) == IIS_CHAT_INTERFACE else 0)
        history = self.store.messages(sid, 16, exclude_local=True, exclude_message_id=exclude_message_id, since=since)
        memories = self.store.retrieve(question)
        followup = followup_query(question, history)
        if followup:
            seen = {row["id"] for row in memories}
            for row in self.store.retrieve(followup):
                if row["id"] not in seen:
                    memories.append(row)
                    seen.add(row["id"])
        older = (self.store.earlier_user_messages(sid, history[0]['id'], exclude_local=True,
                                                 exclude_message_id=exclude_message_id, since=since) if history else [])
        preferred = ()
        if (older and self.allow_local_evidence and isinstance(selection, dict)
                and selection.get('precision') == 'Q8_0' and selection.get('interface') == IIS_CHAT_INTERFACE):
            from scripts.learning.runtime import web_chat_routes_allowed
            from .qwen27_engine import earlier_spoken_sources

            if web_chat_routes_allowed():
                preferred = earlier_spoken_sources(question, older, history)
        excerpts = select_excerpts(question, older, followup=followup, preferred=preferred)
        context = make_context(question, history, memories, self.store.session_brief(sid), excerpts)
        if since:
            context[topic_window.FIELD] = since
        corrections = (self.store.earlier_correction_messages(sid, history[0]['id'], exclude_message_id,
                                                            provided=excerpts, since=since) if history else [])
        context['answer_feedback'] = answer_feedback.for_chat(self.store, sid, question, since=since)
        context['earlier_user_corrections'] = correction_context(question, corrections)
        documents = self.store.documents(sid, include_content=True)
        context["documents"] = retrieve_documents(question + ("\n" + followup if followup else ""), documents,
                                                  reference_query=question)
        context['task_runs'] = task_context(self.store, sid, question)
        context['autonomous_goals'] = goal_context(self.store, sid, question, before=exclude_message_id)
        context['communication'] = conversation_style(question, history)
        context['companion_profile'] = get_profile(self.store)
        context['self_improvement'] = improvement_context(ROOT, question)
        context['answer_attempts'] = answer_runs.context_status(self.store, sid, since=since)
        context['conversation_tail'] = answer_runs.conversation_tail(self.store, sid)
        tail = context['conversation_tail']
        if scoped := scoped_named_topics.reference(self.store, sid, question, tail, exclude_message_id):
            context[scoped_named_topics.FIELD] = scoped
        elif continuation := scoped_handoff_reply.reference(self.store, sid, question, tail, exclude_message_id):
            context[scoped_handoff_reply.FIELD] = continuation
        elif topic := named_topics.reference(self.store, sid, question, tail, exclude_message_id):
            context['named_topic'] = topic
        return context, followup

    def ask(self, sid, question, cancel=None, *, draft=None, image_ids=(), expected_scenario_search=None,
            confirmed_source_parent=None, expected_setting_parent=None, repair_upload=None, expected_formal_pending=None):
        return self._ask(sid, question, cancel, draft=draft, image_ids=image_ids,
                         expected_scenario_search=expected_scenario_search, confirmed_source_parent=confirmed_source_parent,
                         expected_setting_parent=expected_setting_parent, repair_upload=repair_upload,
                         expected_formal_pending=expected_formal_pending)

    def retry(self, sid, cancel=None, *, expected_run_id=None):
        target = answer_runs.retry_target(self.store, sid, expected_id=expected_run_id)
        return self._ask(sid, target['question'], cancel, retry=target, confirmed_source_parent=target.get('quantity_parent'))

    def _ask(self, sid, question, cancel=None, retry=None, draft=None, image_ids=(), expected_scenario_search=None,
             *, confirmed_source_parent=None, local_work_parent=None, expected_setting_parent=None, repair_upload=None,
             expected_formal_pending=None):
        if cancel and cancel.is_set():
            raise EngineError('已停止這次回答。', 'cancelled')
        question = question.strip()
        if not question or len(question) > MAX_QUESTION_CHARS:
            raise ValueError("問題需為 1–16000 字。")
        from scripts.learning.runtime import web_lookup_allowed
        from .qwen27_engine import possible_short_web_reply, quick_web_reply
        lookup_only = web_lookup_allowed(lookup_only=True)
        short_lookup = lookup_only and possible_short_web_reply(question)
        command = parse_command(question)
        if command is not None and retry is None:
            if lookup_only:
                raise ValueError('本輪只允許查閱。草稿已保留。')
            if image_ids:
                raise ValueError('本機記憶指令不能同時附圖；請先取消圖片選取。')
            return handle_command(self.store, sid, question, command, cancel, draft=draft)
        from .image_inputs import prepare, validate_metadata, GUIDANCE
        historical = None
        if retry:
            with self.store.connect() as db:
                saved = db.execute('SELECT context_json FROM answer_runs WHERE id=? AND session_id=?', (retry['id'], sid)).fetchone()
                if saved is None:
                    raise ValueError('原回答紀錄已不存在，沒有重試。')
                previous = json.loads(saved[0])
            historical = previous.get('image_inputs')
            if historical is not None:
                validate_metadata(historical)
                image_ids = tuple(item['id'] for item in historical)
        image_metadata, image_payloads = prepare(self.store, sid, image_ids, historical=historical)
        from . import chat_calculation
        calculation = chat_calculation.parse_request(question) if self.allow_local_calculation else None
        from . import document_calculation, formal_reference, mixed_trial
        document_plan = None
        if self.allow_local_calculation and not image_metadata:
            before = retry['user_message_id'] if retry else None
            if document_calculation.matches_original_followup(question):
                document_plan = document_calculation.capture_original(self.store, sid, question, before)
            elif document_calculation.matches_scenario_revision(question):
                document_plan = document_calculation.capture_scenario_revision(self.store, sid, question, before)
            elif (mixed_trial.request(question) or mixed_trial.followup(question) or mixed_trial.named_followup(question)
                  or mixed_trial.trial_read(question) or formal_reference.request(question) or expected_formal_pending is not None
                  or document_calculation.accepts_pending_quantity(self.store, sid, question, before)):
                document_plan = document_calculation.capture_mixed_trial(
                    self.store, sid, question, before, expected_pending=expected_formal_pending)
            elif document_calculation.matches_scenario_comparison(question):
                document_plan = document_calculation.capture_comparison(self.store, sid, question, before)
            elif document_calculation.matches_scenario_search(question):
                document_plan = document_calculation.capture_scenario_search(self.store, sid, question, before, cancel)
            elif document_calculation.matches_scenario_selection(question):
                previous_plan = previous.get(document_calculation.FIELD) if retry else None
                document_plan = document_calculation.capture_scenario_selection(self.store, sid, question, before, previous_plan)
            else:
                document_plan = document_calculation.parse_live_request(question)
        if expected_scenario_search is not None and (
            not document_plan or document_plan.get('search_source', {}).get('answer_id') != expected_scenario_search
        ):
            raise ValueError('文件試算清單已變更，請重新查詢後再選擇。')
        if expected_formal_pending is not None and (not document_plan or not mixed_trial.pending_quantity(question)):
            raise ValueError(mixed_trial.PENDING_CHANGED)
        from . import chat_transcription
        transcription = (chat_transcription.parse_request(question)
                         if self.allow_local_transcription and not image_metadata else None)
        from . import chat_evidence
        evidence = chat_evidence.parse_request(question) if self.allow_local_evidence else None
        from . import confirmed_answer_read, named_setting_read, profile_tone_read, setting_followup, web_answer_read
        from scripts.learning.runtime import web_chat_routes_allowed
        iis_evidence = self.allow_local_evidence and getattr(self.engine, 'interface', None) == IIS_CHAT_INTERFACE
        scoped_chat = iis_evidence and web_chat_routes_allowed()
        local_work = (lookup_only and iis_evidence and not image_metadata and
                      (local_work_parent is not None or work_delivery.matches_json_request(question)))
        if local_work_parent is not None and not local_work:
            raise ValueError(work_delivery.PARENT_CHANGED)
        offline_source_lookup = lookup_only and iis_evidence and confirmed_source_chat.prose_lookup(
            question, quantity_parent=confirmed_source_parent)
        offline_document_repair = (lookup_only and iis_evidence
                                   and confirmed_source_chat.local_document_request(question))
        confirmed_sources = offline_source_lookup or offline_document_repair or (
            scoped_chat and (confirmed_source_chat.matches(question) or confirmed_source_parent is not None))
        if confirmed_sources:
            confirmed_source_chat.validate_request(question)
            if image_metadata:
                raise ValueError('本輪限用指定的文字來源，請先取消圖片選取。')
        plan_only = web_plan.objective(question) if scoped_chat else None
        if scoped_chat and question.startswith(web_plan.PREFIX):
            if plan_only is None:
                raise ValueError('請先輸入要規劃的工作。')
            web_plan.split_sources(plan_only)
            if image_metadata:
                raise ValueError('規劃模式以這輪文字為準，請先取消圖片選取。')
        review = scoped_chat and project_review.requested_count(question) is not None
        tool_plan = web_tool_task.proposal_plan(question, current=True) if scoped_chat else None
        game_tool = web_game
        game_proposal = game_tool.proposal_plan(question) if scoped_chat else None
        if scoped_chat and game_proposal is None:
            game_tool = web_game_choice
            game_proposal = game_tool.proposal_plan(question)
        if review and image_metadata:
            raise ValueError('本機 Git 摘要使用提交紀錄，請先取消圖片選取。')
        if game_proposal is not None and image_metadata:
            raise ValueError('本機遊戲使用文字設定，請先取消圖片選取。')
        if tool_plan is not None and image_metadata:
            raise ValueError('工具工作使用本輪文字，請先取消圖片選取。')
        if scoped_chat and image_metadata and (previous_reply.requested_scope(question) in (previous_reply.LINES_SCOPE, previous_reply.TURN_SCOPE)
                                              or previous_reply.numbered_copy_matches(question)
                                              or chat_message_compare.matches(question, store=self.store, sid=sid)):
            raise ValueError('本輪只使用指定訊息的原文，請先取消圖片選取。')
        tone_read = self.allow_local_evidence and not image_metadata and profile_tone_read.matches(question)
        named_setting = self.allow_local_evidence and not image_metadata and named_setting_read.matches(question)
        setting_lookup = (self.allow_local_evidence and not image_metadata and setting_followup.accepts(
            self.store, sid, question, retry['user_message_id'] if retry else 2**63 - 1))
        if expected_setting_parent is not None and not setting_lookup:
            raise ValueError(setting_followup.PARENT_CHANGED)
        copy_reply = (self.allow_local_evidence and not image_metadata
                      and previous_reply.copy_request(self.engine, question))
        confirmed_read = (self.allow_local_evidence and not image_metadata
                          and confirmed_answer_read.accepts(
                              self.engine, question, store=self.store, sid=sid,
                              before=retry['user_message_id'] if retry else 2**63 - 1))
        if evidence is not None and image_metadata:
            raise ValueError('本機條件核對使用本輪文字，請先取消圖片選取。')
        if calculation is not None and image_metadata:
            raise ValueError('本機精確計算指令不能同時附圖；請先取消圖片選取。')
        if image_payloads and not callable(getattr(self.engine, 'answer_images', None)):
            raise ValueError('目前引擎不支援圖片，沒有送出問題或忽略附件。')
        answer_runs.recover(self.store, sid)
        historical_read = (self.allow_local_evidence and not image_metadata
                           and web_answer_read.accepts_offline(self.engine, question))
        repeated_confirmation = None
        if (self.allow_local_evidence and not confirmed_sources and not image_metadata and not tool_plan and not plan_only and not short_lookup and not current_message_only(question)
                and not any((copy_reply, confirmed_read, historical_read, tone_read, named_setting, setting_lookup, evidence, transcription, calculation, document_plan))):
            repeated_confirmation = confirmed_answer_read.matching_repeat(
                self.store, self.engine, sid, question, before=retry['user_message_id'] if retry else 2**63 - 1)
            confirmed_read = repeated_confirmation is not None
        local_copy = transcription is not None and transcription['schema'] in (
            'local_transcription_plan_v3', 'local_transcription_plan_v4')
        if lookup_only and not any((confirmed_read, historical_read, tone_read, named_setting, setting_lookup, short_lookup, calculation, document_plan,
                                    offline_source_lookup, offline_document_repair, local_work, local_copy)):
            raise ValueError('這則訊息的確認來源已變更，無法以 0 模型 tokens 回答。')
        if confirmed_sources:
            context = make_context(question, [], [])
            context.update(context_scope=confirmed_source_chat.SCOPE, engine_selection=self.engine.describe(),
                           documents={'catalog': [], 'excerpts': []})
            if spec := confirmed_source_chat.table_spec(question):
                context[confirmed_source_chat.TABLE_FIELD] = spec
                if retry and retry.get('error_code') in (
                    confirmed_source_chat.TABLE_ERROR, confirmed_table_values.Mismatch.code,
                    confirmed_table_quantities.Mismatch.code, confirmed_table_citations.Mismatch.code,
                    confirmed_document_table_values.Mismatch.code,
                ):
                    context[confirmed_source_chat.TABLE_RETRY] = True
            elif spec := confirmed_source_chat.quote_spec(question):
                context[confirmed_source_chat.QUOTE_FIELD] = spec
        elif copy_reply or confirmed_read or historical_read:
            context = make_context(question, [], [])
            mode = (web_answer_read.MODE if historical_read else
                    previous_reply.COPY_MODE if copy_reply else confirmed_answer_read.MODE)
            context.update(response_mode=mode, documents={'catalog': [], 'excerpts': []})
            if repeated_confirmation is not None:
                context[confirmed_answer_read.FIELD] = repeated_confirmation
        elif tone_read or named_setting or setting_lookup:
            context = make_context(question, [], [])
            tool = setting_followup if setting_lookup else named_setting_read if named_setting else profile_tone_read
            context.update(response_mode=tool.MODE, documents={'catalog': [], 'excerpts': []})
            if expected_setting_parent is not None:
                context[setting_followup.FIELD] = {'expected_parent': expected_setting_parent}
        elif evidence is not None:
            context = make_context(question, [], [])
            context.update(response_mode=chat_evidence.MODE, evidence=evidence,
                           documents={'catalog': [], 'excerpts': []})
        elif transcription is not None:
            context = make_context(question, [], [])
            context.update(response_mode=chat_transcription.MODE,transcription=transcription,
                           documents={'catalog':[],'excerpts':[]})
        elif calculation is not None:
            context = make_context(question, [], [])
            context.update(response_mode='local_calculation', calculation=calculation,
                           documents={'catalog':[], 'excerpts':[]})
        elif document_plan is not None:
            previous_plan = previous.get(document_calculation.FIELD) if retry else None
            document_plan = document_calculation.bind_live_request(document_plan, previous_plan)
            sources = document_calculation.snapshot(self.store, sid, document_plan)
            document_plan = document_calculation.bind_live_documents(document_plan, sources)
            if (document_plan['schema'] in document_calculation.VERSION_LOCKED_PLANS and isinstance(previous_plan, dict)
                    and previous_plan.get('schema') == document_plan['schema'] and previous_plan != document_plan):
                raise ValueError('重試所需的文件試算來源已變更，請重新確認引用行。')
            context = make_context(question, [], [])
            context.update(response_mode=document_calculation.MODE, document_calculation=document_plan, documents=sources)
        elif review:
            from . import project_history
            from scripts.learning.runtime import report_chat_stage
            report_chat_stage('chat_context')
            plan = {'request': question, 'history': project_history.capture(
                project_review.history_request(question), self.store.path.parent, cancel)}
            context = make_context(question, [], [])
            context.update(context_scope=project_review.SCOPE, engine_selection=self.engine.describe(),
                           documents={'catalog': [], 'excerpts': []}, **{project_review.FIELD: plan})
        elif plan_only is not None:
            context = make_context(question, [], [])
            context.update(context_scope=web_plan.SCOPE, engine_selection=self.engine.describe(),
                           documents={'catalog': [], 'excerpts': []})
        elif tool_plan is not None:
            context = make_context(question, [], [])
            context.update(context_scope=web_tool_task.SCOPE, engine_selection=self.engine.describe(),
                           documents={'catalog': [], 'excerpts': []}, **{web_tool_task.FIELD: tool_plan})
        elif game_proposal is not None:
            context = make_context(question, [], [])
            context.update(context_scope=game_tool.SCOPE, engine_selection=self.engine.describe(),
                           documents={'catalog': [], 'excerpts': []}, **{game_tool.FIELD: game_proposal})
        else:
            context = (previous_reply.prepare(self.engine, question)
                       if self.allow_local_evidence and self.allow_local_calculation and not image_metadata else None)
            if (retry and context is not None and context.get('context_scope') == previous_reply.TURN_SCOPE
                    and previous.get('context_scope') != previous_reply.TURN_SCOPE):
                context = None  # Keep the route of older attempts created before this scope was supported.
            if context is None:
                context = self.prepare_context(sid, question, exclude_message_id=retry['user_message_id'] if retry else None)
            if (self.allow_local_evidence and not image_metadata and is_iis_chat(context)
                    and web_answer_read.matches(question)):
                from .qwen27_engine import standalone_web_lookup
                historical_read = standalone_web_lookup(context)
                if historical_read:
                    context = make_context(question, [], [])
                    context.update(response_mode=web_answer_read.MODE, documents={'catalog': [], 'excerpts': []})
        if named_topics.deferred_choice(question) is not None:
            if image_metadata:
                raise ValueError('接續已確認的工作時請先取消圖片選取。')
            if not named_topics.is_bound(context.get(named_topics.FIELD)):
                raise ValueError(named_topics.CHOICE_UNAVAILABLE)
        if image_metadata:
            context.pop(work_delivery.HISTORY_KEY, None)
            context.pop(work_delivery.BATCH_LOOKUPS, None)
            context.pop('decision_sources', None)
            context.pop('本輪接續', None)
            context.pop(TONE_SCOPE, None)
            context.pop(scoped_handoff_reply.FIELD, None)
            if named_topics.is_bound(context.get(named_topics.FIELD)):
                context.pop(named_topics.FIELD)
            context['image_inputs'] = image_metadata
            context['image_input_guidance'] = GUIDANCE
        if scoped_chat and not image_metadata and not lookup_only:
            scoped_retry = retry and previous.get('context_scope') == web_permission_plan.SCOPE
            if not retry or scoped_retry:
                checked = {**context, 'answer_attempts': []} if scoped_retry else context
                permission_plan = web_permission_plan.prepare(checked)
                if scoped_retry and (permission_plan is None or previous.get(web_permission_plan.FIELD) != permission_plan):
                    raise ValueError(web_permission_plan.BINDING_ERROR)
                if permission_plan is not None:
                    context['context_scope'] = web_permission_plan.SCOPE
                    context[web_permission_plan.FIELD] = permission_plan
        if (scoped_chat and not image_metadata and not lookup_only and not context.get('context_scope')
                and not context.get('response_mode') and not context.get('documents', {}).get('catalog')
                and context.get('engine_selection', {}).get('precision') == 'Q8_0'
                and closing_evidence.request(question)):
            prior_scope = previous.get('context_scope') if retry else None
            if not retry or prior_scope == closing_evidence.SCOPE:
                with self.store.connect() as db:
                    plan = closing_evidence.capture(db, sid, question, retry['user_message_id'] if retry else 2**63 - 1)
                if retry and (plan is None or previous.get(closing_evidence.FIELD) != plan):
                    raise ValueError(closing_evidence.BINDING_ERROR)
                if plan is not None:
                    context.update(context_scope=closing_evidence.SCOPE, **{closing_evidence.FIELD: plan})
        local_work_answer = None
        if local_work:
            context['response_mode'] = work_delivery.LOCAL_MODE
            if local_work_parent is not None:
                context[work_delivery.LOCAL_PARENT] = local_work_parent
            context = self._add_conversation_sources(sid, context, retry['user_message_id'] if retry else None)
            local_work_answer = pending_choices.verified_output(context)
            if local_work_answer is None:
                raise ValueError('找不到可核對的具名交件來源。請在同一對話明確指定品項及各欄的核定狀態。')
        if retry:
            if context.get('context_scope') == previous_reply.LINES_SCOPE:
                if previous.get('context_scope') != previous_reply.LINES_SCOPE or previous_reply.LINES_FIELD not in previous:
                    raise ValueError('原回答沒有可核對的指定訊息行，請重新送出。')
                context[previous_reply.LINES_FIELD] = previous[previous_reply.LINES_FIELD]
            if context.get('context_scope') == previous_reply.TURN_SCOPE:
                if previous.get('context_scope') != previous_reply.TURN_SCOPE or previous_reply.TURN_FIELD not in previous:
                    raise ValueError('原回答沒有可核對的上一輪問答，請重新送出。')
                context[previous_reply.TURN_FIELD] = previous[previous_reply.TURN_FIELD]
            selection = previous.get('autonomous_goals', {}).get('reference', {}).get('selection')
            if selection and selection != context.get('autonomous_goals', {}).get('reference', {}).get('selection'):
                raise ValueError('重試所需的候選工作已變更，請重新查詢。')
            previous_work = previous.get('autonomous_goals', {})
            current_work = context.get('autonomous_goals', {})
            if 'issued_text_revision' in previous_work and previous_work['issued_text_revision'] != current_work.get('issued_text_revision'):
                raise ValueError('重試所指的交付原稿已變更，請重新指定。')
            for key in ('issued_transfer', 'issued_table'):
                if not (old := previous_work.get(key)):
                    continue
                fresh = current_work.get(key, {})
                if any(old.get(k) != fresh.get(k) for k in ('goal_id', 'delivery_step_id', 'name', 'sha256', 'previous_answer_id')):
                    raise ValueError('重試所指的交付單據已變更，請重新指定。')
            old_comparison = previous_work.get('delivery_comparison', {})
            new_comparison = current_work.get('delivery_comparison', {})
            if old_comparison.get('selection') and old_comparison['selection'] != new_comparison.get('selection'):
                raise ValueError('重試所需的候選工作已變更，請重新查詢。')
            old_files = old_comparison.get('files', [])
            new_files = new_comparison.get('files', [])
            for i, file in enumerate(old_files):
                if ('work' in file and file.get('goal_id') and
                        (i >= len(new_files) or new_files[i].get('goal_id') != file['goal_id'])):
                    raise ValueError('重試所需的交付來源工作已變更，請重新指定工作。')
                if (file.get('requested_stem') and file.get('sha256')
                        and new_files[i].get('name') != file['name']):
                    raise ValueError('重試所需的交付檔案已變更，請重新指定檔名。')
            if previous_work.get('delivery_choice') and previous_work['delivery_choice'] != current_work.get('delivery_choice'):
                raise ValueError('重試所需的交付檔或資料列選擇已變更，請重新查詢。')
            scope_selection = previous_work.get('saved_field', {}).get('scope_selection')
            if scope_selection and scope_selection != current_work.get('saved_field', {}).get('scope_selection'):
                raise ValueError('重試所需的欄位範圍已變更，請重新查詢。')
            if previous_work.get('comparison_selection') and previous_work['comparison_selection'] != current_work.get('comparison_selection'):
                raise ValueError('重試所需的比較範圍已變更，請重新查詢。')
            context['retry_of'] = {'run_id': retry['id'], 'previous_status': retry['status'], 'uses_current_references': True}
        local_only_answer = None
        if short_lookup:
            local_only_answer = quick_web_reply(context)
            if local_only_answer is None:
                raise ValueError('這則訊息涉及前文或對話設定，無法以 0 模型 tokens 回答。')
        run_id = uuid.uuid4().hex
        with answer_runs.lease(self.store, run_id):
            uid = answer_runs.begin(self.store, sid, run_id, question, context, retry, draft=draft,
                                    confirmed_source_parent=confirmed_source_parent,
                                    require_document_prose=offline_source_lookup and not offline_document_repair,
                                    require_local_document=offline_document_repair, repair_upload=repair_upload)
            try:
                delivery = None
                verified_choice = None
                origin = 'local_tool'
                next_handoff_field = scoped_handoff_reply.next_question(context)
                named_clarification = named_topics.clarification(context)
                form_choice = context.get(form_choices.FIELD)
                if form_choice is not None:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    answer = form_choices.output(form_choice)
                elif local_work_answer is not None:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    verified_choice = local_work_answer
                    answer, _ = verified_choice
                elif next_handoff_field is not None:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    answer = next_handoff_field
                elif named_clarification is not None:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    answer = named_clarification
                elif confirmed_sources:
                    if local_document := confirmed_source_chat.local_document_answer(context):
                        from scripts.learning.runtime import report_chat_stage
                        report_chat_stage('chat_finalizing')
                        answer = local_document
                    elif confirmed_source_chat.is_named_quote(context):
                        from scripts.learning.runtime import report_chat_stage
                        report_chat_stage('chat_finalizing')
                        answer, _ = confirmed_source_chat.named_quote_answer(context)
                    elif prose := context.get(confirmed_source_chat.PROSE_FIELD):
                        from scripts.learning.runtime import report_chat_stage
                        report_chat_stage('chat_finalizing')
                        answer = confirmed_source_chat.prose_output(prose)
                    else:
                        from scripts.learning.runtime import require_web_model
                        require_web_model('chat')
                        answer = self.engine.answer_raw(render_prompt(context), cancel)
                        origin = 'model'
                        from . import transfer_handoff

                        if confirmed_source_chat.REPAIR_HANDOFF in context:
                            from .response_delivery import make_receipt

                            delivered = confirmed_source_chat.repair_handoff_output(context, answer)
                            delivery = make_receipt(answer, delivered, method=confirmed_source_chat.REPAIR_METHOD)
                            answer = delivered
                        else:
                            transferred = (answer if transfer_handoff.current_only(context)
                                           else confirmed_source_chat.transfer_answer(context, answer))
                            if transferred != answer:
                                from .response_delivery import make_receipt
                                delivery = make_receipt(answer, transferred, method=confirmed_source_chat.TRANSFER_METHOD)
                                answer = transferred
                elif copy_reply:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    plan = context[previous_reply.COPY_FIELD]
                    answer = previous_reply.copy_text(plan)
                    context[previous_reply.COPY_FIELD] = {'plan': plan}
                elif confirmed_read:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    plan = context[confirmed_answer_read.FIELD]
                    answer = confirmed_answer_read.output(plan)
                    context[confirmed_answer_read.FIELD] = {'plan': plan}
                elif tone_read or named_setting or setting_lookup:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    answer, receipt = tool.evaluate(context[tool.FIELD])
                    context[tool.FIELD] = receipt
                elif historical_read:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    answer, receipt = web_answer_read.evaluate(context[web_answer_read.FIELD])
                    context[web_answer_read.FIELD] = receipt
                elif evidence is not None:
                    try:
                        answer, receipt = chat_evidence.evaluate(evidence, cancel)
                    except ValueError as exc:
                        raise EngineError('本機條件核對未完成：' + str(exc), 'evidence_invalid') from None
                    context['evidence'] = receipt
                elif transcription is not None:
                    try:
                        answer,receipt = chat_transcription.evaluate(transcription,cancel)
                        chat_transcription.validate(receipt,answer,question)
                    except ValueError as exc:
                        raise EngineError('本機逐字轉錄未完成：'+str(exc),'transcription_invalid') from None
                    context['transcription'] = receipt
                elif calculation is not None:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    try:
                        answer, receipt = chat_calculation.evaluate(calculation, cancel)
                    except ValueError as exc:
                        raise EngineError('本機精確計算未完成：' + str(exc), 'calculation_invalid') from None
                    context['calculation'] = receipt
                elif document_plan is not None:
                    from scripts.learning.runtime import report_chat_stage
                    report_chat_stage('chat_finalizing')
                    try:
                        if (document_plan['schema'] in document_calculation.VERSION_LOCKED_PLANS
                                and document_calculation.snapshot(self.store, sid, document_plan) != sources):
                            raise ValueError('提交前文件試算來源已變更，請重新確認引用行。')
                        if document_plan['schema'] in document_calculation.ORIGINAL_RECEIPTS:
                            origin = document_calculation.capture_original(self.store, sid, question, uid)
                            if document_calculation.bind_live_documents(origin, sources) != document_plan:
                                raise ValueError('提交前文件試算回答已變更，請重新確認。')
                        if (document_plan['schema'] == document_calculation.SCENARIO_REVISION_PLAN
                                and document_calculation.capture_scenario_revision(self.store, sid, question, uid) != document_plan):
                            raise ValueError('提交前要接續的文件試算回答已變更，請重新確認。')
                        if (document_plan['schema'] in document_calculation.FORMAL_PLANS
                                and document_calculation.capture_mixed_trial(self.store, sid, question, uid) != document_plan):
                            raise ValueError('提交前要沿用的文件計算已變更，請重新確認。')
                        if (document_plan['schema'] == document_calculation.COMPARISON_PLAN
                                and document_calculation.capture_comparison(self.store, sid, question, uid) != document_plan):
                            raise ValueError('提交前要比較的文件試算回答已變更，請重新確認。')
                        if (document_plan['schema'] == document_calculation.SCENARIO_SEARCH_PLAN
                                and document_calculation.capture_scenario_search(self.store, sid, question, uid, cancel) != document_plan):
                            raise ValueError('提交前要查找的文件試算已變更，請重新查詢。')
                        if (document_plan['schema'] == document_calculation.SCENARIO_SELECTION_PLAN
                                and document_calculation.capture_scenario_selection(self.store, sid, question, uid, required=True)
                                != document_plan):
                            raise ValueError('提交前文件試算清單已變更，請重新查詢。')
                        answer, receipt = document_calculation.evaluate(document_plan, cancel)
                    except ValueError as exc:
                        raise EngineError('本機文件計算未完成：' + str(exc), 'document_calculation_invalid') from None
                    context[document_calculation.FIELD] = receipt
                elif plan_only is not None:
                    from scripts.learning.runtime import require_web_model
                    require_web_model('chat')
                    answer = self.engine.answer_raw(render_prompt(context), cancel)
                    origin = 'model'
                elif tool_plan is not None:
                    from .response_delivery import make_receipt
                    from scripts.learning.runtime import require_web_model
                    require_web_model('chat')
                    raw = self.engine.answer_raw(render_prompt(context), cancel)
                    answer, context[web_tool_task.EVIDENCE] = web_tool_task.execute(
                        tool_plan, raw, self.store.path.parent, cancel
                    )
                    delivery = make_receipt(raw, answer, method=web_tool_task.METHOD)
                    origin = 'model'
                else:
                    from . import issued_text
                    confirmation = None
                    quick_reply = None
                    if self.allow_local_calculation and not image_payloads:
                        try:
                            confirmation = issued_text.bilingual_confirmation(self.store, sid, question, uid, context)
                        except ValueError as exc:
                            raise EngineError(str(exc), 'issued_text_source_changed') from None
                        if confirmation is None and self.allow_local_evidence and is_iis_chat(context):
                            from .qwen27_engine import WEB_QUICK_REPLY, quick_web_reply
                            quick_reply = local_only_answer or quick_web_reply(context)
                    if confirmation is not None:
                        answer = confirmation
                    elif quick_reply is not None:
                        from scripts.learning.runtime import report_chat_stage
                        answer = quick_reply
                        context['response_mode'] = WEB_QUICK_REPLY
                        report_chat_stage('chat_finalizing')
                    elif (self.allow_local_calculation and not image_payloads
                            and callable(getattr(self.engine, 'answer_with_delivery', None))):
                        answer, delivery = self.engine.answer_with_delivery(render_prompt(context), cancel)
                        if context.get('context_scope') == closing_evidence.SCOPE and delivery is not None:
                            context[closing_evidence.SELECTION] = closing_evidence.selections(
                                context[closing_evidence.FIELD], delivery['raw_answer'])
                        origin = 'model'
                        verified_choice = pending_choices.verified_output(context)
                        if verified_choice is not None:
                            from .response_delivery import make_receipt
                            raw = delivery['raw_answer'] if delivery else answer
                            answer, method = verified_choice
                            delivery = make_receipt(raw, answer, method=method)
                    else:
                        answer = (self.engine.answer_images(render_prompt(context), image_payloads, cancel) if image_payloads
                                  else self.engine.answer(render_prompt(context), cancel))
                        origin = 'model'
                if cancel and cancel.is_set():
                    raise EngineError('已停止這次回答。', 'cancelled')
                if (origin == 'model' and not image_payloads
                        and (delivery is None or delivery['method'] == 'daily_format_v1')):
                    raw = delivery['raw_answer'] if delivery else answer
                    if current_handoff_context.CHECK_FIELD in context:
                        from .response_delivery import make_receipt
                        answer = current_handoff_context.reconcile(context, raw)
                        delivery = make_receipt(raw, answer, method=current_handoff_context.METHOD)
                    elif handoff := scoped_handoff_reply.format_delivery(context, raw):
                        from .response_delivery import make_receipt
                        answer, method = handoff
                        delivery = make_receipt(raw, answer, method=method)
                    elif clarified := historical_handoff_context.clarify_delivery(context, raw):
                        from .response_delivery import make_receipt
                        answer = clarified
                        delivery = make_receipt(raw, answer, method=historical_handoff_context.METHOD)
                from .prompt_scope import transcription_focus
                # A citation-looking fragment in an explicit literal is data,
                # not a claim of support from an imported document.
                literal = (form_choice is not None or copy_reply or confirmed_read or transcription is not None or next_handoff_field is not None
                           or named_clarification is not None or named_setting or setting_lookup
                           or verified_choice is not None or transcription_focus(context) or review
                           or game_proposal is not None or tool_plan is not None or current_handoff_context.CHECK_FIELD in context
                           or context.get('context_scope') == closing_evidence.SCOPE)
                if confirmed_sources:
                    try:
                        checks = confirmed_source_chat.reply_citations(context, answer)
                    except confirmed_source_chat.QuoteMismatch as exc:
                        raise EngineError(str(exc), exc.code) from None
                else:
                    checks = [] if evidence is not None or literal else check_citations(answer, context['documents']['excerpts'])
                if any(not check['range_valid'] for check in checks):
                    if confirmed_sources:
                        raise EngineError('回答引用了本輪指定範圍以外的文件行，沒有另存答案。', 'confirmed_source_citation')
                    answer += '\n\n來源檢查：有引用無法對照本次文件片段，請勿將該引用視為已驗證。'
                if confirmed_sources:
                    try:
                        confirmed_source_chat.validate_table(context, answer)
                    except ValueError as exc:
                        raise EngineError(str(exc), getattr(exc, 'code', confirmed_source_chat.TABLE_ERROR)) from None
                save_origin = (copy_reply or confirmed_read or tone_read or named_setting or setting_lookup or historical_read or is_iis_chat(context)
                               or named_clarification is not None
                               or scoped_handoff_reply.FIELD in context
                               or (delivery and delivery['method'] in scoped_handoff_reply.DELIVERY_METHODS))
                completion = {'origin': origin} if save_origin else {}
                if completion:
                    from scripts.learning.runtime import chat_timing, chat_token_usage
                    completion['timing'] = chat_timing()
                    if origin == 'model':
                        completion['usage'] = chat_token_usage()
                if origin == 'model':
                    completion['check_scoped_feedback'] = True
                    completion['model_source_check'] = getattr(self.engine, 'model_source_check', None)
                if delivery is not None:
                    completion['delivery'] = delivery
                mid = answer_runs.finish(self.store, run_id, answer, context, checks, **completion)
            except Exception as exc:
                failure = {}
                if is_iis_chat(context):
                    from scripts.learning.runtime import chat_timing
                    failure['timing'] = chat_timing()
                answer_runs.fail(self.store, run_id, getattr(exc, 'code', 'unexpected_error'),
                                 process_diagnostic=getattr(exc, 'process_diagnostic', None), **failure)
                raise
        return {"id": mid, "content": answer, "memory_ids": [m["id"] for m in context["memories"]],
                "excerpt_ids": [row["message_id"] for row in context["earlier_user_excerpts"]],
                "document_count": len(context["documents"]["catalog"]), "citation_checks": checks,
                'run_id': run_id, 'user_message_id': uid,
                **({'response_mode':'local_calculation', 'calculation':receipt} if calculation is not None else {}),
                **({'response_mode': document_calculation.MODE, document_calculation.FIELD: receipt} if document_plan is not None else {}),
                **({'response_mode':chat_transcription.MODE, 'transcription':receipt} if transcription is not None else {}),
                **({'response_mode': chat_evidence.MODE, 'evidence': receipt} if evidence is not None else {}),
                **({'response_mode': profile_tone_read.MODE, profile_tone_read.FIELD: receipt} if tone_read else {}),
                **({'response_mode': web_answer_read.MODE, web_answer_read.FIELD: receipt} if historical_read else {}),
                **({'image_count': len(image_metadata)} if image_metadata else {})}
