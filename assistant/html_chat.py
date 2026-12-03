"""F-drive HTML desktop client for the existing local assistant and 27B runner."""
import argparse
import base64
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Lock, RLock, Thread
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
import uuid

from . import answer_runs, chat_drafts, chat_history, learning_batches, learning_draft, learning_queue, local_models, qwen27_learning
from .engine import EngineError, MAX_QUESTION_CHARS, ROOT
from . import document_handoff, document_handoff_choice
from . import work_delivery
from . import batch_choice_read
from . import confirmed_delivery_versions
from . import approval_ledger, approval_replenishment, numbered_handoff, permission_revision, resource_planning
from . import scoped_handoff_reply, scoped_handoff_table, scoped_named_topics
from . import current_handoff_context, current_handoff_reply, paired_handoff_export
from . import current_chat_field, schedule_add, schedule_confirmation, schedule_intent, schedule_lookup, schedule_updates, schedule_versions
from . import current_line_delivery, personal_format_delivery
from . import chat_calculation, closing_evidence, companion_profile, literal_request_v3, confirmed_answer_read, confirmed_field_reference, confirmed_json_delivery, confirmed_source_chat, document_calculation, document_chat_compare, document_line_copy, document_lines, document_table, mixed_trial, previous_reply, web_answer_read
from . import literal_request_v4
from . import named_setting_read, profile_tone_read, project_history, project_review, project_source, setting_followup, web_ability_review, web_capabilities, web_exact_tools, web_game, web_learning_status, web_tool_continue, web_tool_task
from . import chat_message_compare, github_change, github_change_diff, github_followup, github_public, github_review, github_source, project_sync, web_game_choice, web_game_export, web_game_revision
from .companion_profile import tone_summary
from .documents import MAX_FILE_BYTES
from .goal_guidance import StaleGuidance
from .goal_replies import StaleReply
from .local_engine import LocalEngine
from .local_models import read_json
from .owned_process import windows_process
from .previous_reply import COPY_MODE as PREVIOUS_ANSWER_COPY_MODE
from .qwen27_engine import (ALIAS, CONTEXT, Q8_ALIAS, Q8_CONTEXT, REPLY_TOKENS, WEB_QUICK_REPLY,
                            Qwen27Engine, engine_description, possible_short_web_reply, q8_assets_ready)
from .store import Store
from .web_answer_read import MODE as WEB_ANSWER_READ_MODE
from scripts.daily_delivery import WebChatEngine
from scripts.daily_expenses import DailyAssistant
from scripts.learning.runtime import (CHAT_INPUT_BUDGET_STAGES, LOCAL_LOOKUP, ModelPowerRequired, WebModelTask,
                                      report_chat_stage, require_web_model)


STATIC = Path(__file__).parent / 'web_chat'
FILES = {'/': ('index.html', 'text/html'), '/chat.js': ('chat.js', 'text/javascript'),
         '/chat.css': ('chat.css', 'text/css')}
MAX_BODY = 128 * 1024
MAX_DRAFT_BODY = 6 * chat_drafts.MAX_CHARS + 256
MAX_ENCODED_DOCUMENT = 4 * ((MAX_FILE_BYTES + 2) // 3)
MAX_DOCUMENT_IMPORT_BODY = MAX_ENCODED_DOCUMENT + 4096
HISTORY_PAGE_SIZE = 100
_NO_POWER_EXPECTATION = object()
NON_MODEL_REPLIES = {'local_memory', 'local_calculation', 'local_document_calculation', 'local_transcription',
                     'local_evidence', approval_ledger.MODE, profile_tone_read.MODE, named_setting_read.MODE, setting_followup.MODE, WEB_ANSWER_READ_MODE, PREVIOUS_ANSWER_COPY_MODE,
                     previous_reply.NUMBERED_COPY_MODE, chat_message_compare.MODE, document_handoff_choice.MODE, batch_choice_read.MODE,
                     confirmed_answer_read.MODE, confirmed_json_delivery.MODE, document_line_copy.MODE, document_chat_compare.MODE,
                     project_history.MODE, project_source.MODE, github_public.MODE, github_source.MODE, project_sync.MODE,
                     github_review.MODE, github_change.MODE, github_change_diff.MODE, github_followup.MODE,
                     web_capabilities.MODE, web_exact_tools.MODE, web_learning_status.MODE, web_ability_review.MODE, *web_tool_continue.FIELDS,
                     web_game.MODE, web_game_revision.MODE}
MODEL_4B = 'qwen3-4b-bf16'
MODEL_OPTIONS = {
    ALIAS: {'label': 'Qwen3.8-27B BF16', 'context_tokens': CONTEXT,
            'input_tokens': CONTEXT - REPLY_TOKENS - 4, 'output_tokens': REPLY_TOKENS},
    Q8_ALIAS: {'label': 'Qwen3.8-27B Q8_0', 'context_tokens': Q8_CONTEXT,
               'input_tokens': Q8_CONTEXT - REPLY_TOKENS - 4, 'output_tokens': REPLY_TOKENS},
    MODEL_4B: {'label': 'Qwen3-4B BF16', 'context_tokens': None,
               'input_tokens': local_models.MAX_INPUT_TOKENS, 'output_tokens': local_models.MAX_OUTPUT_TOKENS},
}


class CorrectionConflict(ValueError):
    pass


def learning_batch_request(body):
    if set(body) - {'second_holdout', 'retention', 'reuse_baseline', 'reuse_controls', 'continue_from'} != {'selection', 'holdout'}:
        raise ValueError('請選擇已確認的更正並提供完整的驗收問答。')
    return body


def saved_answer_context(payload):
    try:
        context = json.loads(payload) if payload else {}
    except (ValueError, RecursionError):
        return {}
    return context if isinstance(context, dict) else {}


def is_local_reply(context):
    mode = context.get('response_mode')
    return context.get(answer_runs.ORIGIN_FIELD) == 'local_tool' or (isinstance(mode, str) and mode in NON_MODEL_REPLIES)


def is_local_chat_lookup(question, *, store=None, sid=None, before=2**63 - 1):
    return isinstance(question, str) and bool(confirmed_answer_read.lookup_question(question.strip())
                                              or confirmed_answer_read.independent_lookup(question.strip())
                                              or current_chat_field.accepts_followup(store, sid, question.strip(), before)
                                              or current_line_delivery.accepts(store, sid, question.strip(), before)
                                              or schedule_updates.matches(question.strip())
                                              or schedule_confirmation.parse(question.strip())
                                              or schedule_versions.parse(question.strip())
                                              or schedule_lookup.accepts(store, sid, question.strip(), before)
                                              or schedule_intent.accepts(store, sid, question.strip(), before)
                                              or schedule_add.parse(question.strip())
                                              or confirmed_json_delivery.request(question.strip()) is not None
                                              or work_delivery.matches_json_request(question)
                                              or web_answer_read.matches(question)
                                              or web_answer_read.pinned_request(question)
                                              or profile_tone_read.matches(question.strip())
                                              or named_setting_read.matches(question.strip())
                                              or setting_followup.accepts(store, sid, question.strip(), before)
                                              or literal_request_v3.parse(question)
                                              or literal_request_v4.parse(question)
                                              or batch_choice_read.lookup(question.strip())
                                              or previous_reply.numbered_copy_matches(question, store=store, sid=sid, before=before)
                                              or chat_message_compare.matches(question, store=store, sid=sid, before=before)
                                              or approval_ledger.matches(question.strip())
                                              or document_line_copy.parse(question)
                                              or document_chat_compare.matches(question)
                                              or chat_calculation.parse_request(question)
                                              or document_calculation.matches_offline_request(question)
                                              or document_calculation.accepts_pending_quantity(store, sid, question, before)
                                              or project_history.requested_count(question)
                                              or github_public.requested_count(question)
                                              or github_review.requested_listing(question)
                                              or github_source.requested_source(question)
                                              or github_followup.request(question)
                                              or github_change.request(question)
                                              or github_change_diff.request(question)
                                              or project_sync.matches(question)
                                              or project_source.requested_source(question)
                                              or web_capabilities.requested_topic(question) or web_learning_status.matches(question)
                                              or web_ability_review.references(question) is not None
                                              or web_capabilities.accepts_cost_followup(store, sid, question, before)
                                              or web_exact_tools.plan(question)
                                              or web_game.plan(question)
                                              or web_game_revision.parse(question))


def correction_question(context):
    if not context.get('image_inputs') and not is_local_reply(context):
        question = context.get('current_request')
        if isinstance(question, str) and question.strip():
            return question
    return None


def model_reference(selection):
    if not isinstance(selection, dict) or selection.get('runs_on_this_computer') is not True:
        return None
    model = selection.get('model')
    tuning = None
    details = []
    if model == 'Qwen3.8-27B' and selection.get('precision') == 'BF16':
        option = ALIAS
        if selection.get('confirmed_batch') is True:
            batch = selection.get('adapter_batch')
            tuning = 'LoRA 版本未記錄'
            if isinstance(batch, str) and re.fullmatch(r'[0-9a-f]{32}', batch):
                tuning = 'LoRA ' + batch[:8]
                details.append('LoRA 批次 ' + batch)
        elif selection.get('confirmed_batch') is False:
            tuning = '底座'
    elif model == 'Qwen3.8-27B' and selection.get('precision') == 'Q8_0':
        option = Q8_ALIAS
    elif model == 'Qwen/Qwen3-4B' and selection.get('kind') == 'local_qwen':
        option = MODEL_4B
        version = selection.get('parameter_version')
        if version == 'unadapted_base':
            tuning = '底座'
        elif isinstance(version, str) and re.fullmatch('[a-z0-9_-]{1,64}', version):
            tuning = version
    else:
        return None
    revision = selection.get('revision')
    if isinstance(revision, str) and re.fullmatch(r'[0-9a-f]{40}', revision):
        version_label = 'GGUF 版本' if selection.get('precision') == 'Q8_0' else '底座版本'
        details.append(version_label + ' ' + revision)
    suffix = ' · ' + tuning if tuning else ''
    return option, MODEL_OPTIONS[option]['label'] + suffix, '\n'.join(details)


def answer_source(context, *, message_id=None):
    if isinstance(context, dict) and context.get('context_scope') == confirmed_source_chat.SCOPE:
        plan = context.get(confirmed_source_chat.FIELD)
        if isinstance(plan, dict) and plan.get('missing') and type(message_id) is int:
            detail = (f'補件指令格式　接續文件核對 #{message_id}，補 [D缺件編號:L行號] 為 [D新文件編號:L行號]。'
                      '\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens')
            return {'label': '指定原文待補', 'detail': detail}
    from . import named_topics, pending_choices

    topic = context.get(named_topics.FIELD)
    if is_local_reply(context):
        if named_topics.clarification(context):
            zero = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            if named_topics.is_natural(topic) and type(message_id) is int:
                choices = topic[named_topics.NATURAL]['matches']
                example = f'「{choices[0]["title"]}」'
                if len({row['title'] for row in choices}) != len(choices) or len(choices) == 1:
                    example = f'訊息 #{choices[0]["message_id"]}'
                return {'label': f'工作確認 #{message_id}',
                        'detail': f'{zero}\n切換話題後可輸入「接續訊息 #{message_id}，選{example}」。'}
            return {'label': '工作狀態核對', 'detail': zero}
        if context.get('response_mode') == permission_revision.MODE:
            return {'label': '本機許可更新', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == numbered_handoff.MODE:
            plan = context[numbered_handoff.FIELD]['plan']
            source = plan['source']
            return {'label': '本機交接核對', 'detail': (
                f'原單 · 訊息 #{source["original"]}\n適用確認 · 訊息 #{source["decision"]}\n'
                '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens')}
        if context.get('response_mode') == resource_planning.MODE:
            details = ['本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens']
            plan = context[resource_planning.FIELD]['plan']
            if plan['schema'] == resource_planning.CHOICE_SCHEMA:
                return {'label': '確認要接續的方案', 'detail': details[0]}
            details.append(f'方案起點 · 訊息 #{plan["root"]}')
            if plan['parent'] is not None:
                details.append(f'接續答覆 · 訊息 #{plan["parent"]}')
            if message_id is not None:
                prefix = f'接續方案 #{message_id}，'
                if pending := resource_planning.pending(message_id, context):
                    details.append(f'換題後可輸入 {prefix}可以用「{pending["resource"]}」。缺少時改答「沒有」。')
                else:
                    details.append(f'換題後可用「{prefix}更新方案資源：」並填寫更正內容。')
            return {'label': '本機方案核對', 'detail': '\n'.join(details)}
        if context.get(scoped_handoff_table.FIELD) is True:
            if choice := context.get(scoped_handoff_table.RESUME_CHOICES):
                if choice.get('amendment') and choice['matches']:
                    return {'label': '選擇交接批次', 'detail': '已保存這筆更正，等你選定交接後套用。'}
                return {'label': '查找待確認交接', 'detail': '已核對本對話的交接答覆與版本。'}
            lines = ['本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens']
            label = '本機交接'
            finalized = scoped_handoff_table.pending_target(context) is None
            if update := context.get(scoped_handoff_table.UPDATE):
                lines.append(f'交接起點 #{update["opening"]} · 承接答覆 #{update["parent"]}')
                if update.get('resumed'):
                    lines.append('已接回待確認欄位與當時的交接來源。')
                if source := update.get('amendment_source'):
                    lines.append(f'原更正 · 訊息 #{source}')
                if parent := update.get('revision_of'):
                    lines.append(f'修訂來源 · 交付 #{parent}')
                    if finalized:
                        label = '修訂交接'
                changes = update.get('changes', [update['change']] if 'change' in update else [])
                if update.get('format_revision'):
                    layout = '單行 JSON' if update['format'] == 'json' else '原分隔列'
                    if 'bundle' in update:
                        lines.append(f'已記下交付格式 · {layout}')
                    else:
                        detail = ' · 資料與來源沿用前版交付' if not changes else ''
                        lines.append(f'格式改為{layout}{detail}')
                if 'bundle' in update:
                    lines.append('補答與更正等候確認，已核定的表格資料照舊。')
                else:
                    actions = {'amend': '已更正', 'withdraw': '已撤回', 'reply': '已補上'}
                    lines.extend(f'{actions[change["action"]]}「{change["title"]}」的「{change["field"]}」'
                                 for change in changes)
            else:
                continuation = context.get(scoped_handoff_reply.FIELD)
                scope = continuation['scope'] if continuation else context[scoped_named_topics.FIELD]
                lines.extend(f'「{topic["title"]}」 · ' + '、'.join(f'訊息 #{row["message_id"]}' for row in topic['sources'])
                             for topic in scope['topics'])
                if continuation:
                    lines.append(f'承接答覆 #{continuation["parent"]["answer_id"]} · 已補「{continuation["target"]["field"]}」')
            if finalized and type(message_id) is int:
                lines.append(f'交付 #{message_id} · 更正格式為 更正交接 #{message_id}：「工作名稱」的「欄位」改為「新值」。')
                lines.append(f'只改輸出格式可用 更正交接 #{message_id}：只改成單行 JSON。')
            elif type(message_id) is int and scoped_handoff_table.can_amend_pending(context):
                lines.append(f'待確認交接 #{message_id} · 也可用 更正交接 #{message_id}：「工作名稱」的「欄位」改為「新值」。')
            return {'label': label, 'detail': '\n'.join(lines),
                    'scoped_handoff_csv': scoped_handoff_table.csv_availability(context)}
        if scoped_handoff_reply.next_question(context):
            continuation = context[scoped_handoff_reply.FIELD]
            target = continuation['target']
            return {'label': '交件補答', 'detail': (
                '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens\n'
                f'承接答覆 #{continuation["parent"]["answer_id"]} · 已補「{target["title"]}」的「{target["field"]}」')}
        if context.get('response_mode') == batch_choice_read.MODE:
            plan = context[batch_choice_read.FIELD]['plan']
            return {'label': '本機批次查閱', 'detail': batch_choice_read.source_detail(plan, message_id=message_id)}
        if context.get('response_mode') == document_handoff_choice.MODE:
            plan = context[document_handoff_choice.FIELD]['plan']
            labels = dict(plan['fields'])
            detail = ['本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens', f'原交件回答 #{plan["root"]}']
            detail.append(f'可輸入「接續附檔交件 #{plan["root"]}，選用單號 …」')
            if plan.get('withdrawal_questions'):
                detail.append('可回覆「確認撤回紀錄 [撤回文件編號] 單號 [單號] 指向 [原件編號]。」')
            if confirmation := plan.get('confirmation'):
                detail.append(f'已確認撤回紀錄 [D{confirmation["note"]}] 指向 [D{confirmation["target"]}] · {confirmation["code"]}')
            verified_keys = {row['key'] for row in plan['accepted']} - set(plan['uncertain'])
            supplement_schemas = (document_handoff_choice.SCOPED_SCHEMA, *document_handoff_choice.SUPPLEMENT_SCHEMAS)
            if plan['schema'] in supplement_schemas and labels.keys() - verified_keys and not plan.get('pending_supplement'):
                detail.append('已匯入缺欄的原單時，可回覆「欄位名稱」採用補件 [D5:L2]。')
            for record in plan.get('supplements', ()):
                if record.get('source_label') and record['row'] in plan['accepted']:
                    detail.append(f'{labels[record["row"]["key"]]} · 補件欄名「{record["source_label"]}」')
            detail.extend(f'{labels[p["key"]]} · [D{p["document"]}:L{p["line"]}] · {p["code"]}'
                          for p in plan['accepted'])
            return {'label': '本機附檔續交', 'detail': '\n'.join(detail)}
        calculation = context.get('calculation')
        if (context.get('response_mode') == 'local_calculation' and isinstance(calculation, dict)
                and calculation.get('schema') == 'chat_calculation_v1' and calculation.get('status') == 'complete'):
            return {'label': '本機精確計算', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == document_calculation.MODE:
            receipt = context.get(document_calculation.FIELD)
            projection = isinstance(receipt, dict) and receipt.get('schema') == document_table.PROJECTION_RECEIPT
            label = '本機文件整理' if projection else '本機文件計算'
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            if type(message_id) is int and isinstance(receipt, dict) and receipt.get('schema') == document_calculation.SCENARIO_RECEIPT:
                detail += f'\n可輸入「接續文件試算 #{message_id}，試算值改為 數值 單位。」'
                detail += f'\n亦可輸入「沿用文件試算 #{message_id}，核對正式更正與一次試算。」後另起一行填寫原話。'
            if (type(message_id) is int and isinstance(receipt, dict)
                    and (receipt.get('schema') == mixed_trial.RECEIPT
                         or (receipt.get('schema') in document_calculation.FORMAL_FOLLOWUP_RECEIPTS and 'formal_values' in receipt))):
                detail += f'\n正式結果 #{message_id}'
                base = receipt['plan']['base']
                pending = [index for index, value in enumerate(receipt.get('formal_values', ())) if value is None]
                field = mixed_trial.operand_name(base, pending[0] if pending else 0)
                if pending:
                    detail += f'\n可輸入「沿用正式結果 #{message_id}，正式確認{field}為 數值 單位。」'
                    if len(pending) == 1:
                        detail += '\n若這是上一則答覆，可直接回「待補的那欄填上 數值 單位。」'
                else:
                    detail += f'\n可輸入「沿用正式結果 #{message_id}，若{field}改為 數值 單位，只做一次試算。」'
                if receipt.get('trial_result'):
                    detail += f'\n可輸入「只查正式結果 #{message_id} 當時的一次試算。」'
            return {'label': label, 'detail': detail}
        if context.get('response_mode') == previous_reply.NUMBERED_COPY_MODE:
            return {'label': '本機訊息逐字查閱', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == chat_message_compare.MODE:
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            if message_id is not None:
                detail += f'\n比較回答 #{message_id}'
            receipt = context.get(chat_message_compare.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            from . import historical_handoff_selection
            if isinstance(plan, dict) and plan.get('schema') in historical_handoff_selection.SCHEMAS:
                if chosen := plan.get('chosen'):
                    detail += ''.join(f'\n{choice} · 採用的舊回覆訊息 #{source["message_id"]}'
                                      for choice, source in chosen.items())
                elif source := plan.get('source'):
                    detail += f'\n採用的舊回覆訊息 #{source["message_id"]}'
                if current := plan.get('current'):
                    if current.get('source') is not None:
                        current_label = {'found': '現行定案來源', 'withdrawn': '撤回來源'}.get(
                            current['state'], '現行欄位紀錄')
                        detail += f'\n{current_label}訊息 #{current["source"]}'
                return {'label': '本機舊交付接續', 'detail': detail}
            label = ('本機舊交付比較' if isinstance(plan, dict) and plan.get('schema') in chat_message_compare.HISTORICAL_SCHEMAS
                     else '本機訊息逐行比較')
            return {'label': label, 'detail': detail}
        if context.get('response_mode') == project_history.MODE:
            return {'label': '本機 Git 查閱', 'detail': '來源 · 本機專案的 Git 主線\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == project_source.MODE:
            return {'label': '本機 Git 原文', 'detail': '來源 · 指定提交中的檔案\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == github_public.MODE:
            return {'label': 'GitHub 公開庫', 'detail': '來源 · 查詢當時的遠端預設分支\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == github_review.MODE:
            return {'label': 'GitHub 變更總覽', 'detail': '來源 · 遠端預設分支及所列提交\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == github_source.MODE:
            return {'label': 'GitHub 遠端原文', 'detail': '來源 · 指定 GitHub 提交及檔案行號\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == github_followup.MODE:
            return {'label': 'GitHub 遠端原文', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == github_change.MODE:
            detail = '來源 · 遠端預設分支的提交及第一父版本\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            if message_id is not None:
                detail += f'\n變更回答 #{message_id}'
            return {'label': 'GitHub 檔案變更', 'detail': detail}
        if context.get('response_mode') == github_change_diff.MODE:
            return {'label': 'GitHub 檔案差異', 'detail': '來源 · 已核對的提交及其第一父版本\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == web_tool_continue.MODE:
            return {'label': 'GitHub 補答接續', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == web_tool_continue.GAME_MODE:
            return {'label': '遊戲設定補答', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == project_sync.MODE:
            return {'label': 'Git 版本比對', 'detail': '來源 · 本機 HEAD 與 GitHub 預設分支\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == web_capabilities.MODE:
            source = {'label': '本機功能說明', 'detail': '來源 · 此網頁版本的功能\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
            receipt = context.get(web_capabilities.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            if web_capabilities.is_coding_plan(plan):
                source['coding_help'] = True
            if isinstance(plan, dict) and type(plan.get('parent')) is int:
                source['detail'] += f'\n接續程式能力說明 #{plan["parent"]}'
            return source
        if context.get('response_mode') == web_learning_status.MODE:
            detail = ['來源 · 查詢當時已保存的本機驗收紀錄', '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens']
            plan = context.get(web_learning_status.FIELD, {}).get('plan', {})
            if entry := plan.get('correction', {}).get('entry'):
                target = web_learning_status.correction_target(plan['request'])
                detail.append(f'回答 #{target} · 更正第 {entry["revision"]} 版')
            return {'label': '本機學習進度', 'detail': '\n'.join(detail)}
        if context.get('response_mode') == web_ability_review.MODE:
            report = context[web_ability_review.FIELD]['plan']['report']
            detail = ['本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens']
            if report is not None:
                detail.extend(f'D{source["id"]} · {source["name"]}\nSHA-256 {source["sha256"]}' for source in report['sources'])
            return {'label': '本機能力查閱', 'detail': '\n'.join(detail)}
        if context.get('response_mode') == web_exact_tools.MODE:
            return {'label': '本機精確試算', 'detail': '來源 · 公曆或精確單位換算\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == web_game.MODE:
            return {'label': '本機遊戲交付', 'detail': '來源 · 本機遊戲程式與這輪設定\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == web_game_revision.MODE:
            return {'label': '本機遊戲修改', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') in (named_setting_read.MODE, setting_followup.MODE):
            tool = setting_followup if context['response_mode'] == setting_followup.MODE else named_setting_read
            detail = '來源 · 同一對話中的使用者原文'
            receipt = context.get(tool.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            claims = plan.get('sources') if isinstance(plan, dict) else None
            if tool is setting_followup and isinstance(plan, dict):
                if plan.get('parent'):
                    detail += '\n接續設定追問 #' + str(plan['parent'])
                elif plan.get('focus_rule') in setting_followup.FOCUS_RULES and plan.get('owner') and plan.get('focus'):
                    detail += '\n對象沿用訊息 #' + str(plan['focus'])
            if isinstance(claims, list):
                ids = dict.fromkeys(row['id'] for row in claims if isinstance(row, dict) and type(row.get('id')) is int)
                if ids:
                    detail += '\n核對訊息 ' + '、'.join(f'#{mid}' for mid in ids)
            return {'label': '具名助理設定', 'detail': detail + '\n本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == profile_tone_read.MODE:
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            receipt = context.get(profile_tone_read.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            revision = plan.get('revision') if isinstance(plan, dict) else None
            if type(revision) is int and revision >= 0:
                detail += '\n' + (f'本機語氣設定版本 {revision}' if revision else '當時尚未儲存語氣偏好')
            return {'label': '夥伴語氣設定', 'detail': detail}
        if context.get('response_mode') == document_chat_compare.MODE:
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            if message_id is not None:
                detail += f'\n比較回答 #{message_id}'
                documents = context.get('documents')
                catalog = documents.get('catalog') if isinstance(documents, dict) else None
                if isinstance(catalog, list) and len(catalog) == 2 and isinstance(catalog[0], dict):
                    document_id = catalog[0].get('document_id')
                    if type(document_id) is int and document_id > 0:
                        detail += f'\n查當時原文可輸入「從比較 #{message_id}，逐字讀取 [D{document_id}:L1]。」'
                        detail += f'\n替換新版可輸入「更正文件比較 #{message_id}，新版改用 D編號。」'
                        detail += f'\n重圈行號可輸入「更正文件比較 #{message_id}，新版改用 [D編號:L起始-L結束]。」'
            return {'label': '文件逐行比較', 'detail': detail}
        if context.get('response_mode') == approval_ledger.MODE:
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            receipt = context.get(approval_ledger.FIELD)
            if selected := approval_ledger.sources(receipt):
                detail += '\n依據 ' + selected
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            if isinstance(plan, dict) and plan.get('schema') == approval_ledger.FALLBACK_SCHEMA:
                result = receipt['result']
                if result['status'] == 'ready' and result['unavailable']:
                    missing = document_line_copy.label(result['unavailable'][0])
                    detail += f'\n主要代碼來源 {missing} 無法查讀，已使用台帳核准的備援。'
            if approval_replenishment.pending(receipt) and type(message_id) is int:
                detail += (f'\n補交代碼後可輸入「接續決議核對 #{message_id}，補件 [D編號:L行號]。」'
                           '換台帳時在補件前加「依台帳 [D編號:L起始-L結束]」。')
            if isinstance(plan, dict) and plan.get('schema') == approval_replenishment.SCHEMA:
                detail += f'\n接續決議核對 #{plan["parent"]}'
            if approval_ledger.pending(context):
                detail += '\n可直接回覆列出的文件編號，例如 [D3]。'
            return {'label': '文件決議核對', 'detail': detail}
        if context.get('response_mode') == document_line_copy.MODE:
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            receipt = context.get(document_line_copy.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            if isinstance(plan, dict) and plan.get('comparison_found') is True:
                if type(comparison_id := plan.get('comparison_id')) is int:
                    detail += f'\n沿用比較回答 #{comparison_id} 的文件版本'
            selections = document_line_copy.parse(context.get('current_request'))
            if selections:
                detail += '\n指定來源 ' + '、'.join(map(document_line_copy.label, selections))
            return {'label': '文件逐字查閱', 'detail': detail}
        if context.get('response_mode') == confirmed_json_delivery.MODE:
            plan = (context.get(confirmed_json_delivery.FIELD) or {}).get('plan') or {}
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            attachments = plan.get('attachment_batch', {}).get('attachments', [])
            if single := plan.get('attachment'):
                attachments = [single]
            for attachment in attachments:
                detail += f'\n指定補件「{attachment["name"]}」'
                if attachment['state'] == 'found':
                    selected = attachment.get('selected_version')
                    match = selected['match'] if selected else attachment['matches'][0]
                    detail += f' · D{match[0]}'
            if any(attachment['state'] != 'found' for attachment in attachments):
                return {'label': '工作單補件核對', 'detail': detail}
            pending_changes = set()
            for field in plan.get('fields', []):
                if field.get('state') == 'found':
                    document, line = field['reference']
                    detail += f'\n{field["label"]} · D{document} 第 {line} 行 · {field["code"]}'
                elif field.get('state') in ('prior_unverified', 'replacement_unverified', 'replacement_choice_changed'):
                    pending_changes.add(field['label'])
            for change in plan.get('changes', [])[:8]:
                document, line = change['reference']
                if change['action'] == 'replace':
                    transition = f'改核 {change["prior_code"]} → {change["code"]}'
                elif 'code' in change:
                    transition = f'撤回單 {change["code"]}（原單 {change["prior_code"]}）'
                else:
                    transition = f'撤回 {change["prior_code"]}'
                if change['label'] in pending_changes:
                    transition = '原單待核對 · ' + transition
                detail += f'\n{change["label"]} · {transition} · D{document} 第 {line} 行'
            for choice in plan.get('choices', []):
                status = '定案待重新確認' if choice['invalidated'] else '使用者定案'
                if choice['label'] in pending_changes:
                    status = '已保存定案 · 等候原單核對'
                detail += f'\n{choice["label"]} · {status} {choice["code"]}'
            for total in plan.get('totals', []):
                if total['state'] == 'found':
                    detail += f'\n{total["key"]} · {total["value"]} · 來源 {total["source"]}'
            active_changes = {tuple(change['reference']) for change in plan.get('changes', [])}
            for choice in plan.get('replacement_choices', []):
                document, line = choice['reference']
                status = '更正版本已選用' if (document, line) in active_changes and choice['label'] not in pending_changes else '更正版本待核對'
                detail += f'\n{choice["label"]} · {status} · {choice["code"]} · D{document} 第 {line} 行'
            format_name = plan.get('format')
            label = f'文件 {format_name.upper()} 核對' if format_name else '工作單 JSON 核對'
            return {'label': label, 'detail': detail}
        if context.get('response_mode') == confirmed_answer_read.MODE:
            receipt = context.get(confirmed_answer_read.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            record = plan.get('record') if isinstance(plan, dict) and plan.get('state') == 'found' else None
            detail = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            if isinstance(plan, dict) and plan.get('policy') == current_handoff_context.LOCAL_POLICY:
                if message_id is not None:
                    detail += f'\n交接答覆 #{message_id}'
                return {'label': '本機交接核對',
                        'detail': '\n'.join([detail, *current_handoff_context.source_lines(plan['scope'])])}
            if isinstance(plan, dict) and plan.get('policy') in paired_handoff_export.POLICIES:
                return {'label': '本機歷史交接匯出', 'detail': detail + f'\n原交接答覆 #{plan["source"]}',
                        'paired_handoff_csv_source': str(plan['source']),
                        'paired_handoff_csv_confirmed_only': plan['policy'] == paired_handoff_export.PARTIAL_POLICY}
            if isinstance(plan, dict) and plan.get('policy') == current_handoff_reply.POLICY:
                if message_id is not None:
                    detail += f'\n交接答覆 #{message_id}'
                return {'label': '本機交接補答', 'detail': detail + '\n' + current_handoff_reply.source_detail(plan)}
            if isinstance(plan, dict) and plan.get('policy') in personal_format_delivery.POLICIES:
                source = personal_format_delivery.source_detail(plan)
                label = '已確認偏好交付' if plan['state'] == 'found' else '已確認偏好核對'
                return {'label': label, 'detail': detail + ('\n' + source if source else '')}
            if isinstance(plan, dict) and (notice := confirmed_answer_read.personal_json_notice(plan)):
                detail += '\n' + notice
            if (isinstance(plan, dict) and (plan.get('policy') == schedule_intent.POLICY
                    or (plan.get('policy') == schedule_add.REVISED and plan['state']=='found'))):
                origin = plan['anchor']
                if origin:
                    detail += f'\n場次來源 · 回答 #{origin["answer"]}'
                if sources := schedule_lookup.source_detail(plan):
                    detail += '\n' + sources
                label = '排程回顧' if plan['operation'] == '回顧' else '排程預覽'
                return {'label': label, 'detail': detail, 'schedule_confirmation_draft': schedule_add.draft(plan,message_id)}
            if isinstance(plan, dict) and plan.get('policy') in (schedule_add.POLICY, schedule_add.REVISED):
                if plan.get('preview'):
                    detail += f'\n加場預覽 · 回答 #{plan["preview"]}'
                return {'label': '加場定案' if plan['policy']==schedule_add.POLICY else '加場預覽', 'detail':detail}
            if isinstance(plan, dict) and plan.get('policy') == schedule_lookup.POLICY:
                if origin := schedule_lookup.source_detail(plan):
                    detail += '\n' + origin
                return {'label': '對話行程查閱', 'detail': detail,
                        'schedule_download': schedule_lookup.downloadable(plan)}
            if isinstance(plan, dict) and plan.get('policy') == schedule_versions.POLICY:
                if message_id and plan['state'] == 'updated':
                    detail += f'\n定案回答 #{message_id}'
                if origin := schedule_versions.source_detail(plan):
                    detail += '\n' + origin
                return {'label': '對話改期版本', 'detail': detail}
            if isinstance(plan, dict) and plan.get('policy') == schedule_confirmation.POLICY:
                if message_id and plan['change']:
                    detail += f'\n定案回答 #{message_id}'
                return {'label': '對話改期確認', 'detail': detail + '\n' + schedule_confirmation.source_detail(plan)}
            if isinstance(plan, dict) and plan.get('policy') in schedule_updates.POLICIES:
                if message_id and plan['change']['status'] == 'confirmed':
                    detail += f'\n定案回答 #{message_id}'
                return {'label': '對話改期紀錄', 'detail': detail + '\n' + schedule_updates.source_detail(plan)}
            if isinstance(plan, dict) and plan.get('policy') in current_chat_field.POLICIES:
                result = {'label': '對話現行欄位查閱', 'detail': detail + '\n' + current_chat_field.source_detail(plan)}
                if current_chat_field.downloadable(plan):
                    result['current_field_download'] = True
                elif current_chat_field.downloadable_partial_json(plan):
                    result['current_field_partial_json_download'] = True
                if current_chat_field.downloadable_csv(plan):
                    result['current_field_csv_download'] = True
                return result
            if isinstance(plan, dict) and plan.get('policy') in current_line_delivery.POLICIES:
                return {'label': '單行交接', 'detail': detail + '\n' + current_line_delivery.source_detail(plan)}
            if isinstance(plan, dict) and plan.get('policy') in confirmed_field_reference.PAIR_POLICIES:
                if plan['subject'] is not None:
                    detail += f'\n查閱對象「{plan["subject"]}」'
                if 'parent' in plan:
                    detail += f'\n承接答覆 #{plan["parent"]}'
                for entry in plan['entries']:
                    field = entry['field']
                    if source := entry['correction']:
                        status = {'found': '已確認', 'withdrawn': '已撤回', 'source_changed': '需核對'}[source['state']]
                        detail += (f'\n「{field}」 · 本對話更正 #{source["source_message_id"]}'
                                   f' · 版本 {source["record"]["revision"]} · {status}')
                    if entry['item'] and (source := entry['item']['record']):
                        status = '已撤回' if entry['item']['state'] == 'withdrawn' else '已確認'
                        detail += f'\n「{field}」 · 獨立紀錄 {source["id"][:8]} · 版本 {source["revision"]} · {status}'
                return {'label': '已確認欄位查閱', 'detail': detail}
            if isinstance(plan, dict) and plan.get('policy') in confirmed_field_reference.POLICIES:
                if plan['subject'] is not None:
                    detail += f'\n查閱對象「{plan["subject"]}」 · 欄位「{plan["field"]}」'
                if 'parent' in plan:
                    detail += f'\n承接答覆 #{plan["parent"]}'
                elif plan['subject'] is not None and plan['focus']['decision'] is not None:
                    detail += f'\n選定對象的使用者訊息 #{plan["focus"]["decision"]}'
                if plan['correction']:
                    source = plan['correction']
                    detail += f'\n本對話更正 #{source["source_message_id"]} · 版本 {source["record"]["revision"]}'
                if plan['item'] and plan['item']['state'] == 'found':
                    source = plan['item']['record']
                    detail += f'\n獨立紀錄 {source["id"][:8]} · 版本 {source["revision"]}'
                return {'label': '已確認欄位查閱', 'detail': detail}
            if isinstance(plan, dict) and plan.get('policy') in confirmed_answer_read.COMPARISON_POLICIES:
                snapshot = confirmed_answer_read.comparison_snapshot(plan)
                first, second, _ = confirmed_answer_read.comparison_question(snapshot['request'])
                corrections = snapshot.get('corrections', (None, None))
                selected = plan.get('selected', (None, None))
                for subject, item, correction, kind in zip((first, second), snapshot['items'], corrections, selected):
                    if item['state'] == 'found':
                        source = item['record']
                        status = '（已採用獨立紀錄）' if kind == '獨立紀錄' else '（獨立）' if correction else ''
                        detail += f'\n「{subject}」 · 確認紀錄 {source["id"][:8]} · 版本 {source["revision"]}{status}'
                    if correction:
                        source = correction['record']
                        mid = correction['source_message_id']
                        status = {'found': '確認', 'withdrawn': '已撤回', 'source_changed': '需核對'}[correction['state']]
                        if kind == '本對話更正':
                            status = '已採用'
                        detail += (f'\n「{subject}」 · 本對話更正 #{mid} · {status}'
                                   f' · 紀錄 {source["id"][:8]} · 版本 {source["revision"]}')
                result = {'label': '確認紀錄比較', 'detail': detail}
                if message_id is not None and (choices := confirmed_answer_read.comparison_options(plan, message_id)):
                    result['comparison_options'] = choices
                if message_id is not None and confirmed_answer_read.comparison_supports_json(plan):
                    result['comparison_recheck'] = f'重新核對比較 #{message_id}。'
                    if confirmed_answer_read.comparison_json(plan) is not None:
                        result['comparison_download'] = True
                    elif confirmed_answer_read.comparison_partial_json(plan) is not None:
                        result['comparison_partial_download'] = True
                return result
            if isinstance(plan, dict) and type(plan.get('source_message_id')) is int:
                detail += f'\n來源回答 #{plan["source_message_id"]}'
            if isinstance(plan, dict) and type(plan.get('parent')) is int:
                detail += f'\n承接答覆 #{plan["parent"]}'
            focus = plan.get('focus') if isinstance(plan, dict) else None
            if isinstance(focus, dict) and isinstance(focus.get('subject'), str) and type(focus.get('decision')) is int:
                detail += f'\n查閱對象「{focus["subject"]}」 · 使用者訊息 #{focus["decision"]}'
            if (isinstance(record, dict) and isinstance(record.get('id'), str)
                    and type(record.get('revision')) is int):
                training_only = plan.get('training_only') is True
                revision = record['revision'] - int(training_only)
                detail += f'\n確認紀錄 {record["id"][:8]} · 版本 {revision}'
                if training_only:
                    detail += ' · 已移出訓練佇列，保留聊天'
                if plan.get('scope') == 'other':
                    detail += '\n來源為另一段對話的確認紀錄'
                return {'label': '已確認答案', 'detail': detail}
            return {'label': '確認紀錄查閱', 'detail': detail}
        if context.get('response_mode') == WEB_ANSWER_READ_MODE:
            receipt = context.get(web_answer_read.FIELD)
            plan = receipt.get('plan') if isinstance(receipt, dict) else None
            source = {'label': '本機快速回覆', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
            if isinstance(plan, dict) and type(plan.get('source_message_id')) is int:
                source_id = plan['source_message_id']
                source['detail'] += f'\n查閱來源 · 回答 #{source_id}'
                source['answer_read_source'] = str(source_id)
                if type(plan.get('parent_message_id')) is int:
                    source['detail'] += f'\n承接來源查詢 #{plan["parent_message_id"]}'
            return source
        if context.get('response_mode') in (WEB_QUICK_REPLY, PREVIOUS_ANSWER_COPY_MODE):
            return {'label': '本機快速回覆', 'detail': '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'}
        if context.get('response_mode') == work_delivery.LOCAL_MODE:
            notes = pending_choices.describe(context)
            usage = '本輪模型用量 · 輸入 0 tokens · 回覆 0 tokens'
            return {'label': '具名交件核對', 'detail': '\n\n'.join(filter(None, (usage, notes)))}
        return {'label': '本機工具'}
    reference = model_reference(context.get('engine_selection'))
    detail = '\n'.join(filter(None, (reference[2] if reference else '', tone_summary(context))))
    if evidence := context.get(current_handoff_context.CHECK_FIELD, context.get(current_handoff_context.FIELD)):
        if message_id is not None:
            detail = '\n'.join(filter(None, (detail, f'交接答覆 #{message_id}')))
        detail = '\n'.join(filter(None, (detail, *current_handoff_context.source_lines(evidence))))
    if (isinstance(topic, dict) and named_topics.CHOICE in topic
            and named_topics.valid_reference(context.get('current_request'), topic)):
        parent = topic[named_topics.CHOICE]['answer_id']
        sources = '、'.join(f'#{row["message_id"]}' for row in topic['sources'])
        detail = '\n'.join(filter(None, (detail, f'接續工作確認 #{parent} · 使用者訊息 {sources}')))
    if scoped := context.get(scoped_named_topics.FIELD):
        if scoped.get('version') == 2:
            label = f'承接交接答覆 #{scoped["parent_answer_id"]} · 更正「{scoped["revision_title"]}」'
            detail = '\n'.join(filter(None, (detail, label)))
        for topic in scoped['topics']:
            sources = dict.fromkeys(row['message_id'] for row in topic['sources'])
            if sources:
                ids = '、'.join(f'#{source}' for source in sources)
                detail = '\n'.join(filter(None, (detail, f'「{topic["title"]}」 · 使用者訊息 {ids}')))
    if continuation := context.get(scoped_handoff_reply.FIELD):
        target = continuation['target']
        parent = continuation['parent']['answer_id']
        label = f'承接交件答覆 #{parent} · 「{target["title"]}」的「{target["field"]}」'
        detail = '\n'.join(filter(None, (detail, label)))
        if continuation['version'] == 2:
            for prior in continuation['previous']:
                source = prior['target']
                detail += f'\n補答訊息 #{prior["user_id"]} · 「{source["title"]}」的「{source["field"]}」'
    if context.get('context_scope') == document_handoff.MODE:
        receipt = context[document_handoff.FIELD]
        field_names = dict(receipt['plan']['fields'])
        if message_id is not None:
            if document_handoff_choice.conflicted_fields(receipt):
                detail = '\n'.join(filter(None, (detail, f'可輸入「接續附檔交件 #{message_id}，選用單號 …」')))
            if document_handoff_choice.pending_withdrawal_documents(receipt):
                detail = '\n'.join(filter(None, (detail, f'可回覆「接續附檔交件 #{message_id}，確認撤回紀錄 [撤回文件編號] 單號 [單號] 指向 [原件編號]。」')))
            if document_handoff_choice.missing_fields(receipt):
                detail = '\n'.join(filter(None, (detail, '已匯入缺欄的原單時，可回覆「欄位名稱」採用補件 [D5:L2]。')))
        evidence = [f'{field_names[p["key"]]} · [D{p["document"]}:L{p["line"]}] · {p["code"]}'
                    for p in receipt['accepted']]
        detail = '\n'.join(filter(None, (detail, *evidence)))
    if context.get('context_scope') == closing_evidence.SCOPE:
        sources = []
        for field, record in context.get(closing_evidence.SELECTION, {}).items():
            location = f'紀錄{record["number"]} · 訊息 #{record["id"]}' if record['id'] else '未確認來源'
            sources.append(f'{field} · {location}')
        detail = '\n'.join(filter(None, (detail, *sources)))
    if context.get('context_scope') == project_review.SCOPE:
        detail = '\n'.join(filter(None, (detail, '來源 · 本機 Git 提交標題與變更路徑')))
    if context.get('context_scope') == web_game.SCOPE:
        detail = '\n'.join(filter(None, (detail, '交付工具 · 本機反應遊戲範本')))
    if context.get('context_scope') == web_game_choice.SCOPE:
        detail = '\n'.join(filter(None, (detail, '交付工具 · 本機遊戲範本')))
    if context.get('context_scope') == web_tool_task.SCOPE:
        detail = '\n'.join(filter(None, (detail, '交付工具 · 本機模型規劃，程式核對後執行')))
    if context.get('context_scope') == previous_reply.LINES_SCOPE:
        if label := previous_reply.numbered_source_label(context.get(previous_reply.LINES_FIELD)):
            detail = '\n'.join(filter(None, (detail, label)))
    if context.get('context_scope') in (previous_reply.SELECTED_SCOPE, *previous_reply.TWO_MESSAGE_SCOPES):
        source = previous_reply.pair_sources(context)
        items = source if isinstance(source, list) else [source]
        ids = [f'#{item["message_id"]}' for item in items if isinstance(item, dict)
               and type(item.get('message_id')) is int and isinstance(item.get('content'), str)]
        if ids:
            detail = '\n'.join(filter(None, (detail, '指定來源 訊息 ' + '、'.join(ids))))
    if reference is None:
        return {'label': '來源未記錄', 'detail': detail} if detail else {'label': '來源未記錄'}
    prefix = '' if context.get(answer_runs.ORIGIN_FIELD) == 'model' else '當時選用 '
    return {'label': prefix + reference[1], 'detail': detail}


def selected_model_reply(selection, *, quota):
    reference = model_reference(selection)
    if reference is None:
        return None
    option, label, _ = reference
    answer = f'目前選用 {label}。'
    if quota:
        limits = MODEL_OPTIONS[option]
        answer += f'每輪輸入上限 {limits["input_tokens"]:,} tokens，回覆上限 {limits["output_tokens"]:,} tokens。'
    return answer


class UnavailableLoRA:
    display_name = 'Qwen3.8-27B BF16 · LoRA 無法使用'
    message = '上次選用的 LoRA 無法使用。請核對更正或手動選用有效版本。'

    def __init__(self, batch):
        self.batch = batch

    def describe(self):
        return engine_description(batch=self.batch)

    def answer(self, prompt, cancel=None):
        raise EngineError(self.message, 'local_adapter_source_changed')


class ChatApp:
    def __init__(self, store, *, controlled=False, improvement_root=None):
        self.store = store
        self.improvement_root = ROOT if improvement_root is None else improvement_root
        self.document_import_lock = Lock()
        self.controlled = controlled
        self._power_owner = uuid.uuid4().hex if controlled else None
        self._power_permit = None
        self._sql_stop_pending = False
        self._closing = False
        if self._power_owner is not None:
            with self.store.connect() as db:
                db.execute("""INSERT INTO model_power(id,owner,mode,revision) VALUES(1,?,'off',0)
                    ON CONFLICT(id) DO UPDATE SET owner=excluded.owner,mode='off',revision=model_power.revision+1""",
                           (self._power_owner,))
        self.switching = False
        self.guard = RLock()
        self.learning_validation = Lock()
        self.cancel = Event()
        self.model_task = None
        self.worker = None
        self.job = {}
        self.last_improvement = None
        self.draft_job = None
        self.choice = store.path.parent / 'local-engine-workspace' / 'qwen27-choice.json'
        self.warning = ''
        self._saved_model_issue = None
        model, batch = ALIAS, None
        try:
            choice = read_json(self.choice) if self.choice.is_file() else {}
            model, batch = choice.get('model', ALIAS), choice.get('batch')
            self.set_engine(model, batch)
        except (ValueError, OSError, KeyError, TypeError, AttributeError, RuntimeError, sqlite3.Error) as exc:
            if model == ALIAS and isinstance(batch, str) and re.fullmatch(r'[0-9a-f]{32}', batch):
                cause = exc.__cause__
                source = cause.state if isinstance(cause, qwen27_learning.ExampleSourceChanged) else None
                self._bind_engine(model, batch, UnavailableLoRA(batch))
                self._saved_model_issue = {'batch': batch, 'source_state': source, 'message': UnavailableLoRA.message}
            else:
                self.set_engine(ALIAS)
                self.warning = '無法核對已保存的模型，先選用 27B BF16 底座。'

    def _read_power(self):
        if self._power_owner is None:
            return None
        with self.store.connect() as db:
            db.execute('PRAGMA busy_timeout=1000')
            row = db.execute('SELECT mode,revision FROM model_power WHERE id=1 AND owner=?',
                             (self._power_owner,)).fetchone()
            return tuple(row) if row else None

    @property
    def mode(self):
        if self.switching or self._sql_stop_pending:
            return 'stopping'
        state = self._read_power()
        if state is not None and state[0] == 'stopping':
            return 'stopping'
        if self._power_permit is not None:
            # Losing the SQL grant blocks work immediately, but the process may still need to exit.
            if state != self._power_permit:
                return 'stopping'
            return state[0]
        return 'off'

    def _has_power(self, permit):
        if permit is None or permit != self._power_permit:
            return False
        try:
            return self._read_power() == permit
        except sqlite3.Error:
            return False

    def _write_power(self, mode):
        with self.store.connect() as db:
            db.execute('PRAGMA busy_timeout=1000')
            row = db.execute('''UPDATE model_power SET mode=?,revision=revision+1
                WHERE id=1 AND owner=? RETURNING mode,revision''', (mode, self._power_owner)).fetchone()
        if row is None:
            raise ValueError('本機橋接的 SQL 運算狀態已更新，請重新連線。')
        state = tuple(row)
        self._power_permit = state if mode in ('chat', 'training') else None
        self._sql_stop_pending = mode == 'stopping'
        return state[0]

    def set_engine(self, model, batch=None, *, persist=False):
        if model == ALIAS or (model == Q8_ALIAS and batch is None):
            options = {'batch': batch} if model == ALIAS else {'alias': Q8_ALIAS}
            try:
                engine = Qwen27Engine(self.store.path.parent, **options)
            except EngineError as error:
                if persist or batch is not None or error.code != 'local_environment':
                    raise
                engine = Qwen27Engine(self.store.path.parent, defer_assets=True, **options)
        elif model == MODEL_4B and batch is None:
            engine = LocalEngine(self.store.path.parent, recover_chat_budget=True, web_owned=True)
            if not engine.python.is_file():
                raise EngineError('F 槽的 Qwen3-4B 執行環境尚未就緒。', 'local_environment')
        else:
            raise ValueError('請選擇此電腦支援的模型版本。')
        self.release_chat_model()
        if persist:
            self.choice.parent.mkdir(parents=True, exist_ok=True)
            learning_batches.save(self.choice, {'model': model, 'batch': batch})
        self._bind_engine(model, batch, engine)
        self._saved_model_issue = None

    def _bind_engine(self, model, batch, engine):
        self.model = model
        self.batch = batch
        self.engine = engine
        self.driver = DailyAssistant(self.store, WebChatEngine(engine))

    def release_chat_model(self):
        if release := getattr(getattr(self, 'engine', None), 'release_resident', None):
            release()

    def model_state(self):
        return {'id': self.model, 'batch': self.batch}

    def require_saved_model(self):
        if self._saved_model_issue is not None:
            raise EngineError(UnavailableLoRA.message, 'local_adapter_source_changed')

    def documents(self, sid):
        sid = chat_history.session_id(sid)
        with self.store.connect() as db:
            db.execute('BEGIN')
            chat_history.assert_active(db, sid)
            if not db.execute('SELECT 1 FROM sessions WHERE id=?', (sid,)).fetchone():
                raise ValueError('找不到這段對話。')
            rows = db.execute('SELECT id,name,sha256,content FROM documents WHERE session_id=? ORDER BY id', (sid,))
            catalog = [{'id': row['id'], 'name': row['name'], 'version': row['sha256'], 'line_count': len(row['content'].splitlines())}
                       for row in rows]
        return {'sid': sid, 'documents': catalog}

    def document_line(self, sid, coordinates, version, stop_char=None):
        sid = chat_history.session_id(sid)
        document_lines.validate(coordinates)
        if not isinstance(version, str) or not re.fullmatch(r'[0-9a-f]{64}', version):
            raise ValueError('請從目前的文件清單選擇版本。')
        with self.store.connect() as db:
            db.execute('BEGIN')
            chat_history.assert_active(db, sid)
            doc = db.execute('SELECT id,name,sha256,content FROM documents WHERE session_id=? AND id=?',
                             (sid, coordinates['document_id'])).fetchone()
            if doc is None or doc['sha256'] != version:
                raise document_lines.DocumentVersionChanged('選定的文件版本已更新或移除，請回文件清單重新選擇。')
            page = document_lines.read([doc], coordinates, stop_char=stop_char)
        prefix = f"L{page['line_number']}: "
        return {**coordinates, 'sid': sid, 'name': doc['name'], 'version': version,
                'stop_char': stop_char, 'end_char': page['end_char'], 'total_chars': page['total_chars'],
                'next_start_char': page['next_start_char'], 'text': page['excerpts'][0]['text'][len(prefix):]}

    def import_document(self, body):
        if set(body) != {'sid', 'name', 'content'}:
            raise ValueError('請選擇要匯入的文件。')
        sid = chat_history.session_id(body['sid'])
        encoded = body['content']
        if not isinstance(encoded, str) or not 1 <= len(encoded) <= MAX_ENCODED_DOCUMENT:
            raise ValueError('每個文件最多 2 MiB。')
        try:
            raw = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise ValueError('文件內容無法解碼，請重新選檔。') from exc
        if not self.document_import_lock.acquire(blocking=False):
            raise ValueError('正在匯入另一份文件，請稍後再試。')
        try:
            document = self.store.import_document_bytes(sid, body['name'], raw)
        finally:
            self.document_import_lock.release()
        return {'sid': sid, 'document': document}

    def view(self, sid, *, before=None):
        if before is not None:
            if (not isinstance(before, str) or len(before) > 19 or not before.isascii() or not before.isdecimal()
                    or not 1 <= int(before) < 2**63):
                raise ValueError('歷史分頁位置無效。')
            return self.history_page(chat_history.session_id(sid), before=int(before))
        rows = self.store.sessions()
        session = next((row for row in rows if row['id'] == sid), None)
        if session is None:
            session = rows[0] if rows else None
        if session is None:
            sid = self.store.new_session()
            rows = self.store.sessions()
            session = rows[0]
        sid = session['id']
        answer_runs.recover(self.store, sid)
        page = self.history_page(sid)
        models = {**MODEL_OPTIONS, Q8_ALIAS: {**MODEL_OPTIONS[Q8_ALIAS], 'available': q8_assets_ready()}}
        with self.guard:
            return {**page, 'title': session['title'], 'model': self.engine.display_name,
                    'sessions': [{key: row[key] for key in ('id', 'title')} for row in rows],
                    'can_retry': page['retry'] is not None, 'warning': self.warning, 'mode': self.mode,
                    'models': models, 'selection': self.model_state()}

    def work_document(self, sid, message_id):
        sid = chat_history.session_id(sid)
        if not isinstance(message_id, str) or not re.fullmatch(r'[1-9][0-9]{0,18}', message_id) or int(message_id) >= 2**63:
            raise ValueError('工作單回答編號無效。')
        mid = int(message_id)
        with self.store.connect() as db:
            db.execute('BEGIN')
            chat_history.assert_active(db, sid)
            row = db.execute('''SELECT m.content,c.payload FROM messages m JOIN answer_contexts c ON c.message_id=m.id
                WHERE m.session_id=? AND m.id=? AND m.role='assistant' ''', (sid, mid)).fetchone()
            if row:
                context = saved_answer_context(row['payload'])
                if context.get('response_mode') == confirmed_json_delivery.MODE:
                    if file := confirmed_delivery_versions.download(db, sid, mid, context, row['content'], {}):
                        return file
        raise ValueError('找不到這段對話中可核對的工作單下載。')

    def message_lines(self, sid, message_id, start):
        sid = chat_history.session_id(sid)
        if (type(message_id) is not int or not 0 < message_id < 2**63
                or type(start) is not int or not 1 <= start <= 999999):
            raise ValueError('訊息編號或起始行無效。')
        with self.store.connect() as db:
            db.execute('BEGIN')
            chat_history.assert_active(db, sid)
            return previous_reply.preview_lines(db, sid, message_id, start)

    def history_page(self, sid, *, before=None):
        with self.store.connect() as db:
            db.execute('BEGIN')
            chat_history.assert_active(db, sid)
            if before is not None and not db.execute('SELECT 1 FROM messages WHERE session_id=? AND id=?', (sid, before)).fetchone():
                raise ValueError('這個分頁位置已失效，請重開該對話。')
            upper = ' AND id < ?' if before is not None else ''
            args = (sid, before) if before is not None else (sid,)
            recent = db.execute(f'''SELECT m.*, c.payload, f.correction FROM (
                    SELECT id, role, content FROM messages WHERE session_id=?{upper}
                    ORDER BY id DESC LIMIT ?
                ) AS m LEFT JOIN answer_contexts c ON c.message_id=m.id
                LEFT JOIN feedback f ON f.message_id=m.id AND f.rating=-1
                ORDER BY m.id DESC''', (*args, HISTORY_PAGE_SIZE + 1)).fetchall()
            messages = []
            game_cache = {}
            work_reviews = {}
            for row in reversed(recent[:HISTORY_PAGE_SIZE]):
                message = {key: row[key] for key in ('id', 'role', 'content')}
                if row['role'] == 'assistant':
                    context = saved_answer_context(row['payload'])
                    if context.get('context_scope') == closing_evidence.SCOPE:
                        from .response_delivery import read_db
                        try:
                            if read_db(db, row['id']) is None:
                                raise ValueError(closing_evidence.BINDING_ERROR)
                        except ValueError:
                            message['source'] = {'label': '結案與現行來源無法核對', 'detail': closing_evidence.BINDING_ERROR}
                        else:
                            message['source'] = answer_source(context, message_id=row['id'])
                    else:
                        message['source'] = answer_source(context, message_id=row['id'])
                    if ref := confirmed_source_chat.pending_repair_reference(context, row['content']):
                        detail = message['source'].get('detail', '')
                        hint = f'補件指令格式　接續文件核對 #{row["id"]}，補 {ref} 為 [D新文件編號:L行號]。'
                        message['source']['detail'] = '\n'.join(filter(None, (detail, hint)))
                    if context.get('response_mode') == previous_reply.NUMBERED_COPY_MODE:
                        if label := previous_reply.saved_numbered_source(db, row['id'], context):
                            message['source']['detail'] += '\n' + label
                    mode = context.get('response_mode')
                    if mode == confirmed_json_delivery.MODE:
                        file = confirmed_delivery_versions.download(db, sid, row['id'], context, row['content'], work_reviews)
                        if file:
                            if file['partial']:
                                message['work_document_partial'] = {key: file[key] for key in ('format', 'content')}
                            else:
                                message['work_document_download'] = file['format']
                            if file['review'] is not None:
                                message['work_document_review'] = file['review']
                    if mode == work_delivery.LOCAL_MODE:
                        source = context.get('decision_sources', {})
                        if isinstance(source, dict) and source.get('正式欄位') and source.get('具名工作JSON'):
                            from .response_delivery import _check_scoped_choice
                            try:
                                _check_scoped_choice(db, row['id'], row['content'])
                            except ValueError:
                                pass
                            else:
                                message['work_json_download'] = True
                    if mode in (github_public.MODE, github_review.MODE):
                        listing = github_review if mode == github_review.MODE else github_public
                        if (commits := listing.saved_commits(db, row['id'], context)) is not None:
                            message['github_commits'] = commits
                            message['github_list'] = True
                            message['source']['detail'] += f'\n清單 #{row["id"]}'
                    if context.get('response_mode') == github_source.MODE:
                        if (source := github_source.saved_source(db, row['id'], context)) is not None:
                            message['github_file'] = source
                    if context.get('response_mode') == github_followup.MODE:
                        if (saved := github_followup.saved_source(db, row['id'], context)) is not None:
                            origin, message['github_file'] = saved
                            message['source']['detail'] += f'\n來源 · GitHub 清單 #{origin}'
                    if context.get('response_mode') == github_change.MODE:
                        if saved := github_change.saved_change(db, row['id'], context):
                            commit, source = saved
                            if source is not None:
                                message['github_file'] = source
                            else:
                                message['github_commits'] = [commit]
                    if context.get('response_mode') == github_change_diff.MODE:
                        if commits := github_change_diff.saved_commits(db, row['id'], context):
                            message['github_commits'] = commits
                    if context.get('response_mode') in web_tool_continue.FIELDS:
                        try:
                            receipt = web_tool_continue.saved_result(db, row['id'], context)
                            message.update(receipt['metadata'])
                        except ValueError:
                            pass
                        else:
                            message['source']['detail'] += f'\n接續回答 #{receipt["plan"]["answer_id"]}'
                            if 'github_file' in message or 'github_commits' in message:
                                message['source']['detail'] += f'\n變更回答 #{row["id"]}'
                            if 'game' in message:
                                game_cache[row['id']] = message['game']
                    if context.get('response_mode') == project_sync.MODE:
                        if (commits := project_sync.saved_commits(db, row['id'], context)) is not None:
                            message['github_commits'] = commits
                    if context.get('context_scope') == web_tool_task.SCOPE:
                        message.update(web_tool_task.saved_metadata(db, row['id'], context))
                        if message.get('github_list'):
                            message['source']['detail'] += f'\n清單 #{row["id"]}'
                        elif 'github_file' in message or 'github_commits' in message:
                            message['source']['detail'] += f'\n變更回答 #{row["id"]}'
                        if 'game' in message:
                            game_cache[row['id']] = message['game']
                    game_scope = context.get('context_scope') in (web_game.SCOPE, web_game_choice.SCOPE)
                    if context.get('response_mode') == web_game.MODE or game_scope:
                        if (game := web_game.saved_game(db, row['id'], context)) is not None:
                            message['game'] = game
                            if game_scope:
                                message['game_proposal'] = True
                            game_cache[row['id']] = game
                    if context.get('response_mode') == web_game_revision.MODE:
                        if (game := web_game_revision.saved_game(db, sid, row['id'], game_cache)) is not None:
                            message['game'] = game
                            source_id = context[web_game_revision.FIELD]['plan']['source_id']
                            message['source']['detail'] += f'\n來源遊戲 #{source_id}'
                    if 'game' in message:
                        message['source']['detail'] += f'\n此版遊戲 #{row["id"]}'
                    if context.get(answer_runs.ORIGIN_FIELD) == 'model':
                        usage = answer_runs.checked_token_usage(context.get(answer_runs.USAGE_FIELD))
                        if usage is not None:
                            message['source']['usage'] = usage
                    if fields := scoped_handoff_table.pending_targets(context):
                        field, *others = fields
                        message['scoped_handoff_pending'] = {'id': str(row['id']), **field}
                        if others:
                            message['scoped_handoff_pending']['other_pending'] = others
                    if before is None and row is recent[0] and (choices := scoped_handoff_table.resume_buttons(context)):
                        message['scoped_handoff_choices'] = choices
                    if pending_resource := resource_planning.pending(row['id'], context):
                        message['resource_plan_pending'] = pending_resource
                    if context.get('response_mode') == resource_planning.MODE:
                        message['resource_plan_parent'] = str(row['id'])
                        if before is None and row is recent[0]:
                            try:
                                choices = resource_planning.choice_buttons(db, row['id'], context)
                            except ValueError:
                                choices = []
                            if choices:
                                message.pop('resource_plan_parent')
                                message['resource_plan_choices'] = choices
                    if permission_revision.available(context):
                        message['permission_revision_parent'] = str(row['id'])
                    if numbered_handoff.pending(context):
                        message['numbered_handoff_parent'] = str(row['id'])
                    if approval_ledger.pending(context):
                        message['approval_choice_parent'] = str(row['id'])
                    if (timing := answer_runs.checked_timing(context.get(answer_runs.TIMING_FIELD))) is not None:
                        message['source']['timing'] = timing
                    if (question := correction_question(context)) is not None:
                        message.update(correctable=True, question=question[:2000], correction=row['correction'] or '')
                messages.append(message)
            latest = {}
            if before is None:
                retry = None
                try:
                    target = answer_runs.retry_snapshot(db, sid)
                    retry = {key: target[key] for key in ('id', 'user_message_id', 'status')}
                    if (target.get(scoped_handoff_table.FIELD) is True
                            or resource_planning.FIELD in target or permission_revision.FIELD in target or numbered_handoff.FIELD in target
                            or target.get('named_confirmation_parent') is not None
                            or target.get('current_field_reply_parent') is not None
                            or target.get('paired_handoff_opening') is True
                            or target.get('personal_format_reply_parent') is not None
                            or is_local_chat_lookup(target['question'], store=self.store, sid=sid,
                                                    before=target['user_message_id'])
                            or batch_choice_read.resolve(db, sid, target['question'], target['user_message_id'])
                            or (approval_ledger.reply(target['question']) is not None
                                and approval_ledger.anchor(db, sid, target['user_message_id']))
                            or document_handoff_choice.resolve(db, sid, target['question'], target['user_message_id'])
                            or (confirmed_json_delivery.followup(target['question'])
                                and confirmed_json_delivery.anchor(db, sid, target['user_message_id']))
                            or confirmed_source_chat.local_document_request(target['question'])
                            or confirmed_source_chat.prose_lookup(
                            target['question'], quantity_parent=target.get('quantity_parent')) or (
                        document_calculation.matches_scenario_selection(target['question'])
                        and document_calculation.scenario_search_id(db, sid, before=target['user_message_id'])
                    ) or web_tool_continue.resolve(db, sid, target['question'], before=target['user_message_id'])):
                        retry['local_lookup'] = True
                    if work_delivery.matches_local_reply(target['question']):
                        if work_delivery.local_reply_parent(db, sid, target['question'], before=target['user_message_id']):
                            retry['local_lookup'] = True
                    if target['error_code'] in ('local_generation_limit', 'local_io', *answer_runs.CUDA_PROCESS_ERRORS):
                        retry['failure_reason'] = answer_runs.failure_explanation(
                            target['error_code'], target.get('process_diagnostic'))
                    if target['error_code'] == answer_runs.ConfirmedFeedbackChanged.code:
                        retry['feedback_changed'] = True
                    if 'plan_sources_changed' in target:
                        retry['plan_sources_changed'] = target['plan_sources_changed']
                    if 'timing' in target:
                        retry.update(timing=target['timing'],
                                     source=answer_source({'engine_selection': target['timing_selection']})['label'])
                except ValueError:
                    pass
                scenario_search = document_calculation.scenario_search_id(db, sid)
                formal_pending = document_calculation.formal_pending_state(db, sid)
                if formal_pending and formal_pending['id'] is not None:
                    formal_pending['id'] = str(formal_pending['id'])
                quantity_parent, choice_parent = confirmed_source_chat.quantity_parents(db, sid)
                named = confirmed_answer_read.named_parent(db, sid)
                json_parent = confirmed_json_delivery.anchor(db, sid)
                local_work = work_delivery.local_delivery_answer(db, sid)
                resumable_work = work_delivery.local_resume_anchor(db, sid) if not local_work else None
                if resumable_work and messages and messages[-1]['role'] == 'assistant':
                    messages[-1]['resume_work'] = True
                local_work_pending = local_work if local_work and local_work[1].get('待補欄名') else None
                local_work_withdrawal = None
                if local_work and (fields := work_delivery.withdrawal_fields(local_work[1])):
                    local_work_withdrawal = {'id': str(local_work[0]), 'item': local_work[1]['選定品項'], 'fields': fields}
                handoff_parent = document_handoff_choice.anchor(db, sid)
                batch_parent = batch_choice_read.pending(db, sid)
                intent_parent = schedule_intent.anchor(db, sid)
                keep_time_parent = schedule_intent.anchor(db, sid, keep_time=True)
                current_field_parent = current_chat_field.anchor(db, sid)
                paired_handoff = current_handoff_reply.pending(db, sid) if current_field_parent is None else None
                current_single_pending = bool(current_field_parent and current_chat_field.pending_single(
                    db, sid, verify_origin=False))
                line_choice = current_line_delivery.pending_choice(db, sid)
                current_field_handoff = current_chat_field.active_structured(db, sid)
                current_field_scope = None
                current_field_pending = False
                if current_field_handoff and current_field_parent and current_field_handoff[0] == current_field_parent['answer']:
                    fields = current_field_handoff[1]['fields']
                    current_field_scope = {'item': current_field_parent['item'], 'fields': [row['field'] for row in fields]}
                    if current_chat_field.is_summary(current_field_handoff[1]):
                        current_field_scope['summary'] = True
                    current_field_pending = any(row['state'] != 'found' for row in fields)
                last = messages[-1] if messages else {}
                if json_parent and last.get('id') == json_parent[0]:
                    if buttons := confirmed_json_delivery.saved_replacement_buttons(db, json_parent[0]):
                        last['work_replacement_choices'] = buttons
                    if attachments := confirmed_json_delivery.saved_attachment_buttons(db, json_parent[0]):
                        last['work_attachment_choices'] = attachments
                pending_tool = {'id': str(last['id']), 'fields': last['tool_pending']} if last.get('tool_pending') else None
                setting = setting_followup.pending(db, sid, 2**63 - 1)
                latest.update(draft=chat_drafts.read(db, sid), retry=retry,
                              setting_followup_parent=str(setting[0]) if setting else None,
                              scoped_handoff_pending=last.get('scoped_handoff_pending'),
                              resource_plan_pending=last.get('resource_plan_pending'),
                              resource_plan_parent=last.get('resource_plan_parent'),
                              permission_revision_parent=last.get('permission_revision_parent'),
                              numbered_handoff_parent=last.get('numbered_handoff_parent'),
                              approval_choice_parent=last.get('approval_choice_parent'),
                              schedule_intent_parent=str(intent_parent['answer']) if intent_parent else None,
                              schedule_keep_time_parent=str(keep_time_parent['answer']) if keep_time_parent else None,
                              current_field_parent=str(current_field_parent['answer']) if current_field_parent else None,
                              current_handoff_reply_parent=str(paired_handoff[0]) if paired_handoff else None,
                              current_field_single_pending=current_single_pending,
                              current_field_json_pending=current_field_pending,
                              current_field_json_scope=current_field_scope,
                              current_line_choice=str(line_choice[0]) if line_choice else None,
                              current_line_choice_scope=current_line_delivery.choice_scope(line_choice[1]) if line_choice else None,
                              personal_format_parent=personal_format_delivery.pending_view(db, sid),
                              scenario_search=str(scenario_search) if scenario_search is not None else None,
                              formal_pending=formal_pending,
                              tool_pending=pending_tool,
                              named_confirmation=confirmed_answer_read.named_options(db, named),
                              confirmed_json_parent=str(json_parent[0]) if json_parent else None,
                              local_work_parent={'id': str(local_work_pending[0])} if local_work_pending else None,
                              local_work_withdrawal=local_work_withdrawal,
                              local_work_resume=str(resumable_work[0]) if resumable_work else None,
                              document_handoff_parent=str(handoff_parent[0]) if handoff_parent else None,
                              batch_lookup_parent={'id': str(batch_parent[0]), 'missing': batch_parent[2]} if batch_parent else None,
                              document_quantity_parent=str(quantity_parent) if quantity_parent is not None else None,
                              document_quantity_choice=str(choice_parent) if choice_parent is not None else None)
        cursor = str(messages[0]['id']) if len(recent) > HISTORY_PAGE_SIZE else None
        return {'sid': sid, 'messages': messages, 'before': cursor, **latest}

    def draft(self, sid, update=None):
        sid = chat_history.session_id(sid)
        with self.store.connect() as db:
            db.execute('BEGIN' if update is None else 'BEGIN IMMEDIATE')
            chat_history.assert_active(db, sid)
            if update is None:
                return chat_drafts.read(db, sid)
            return chat_drafts.write(db, sid, update['content'], update['revision'])

    def require_session(self, sid):
        if not isinstance(sid, str) or not any(row['id'] == sid for row in self.store.sessions()):
            raise ValueError('請選擇有效的本機對話。')

    def start(self, kind, action, *, job_id=None, sid=None, draft=None, local_lookup=False, interactive_evaluation=False,
              goal_id=None):
        with self.guard:
            mode = 'training' if kind == 'learning' and not interactive_evaluation else 'chat'
            allowed_modes = ('off', 'chat') if local_lookup and kind in ('chat', 'improvement', 'goal') else (mode,)
            if not self.controlled or self._closing or self.mode not in allowed_modes or self.switching:
                raise ModelPowerRequired('請先在 IIS 網頁打開對應開關。')
            if self.job.get('running'):
                raise ValueError('目前正在處理本機工作。可先按停止，等程序退出再操作。')
            if mode == 'chat' and not (local_lookup or interactive_evaluation):
                self.require_saved_model()
            retain_model = kind == 'chat' and not local_lookup
            permit = self._power_permit
            if not retain_model and not local_lookup:
                self.release_chat_model()
            self.cancel = Event()
            started = time.time()
            job = {'id': job_id or uuid.uuid4().hex, 'kind': kind, 'running': True, 'stage': 'queued',
                   'started_at': started, 'stage_started_at': started}
            if sid is not None:
                job['sid'] = sid
            if goal_id is not None:
                job['goal_id'] = goal_id
            if local_lookup:
                job['local_lookup'] = True
            preview = kind == 'improvement' and not local_lookup
            if preview:
                job['preview'] = True
            self.job = job
            self.draft_job = (job['id'], sid, draft) if draft is not None else None

            def progress(stage):
                with self.guard:
                    if job['stage'] != stage:
                        job.update(stage=stage, stage_started_at=time.time())

            task = self.model_task = WebModelTask(LOCAL_LOOKUP if local_lookup else mode, self.cancel,
                                                 on_progress=progress, retain_model=retain_model,
                                                 power_check=None if local_lookup else lambda: self._has_power(permit))

            def run():
                stage, error = 'failed', '本機背景工作中斷。'
                improvement = None
                try:
                    with task.activate():
                        if not local_lookup:
                            require_web_model(mode)
                        result = action(task.cancel, progress)
                    if kind == 'improvement':
                        if preview:
                            if result['status'] not in ('preview_verified', 'no_change_needed', 'needs_reproduction'):
                                raise ValueError('試跑未完成。')
                            improvement = {key: result[key] for key in ('id', 'status')}
                        elif result['status'] == 'committed_local':
                            improvement = {key: result[key] for key in ('id', 'status', 'commit')}
                        else:
                            raise ValueError('重驗未建立本機提交。請核對試跑與驗收結果。')
                        stage, error = 'done', None
                    else:
                        stage = result['status'] if kind == 'learning' else ('cancelled' if task.cancel.is_set() else 'done')
                        error = result.get('error') if kind == 'learning' else None
                except (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error, subprocess.SubprocessError) as exc:
                    finishing = kind == 'improvement' and job['stage'] in ('applying', 'committing', 'applied_unverified')
                    stage = 'cancelled' if task.cancel.is_set() and not finishing else 'failed'
                    error = str(exc)[:4000]
                finally:
                    committed = None
                    evaluation = self.learning_status(job['id']) if kind == 'learning' else {}
                    if draft is not None:
                        try:
                            committed = chat_drafts.submitted(self.store, sid, draft)
                        except (OSError, sqlite3.Error):
                            pass  # An uncertain receipt must not clear the editor.
                    with self.guard:
                        job.update(evaluation)
                        if preview and (usage := answer_runs.checked_token_usage(task.token_usage)) is not None:
                            job['improvement_usage'] = dict(usage)
                        if improvement is not None:
                            job['improvement'] = improvement
                        if draft is not None:
                            job['draft_submitted'] = committed
                        job.update(last_active_stage=job['stage'], stage=stage, running=False, error=error)
                        if kind == 'improvement':
                            self.last_improvement = dict(job)

            worker = Thread(target=run, daemon=True)
            try:
                worker.start()
            except RuntimeError:
                job.update(stage='failed', running=False, error='無法啟動本機背景工作。')
                raise
            self.worker = worker
            return dict(job)

    def status(self, *, details=True):
        with self.guard:
            state = {**self.job, 'mode': self.mode, 'selection': self.model_state()}
            if details and self._saved_model_issue is not None:
                state['model_issue'] = dict(self._saved_model_issue)
            source_check = (getattr(self.engine, 'model_source_check', None)
                            if details and self.batch is not None else None)
            source_selection = self.engine.describe() if source_check is not None else None
            if state['mode'] == 'chat' and (not state.get('running') or state.get('local_lookup')):
                loaded = getattr(self.engine, 'resident_loaded', None)
                state['chat_model_loaded'] = loaded() if loaded is not None else False
            if self.last_improvement is not None:
                state['last_improvement'] = dict(self.last_improvement)
            pending = self.draft_job
            if (state.get('running') and state.get('kind') == 'learning' and state['stage'] == 'waiting'
                    and state['mode'] == 'training' and self.model_task is not None):
                with self.model_task.lock:
                    if self.model_task.learning_wait is not None:
                        state['learning_wait'] = dict(self.model_task.learning_wait)
            if state.get('running') and (state.get('kind') in ('chat', 'goal') or state.get('preview')) and self.model_task is not None:
                with self.model_task.lock:
                    if state['stage'] == 'chat_loading' and self.model_task.load_percent is not None:
                        state['load_percent'] = self.model_task.load_percent
                    if (state['stage'] in CHAT_INPUT_BUDGET_STAGES and not self.model_task.cancel.is_set()
                            and self.model_task.input_budget is not None):
                        tokens, limit = self.model_task.input_budget
                        state['input_budget'] = {'tokens': tokens, 'limit': limit}
        if not details:
            return state
        if source_check is not None:
            try:
                source_check(self.store, None, source_selection)
            except answer_runs.AdapterSourceChanged as exc:
                state['model_issue'] = {'batch': state['selection']['batch'],
                                       'source_state': exc.source_state,
                                       'message': '已選用的 LoRA 無法使用。請核對更正或改用有效版本。'}
        if pending is not None and state.get('id') == pending[0] and state.get('draft_submitted') is not True:
            _, sid, draft = pending
            try:
                state['draft_submitted'] = chat_drafts.submitted(self.store, sid, draft)
            except (OSError, sqlite3.Error):
                pass
        if state.get('kind') == 'learning' and state.get('running'):
            state.update(self.learning_status(state['id']))
        return state

    def learning_status(self, job_id):
        try:
            path = qwen27_learning.job_path(self.store.path.parent, job_id)
            manifest, receipt = qwen27_learning.read_job(path)
            status = qwen27_learning.evaluation_summary(manifest, receipt)
            if receipt['status'] == 'training' and (progress := qwen27_learning.fit_progress(path)) is not None:
                status['training_progress'] = progress
            return status
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
            return {}

    def correction(self, sid, message_id):
        with self.store.connect() as db:
            db.execute('BEGIN')
            return self.correction_snapshot(db, sid, message_id)[0]

    def correction_history(self, sid, message_id, *, before=None):
        if before is not None and (type(before) is not int or not 1 <= before <= learning_queue.MAX_REVISIONS):
            raise ValueError('更正歷史頁碼無效。')
        with self.store.connect() as db:
            db.execute('BEGIN')
            snapshot, entry = self.correction_snapshot(db, sid, message_id)
            if entry is None:
                return {'current_state': 'new', 'current_revision': None, 'items': [], 'older_before': None}
            current = snapshot['state']
            if current == 'withdrawn' and snapshot['can_withdraw']:
                current = 'training_only'
            rows = db.execute('''SELECT * FROM learning_examples WHERE id=? AND revision<?
                ORDER BY revision DESC LIMIT ?''', (entry['id'], before if before is not None else entry['revision'] + 1,
                                                    learning_queue.PAGE_SIZE + 1)).fetchall()
            items = []
            for row in rows[:learning_queue.PAGE_SIZE]:
                saved = learning_queue.decode(row)
                if saved['source'] is None or saved['source']['message_id'] != message_id:
                    raise ValueError('更正歷史的來源與這則回答不符。')
                items.append({key: saved[key] for key in ('revision', 'recorded_at', 'status', 'prompt', 'answer')})
            return {'current_state': current, 'current_revision': entry['revision'], 'items': items,
                    'older_before': items[-1]['revision'] if len(rows) > learning_queue.PAGE_SIZE else None}

    def correction_candidates(self, sid, message_id):
        with self.store.connect() as db:
            db.execute('BEGIN')
            _, entry = self.correction_snapshot(db, sid, message_id)
            saved = (db.execute("SELECT * FROM learning_examples WHERE id=? AND status='confirmed'", (entry['id'],))
                     if entry is not None else ())
            versions = {row['revision']: learning_queue.decode(row) for row in saved}
        with self.guard:
            active = self.batch
        return {'candidates': qwen27_learning.correction_candidates(self.store, versions, active=active)}

    def correction_snapshot(self, db, sid, message_id):
        chat_history.session_id(sid)
        if type(message_id) is not int or not 1 <= message_id < 2**63:
            raise ValueError('回答編號無效。')
        chat_history.assert_active(db, sid)
        row = db.execute('''SELECT m.content, c.payload, f.rating, f.correction, f.updated_at, v.revision
                FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
                LEFT JOIN feedback f ON f.message_id=m.id LEFT JOIN feedback_versions v ON v.message_id=m.id
                WHERE m.id=? AND m.session_id=? AND m.role='assistant' ''', (message_id, sid)).fetchone()
        question = correction_question(saved_answer_context(row['payload'])) if row is not None else None
        if question is None:
            raise ValueError('請選擇有原問題快照的助理文字回答。')
        entry = learning_queue.latest_for_feedback(db, message_id)
        version = learning_queue.digest({'sid': sid, 'message_id': message_id, 'reply': dict(row),
                                         'example': entry['fingerprint'] if entry else None})
        state = learning_queue.observed(self.store, db, entry)['readiness'] if entry else 'new'
        can_withdraw = state == 'ready' or (state == 'withdrawn' and learning_queue.source_current(self.store, db, entry['source']))
        saved_answer = row['correction'] if row['rating'] == -1 else ''
        if can_withdraw or (state == 'withdrawn' and not saved_answer):
            question, saved_answer = entry['prompt'], entry['answer']
        elif state == 'withdrawn':
            state = 'needs_review'
        return {'version': version, 'state': state, 'prompt': question[:2000], 'answer': saved_answer or '',
                'can_withdraw': can_withdraw}, entry

    def confirm(self, body):
        message_id, sid = body['message_id'], body['sid']
        prompt = learning_queue.text(body['prompt'], 2000, '可獨立理解的問題')
        answer = learning_queue.text(body['answer'], 2000, '完整正確答案')
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            snapshot, previous = self.correction_snapshot(db, sid, message_id)
            if body.get('version') != snapshot['version']:
                raise CorrectionConflict('更正已改版或撤回。請核對本機版本後再確認，目前輸入已保留。')
            self.store.rate(message_id, -1, answer, db=db)
            source = learning_queue.source_from_feedback(self.store, message_id, db=db)
            options = {'item_id': previous['id'], 'expected_revision': previous['revision']} if previous else {}
            entry = learning_queue.confirm(self.store, prompt, answer, source=source, db=db, **options)
            return {'id': entry['id'], 'revision': entry['revision']}

    def withdraw_correction(self, body):
        message_id, sid = body['message_id'], body['sid']
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            snapshot, entry = self.correction_snapshot(db, sid, message_id)
            if body.get('version') != snapshot['version']:
                raise CorrectionConflict('更正已改版或撤回。請核對本機版本後再操作。')
            if not snapshot['can_withdraw']:
                raise ValueError('目前沒有與這筆確認例子相符的有效更正。')
            learning_queue.withdraw(self.store, entry['id'], entry['revision'], db=db)
            self.store.rate(message_id, -1, '', db=db)
            return {'state': 'withdrawn'}

    def learning(self):
        with self.store.connect() as db:
            db.execute('BEGIN')
            rows = db.execute(learning_queue.LATEST + " WHERE q.status='confirmed' ORDER BY q.rowid DESC").fetchall()
            examples = []
            blocked_examples = []
            check_scope = qwen27_learning.training_scope_check(self.store, db)
            for record in rows:
                item = learning_queue.observed(self.store, db, learning_queue.decode(record))
                if item['readiness'] != 'ready':
                    continue
                issue = check_scope(item)
                example = {key: item[key] for key in ('id', 'prompt', 'revision', 'status')}
                if issue is None:
                    examples.append(example)
                elif issue == 'cross_chat_conflict':
                    source = db.execute('''SELECT s.title FROM sessions s JOIN messages m ON m.session_id=s.id
                        WHERE m.id=?''', (item['source']['message_id'],)).fetchone()
                    blocked_examples.append({**example, 'session_title': source[0] if source else '', 'source_state': issue})
        with self.guard:
            active = self.batch
            active_unavailable = self._saved_model_issue is not None
        return {'examples': examples, 'blocked_examples': blocked_examples,
                'jobs': qwen27_learning.recent_jobs(self.store, active=active),
                'active': active, 'active_unavailable': active_unavailable}

    def learning_example(self, item_id, revision):
        with self.store.connect() as db:
            db.execute('BEGIN')
            item = learning_queue.observed(self.store, db, learning_queue.latest(db, item_id))
            if item['revision'] != revision or item['readiness'] != 'ready':
                raise CorrectionConflict('這筆更正已改版、撤回或需重新核對。請從待學清單重新選擇。')
            issue = qwen27_learning.training_scope_check(self.store, db)(item)
            if issue == 'cross_chat_conflict':
                raise CorrectionConflict('另一段對話有不同的確認答案。請補上工作名稱或對象後重新確認。')
            if issue is not None:
                raise CorrectionConflict('同一問題的更正已更新或撤回。請從待學清單重新選擇。')
            return {key: item[key] for key in ('id', 'revision', 'prompt', 'answer')}

    def change_mode(self, requested, *, expected_permit=_NO_POWER_EXPECTATION):
        if not self.controlled or requested not in ('off', 'chat', 'training'):
            raise ValueError('模式請選擇關閉、使用模型或訓練。')
        with self.guard:
            if expected_permit is not _NO_POWER_EXPECTATION and expected_permit != self._power_permit:
                return {'mode': self.mode}
            if self._closing and requested != 'off':
                raise ValueError('本機橋接正在關閉，請重新連線後再開啟運算。')
            if self.switching:
                raise ValueError('正在等候本機程序結束。')
            try:
                state = self._read_power()
                if state and requested == state[0] and (
                    state == self._power_permit or
                    (requested == 'off' and self._power_permit is None and not self._sql_stop_pending)
                ):
                    self._sql_stop_pending = False
                    return {'mode': requested}
                self._write_power('stopping')
            except (sqlite3.Error, ValueError):
                if requested != 'off':
                    raise
                self._power_permit = None
                self._sql_stop_pending = True
            self.switching = True
            worker, task = self.worker, self.model_task
        try:
            self._stop_model_work(worker, task, timeout=25)
            with self.guard:
                if self._closing and requested != 'off':
                    raise ValueError('本機橋接正在關閉，請重新連線後再開啟運算。')
                if requested == 'off' and self._read_power() is None:
                    self._sql_stop_pending = False
                    return {'mode': 'off'}
                return {'mode': self._write_power(requested)}
        finally:
            with self.guard:
                self.switching = False

    def _stop_model_work(self, worker, task, *, timeout):
        try:
            if task:
                task.force_stop()
        finally:
            if worker:
                worker.join(timeout=timeout)
                if worker.is_alive():
                    raise TimeoutError('尚未能確認模型程序已完全退出。')
            self.release_chat_model()

    def enforce_sql_power(self):
        with self.guard:
            permit = self._power_permit
            if self.switching or (permit is None and not self._sql_stop_pending):
                return
            allowed = self._has_power(permit)
            engine = self.engine if allowed and permit[0] == 'chat' and not self.job.get('running') else None
        if not allowed:
            self.change_mode('off', expected_permit=permit)
        elif release := getattr(engine, 'release_stale_resident', None):
            release()

    def learning_request(self, route, body):
        if not self.learning_validation.acquire(blocking=False):
            raise ValueError('正在核對另一筆本機學習請求。')
        try:
            fields = set(body)
            interactive = fields == {'job', 'resume_phase'} and body['resume_phase'] == 'candidate'
            required_mode = 'chat' if interactive else 'training'
            with self.guard:
                mode = self.mode
                if mode == 'stopping' or self.job.get('running'):
                    raise ValueError('請等本機工作結束後再操作。')
                if route == 'learn' and (not self.controlled or mode != required_mode):
                    raise ValueError('請先打開使用模型開關。' if interactive else '請先打開訓練開關。')
                permit = self._power_permit

            if route == 'learn-check':
                return qwen27_learning.preflight(self.store, **learning_batch_request(body))

            resume = None
            if fields == {'job'} or interactive:
                resume = 'candidate'
            elif fields == {'job', 'resume_phase'} and body['resume_phase'] in ('baseline', 'conversion', 'fit'):
                resume = body['resume_phase']
            if resume:
                job_id = body['job']
                qwen27_learning.require_resume(self.store, job_id, phase=resume)
            else:
                job_id = qwen27_learning.prepare(self.store, **learning_batch_request(body))

            with self.guard:
                if not self._has_power(permit):
                    raise ModelPowerRequired('運算開關已變更。請核對目前狀態後重新送出。')
                return self.start('learning', lambda cancel, progress: qwen27_learning.run(
                    self.store, job_id, cancel, on_progress=progress, resume=resume,
                    interactive_evaluation=interactive), job_id=job_id, interactive_evaluation=interactive)
        finally:
            self.learning_validation.release()

    def dispatch(self, route, body):
        if route == 'mode':
            return self.change_mode(body['mode'])
        if route == 'stop':
            with self.guard:
                if 'expected_job' in body and (
                    self.job.get('id') != body['expected_job'] or not self.job.get('running')
                    or self.job.get('stage') in ('applying', 'committing', 'committed_local')
                ):
                    raise ValueError('這筆工作已結束或正在完成提交。')
                task = self.model_task
            if task:
                task.force_stop()
            return {'stopping': True}
        if route == 'confirm':
            return self.confirm(body)
        if route == 'withdraw-correction':
            return self.withdraw_correction(body)
        if route == 'draft':
            return self.draft(body['sid'], body)
        if route == 'learn-draft':
            if set(body) != {'revision', 'draft'}:
                raise ValueError('請提供微調草稿及編輯時的版本。')
            return learning_draft.save(self.store, body['revision'], body['draft'])
        if route in ('learn-check', 'learn'):
            return self.learning_request(route, body)
        if route == 'profile':
            if set(body) != {'settings', 'revision'}:
                raise ValueError('請提供完整夥伴設定和編輯時的版本。')
            return companion_profile.save_profile(self.store, body['settings'], expected_revision=body['revision'])
        if route == 'import-document':
            return self.import_document(body)
        if route == 'withdraw':
            row = learning_queue.withdraw(self.store, body['id'], body['revision'])
            return {'status': row['status']}
        with self.guard:
            if self.switching or self.mode == 'stopping' or self.job.get('running'):
                raise ValueError('請等本機工作結束後再操作。')
            if route in ('trash', 'restore', 'purge'):
                return chat_history.change(self.store, body['sid'], route)
            if route == 'new':
                return {'sid': self.store.new_session()}
            if route == 'create-goal':
                from . import issued_text, web_goals
                from .autonomy import create_goal
                file_delivery = body.get('file_delivery', False)
                if (not self.controlled or not {'sid', 'objective'} <= set(body) <=
                        {'sid', 'objective', 'file_delivery', 'parent_stage'} or type(file_delivery) is not bool):
                    raise ValueError('請指定此對話及要保存的目標。')
                sid = chat_history.session_id(body['sid'])
                parent_id = fingerprint = None
                if 'parent_stage' in body:
                    stage = body['parent_stage']
                    if (not isinstance(stage, dict) or set(stage) != {'goal', 'fingerprint'}
                            or not isinstance(stage['fingerprint'], str)
                            or not re.fullmatch('[0-9a-f]{64}', stage['fingerprint'])):
                        raise ValueError('請先查看並選取此對話的上一階段。')
                    parent_id, fingerprint = web_goals.identifier(stage['goal']), stage['fingerprint']
                literal_batch = parent_id is None and issued_text.local_request(body['objective'])
                return {'sid': sid, 'goal': create_goal(self.store, sid, body['objective'], active_session=True,
                    from_chat=literal_batch, file_delivery=literal_batch or file_delivery, parent_id=parent_id,
                    parent_fingerprint=fingerprint)}
            if route == 'supplement-stage-file':
                from . import goal_stage_files, web_goals

                if not self.controlled or set(body) != {'sid', 'goal', 'fingerprint', 'filename', 'content'}:
                    raise ValueError('請先查看這個目標的缺檔問題。')
                sid, gid = chat_history.session_id(body['sid']), web_goals.identifier(body['goal'])
                goal_stage_files.upload(self.store, sid, gid, body['fingerprint'], body['filename'], body['content'])
                return web_goals.read(self.store, sid, gid)
            if route == 'revise-stage-field':
                from . import goal_stage_field_revisions, web_goals

                shared = {'sid', 'goal', 'fingerprint', 'output'}
                replacing = body.get('replace_pending') is True
                if replacing:
                    shared.add('replace_pending')
                if not self.controlled:
                    raise ValueError('請從原交付選擇要修正的欄位及新版來源。')
                selection = sources = types = None
                single_source = shared | {'filename', 'content'}
                if set(body) == shared | {'types'} and isinstance(body['types'], dict):
                    types = body['types']
                elif set(body) == shared | {'sources'} and isinstance(body['sources'], list):
                    sources = body['sources']
                elif set(body) == single_source | {'field'} and isinstance(body['field'], str):
                    selection = body['field']
                elif set(body) == single_source | {'fields'} and isinstance(body['fields'], list):
                    selection = body['fields']
                else:
                    raise ValueError('請從原交付選擇要修正的欄位及新版來源。')
                sid = chat_history.session_id(body['sid'])
                save_revision = (goal_stage_field_revisions.replace_pending if replacing
                                 else goal_stage_field_revisions.prepare)
                gid = save_revision(self.store, sid, web_goals.identifier(body['goal']),
                    body['fingerprint'], selection, body.get('filename'), body.get('content'), body['output'],
                    sources=sources, types=types)
                return web_goals.read(self.store, sid, gid)
            if route == 'withdraw-goal-confirmation':
                from . import web_goals

                if not self.controlled or set(body) != {'sid', 'goal', 'item_id', 'fingerprint'}:
                    raise ValueError('請先選擇同一對話要撤回的答覆。')
                sid = chat_history.session_id(body['sid'])
                return web_goals.withdraw_confirmation(self.store, sid, body['goal'], body['item_id'],
                                                       expected_fingerprint=body['fingerprint'])
            if route == 'recover-delivery-file':
                from . import goal_delivery_recovery, web_goals

                if not self.controlled or set(body) != {'sid', 'goal', 'name', 'fingerprint', 'ticket'}:
                    raise ValueError('請先選擇已核對的單一交付檔案。')
                sid, gid = chat_history.session_id(body['sid']), web_goals.identifier(body['goal'])
                return goal_delivery_recovery.recover(self.store, sid, gid, body['name'], body['fingerprint'], body['ticket'])
            if route in ('run-goal', 'reply-goal'):
                from . import autonomy, goal_guidance, goal_replies, web_goals

                retrying_delivery = route == 'run-goal' and 'delivery_retry' in body
                extra = ('delivery_retry' if retrying_delivery else 'expected_model') if route == 'run-goal' else 'answer'
                scoped_csv = route == 'reply-goal' and body.get('scoped_csv') is True
                manifest_update = route == 'reply-goal' and body.get('manifest_update') is True
                work_guidance = route == 'reply-goal' and body.get('work_guidance') is True
                required = {'sid', 'goal', 'fingerprint', extra}
                if scoped_csv:
                    required.add('scoped_csv')
                if manifest_update:
                    required.add('manifest_update')
                if work_guidance:
                    required.add('work_guidance')
                if not self.controlled or set(body) != required or sum((scoped_csv, manifest_update, work_guidance)) > 1:
                    raise ValueError('請先在對話選定要操作的目標。')
                sid = chat_history.session_id(body['sid'])
                gid = web_goals.identifier(body['goal'])
                current = web_goals.read(self.store, sid, gid)
                answer = body.get('answer')
                supplement = (isinstance(answer, str) and re.match(r'補件\s*\[D', answer.strip(), re.I) is not None)
                if current['fingerprint'] != body['fingerprint']:
                    if supplement:
                        raise StaleGuidance('目標或來源已變更，請重新核對補件。')
                    if route == 'reply-goal':
                        raise StaleReply('目標或參考來源已變更，請重新核對，原輸入仍保留。')
                    raise ValueError('目標或參考來源已變更，請重新讀取。')
                if route == 'reply-goal':
                    if work_guidance:
                        if not current['can_add_guidance']:
                            raise ValueError('請先查看目前可補充或更正的工作。')
                        goal_guidance.save(self.store, sid, gid, answer, expected_fingerprint=body['fingerprint'], active_session=True)
                        return web_goals.read(self.store, sid, gid)
                    if manifest_update:
                        if not current['can_edit_delivery_manifest']:
                            raise ValueError('請先查看目前可修改的交付清單。')
                        goal_guidance.save(self.store, sid, gid, answer, expected_fingerprint=body['fingerprint'],
                                           active_session=True, manifest_only=True)
                        return web_goals.read(self.store, sid, gid)
                    if scoped_csv:
                        if not current['can_correct_scoped_csv']:
                            raise ValueError('請先查看同一目標下待更正的 CSV 草稿。')
                        goal_guidance.save(self.store, sid, gid, answer, expected_fingerprint=body['fingerprint'],
                                           active_session=True, scoped_csv_only=True)
                        return web_goals.read(self.store, sid, gid)
                    if supplement:
                        goal_guidance.save(self.store, sid, gid, answer, expected_fingerprint=body['fingerprint'],
                                           active_session=True, supplement_only=True)
                        return web_goals.read(self.store, sid, gid)
                    goal_replies.save(self.store, sid, gid, body['answer'], expected_fingerprint=body['fingerprint'],
                                      active_session=True)
                    return web_goals.read(self.store, sid, gid)
                if retrying_delivery:
                    retry = current['delivery_retry']
                    if retry is None or retry != body['delivery_retry']:
                        raise ValueError('交付紀錄或來源已變更，請重新查看目標。')
                    return self.start('goal', lambda cancel, progress: autonomy.run_goal(
                        self.store, sid, gid, None, cancel=cancel, expected_fingerprint=current['fingerprint'],
                        delivery_retry=retry, progress=lambda _step: progress('goal_work')),
                        sid=sid, goal_id=gid, local_lookup=True)
                local_revision = bool(current['literal_batch'] or current['field_revision'])
                if not current['can_run'] or (not local_revision and body['expected_model'] != self.model_state()):
                    raise ValueError('目前狀態無法開始，請重新核對目標與所選模型。')

                def run(cancel, progress):
                    if not local_revision:
                        require_web_model('chat')
                    engine = web_goals.LocalRevisionEngine() if local_revision else self.engine
                    return autonomy.run_goal(self.store, sid, gid, engine, cancel=cancel,
                                             expected_fingerprint=current['fingerprint'],
                                             progress=lambda _step: progress('goal_work'))

                return self.start('goal', run, sid=sid, goal_id=gid, local_lookup=local_revision)
            if route == 'export-game-project':
                if not self.controlled or set(body) != {'sid', 'message_id'}:
                    raise ValueError('請從網頁選擇要保存的遊戲。')
                return web_game_export.export_project(self.store, body['sid'], body['message_id'])
            if route == 'select':
                if 'expected_model' in body and body['expected_model'] != self.model_state():
                    raise ValueError('其他分頁已變更模型。請核對頁首後再選用。')
                if 'model' not in body and 'id' not in body:
                    raise ValueError('請選擇模型。')
                if 'model' in body and body.get('id') is not None:
                    raise ValueError('每次只能選擇一個模型版本。')
                self.set_engine(body.get('model', ALIAS), body.get('id'), persist=True)
                self.warning = ''
                return {'model': self.engine.display_name, 'selection': self.model_state()}
            if route == 'create-improvement-preview':
                from . import evolution, evolution_preview

                if not self.controlled or self.mode != 'chat':
                    raise ModelPowerRequired('請先在 IIS 網頁打開「使用模型」。')
                provided, holdout = evolution_preview.web_examples(body)
                if body['expected_model'] != self.model_state():
                    raise ValueError('其他分頁已變更模型。請核對頁首後再建立試跑。')
                self.require_saved_model()
                if self.batch is not None:
                    qwen27_learning.available_candidate(self.store, self.batch)
                web_engine = self.driver.engine

                def preview(cancel, progress):
                    require_web_model('chat')
                    engine = SimpleNamespace(describe=web_engine.describe, answer=web_engine.answer_raw)
                    return evolution.improve('改善回答長度的辨識', root=self.improvement_root, engine=engine,
                                             cancel=cancel, progress=progress, acceptance=provided, holdout=holdout,
                                             local_style=True, preview=True)

                return self.start('improvement', preview)
            if route == 'apply-improvement-preview':
                from . import evolution_preview

                if (set(body) != {'id', 'fingerprint'} or not isinstance(body['id'], str)
                        or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[a-f0-9]{8}', body['id'])
                        or not isinstance(body['fingerprint'], str)
                        or not re.fullmatch(r'[a-f0-9]{64}', body['fingerprint'])):
                    raise ValueError('請選擇並核對試跑差異。')
                return self.start('improvement', lambda cancel, progress: evolution_preview.apply_preview(
                    body['id'], body['fingerprint'], root=self.improvement_root, cancel=cancel, progress=progress
                ), local_lookup=True)
            if route in ('ask', 'retry'):
                if not self.controlled or self.mode not in ('off', 'chat'):
                    raise ValueError('請先打開使用模型開關。')
                zero_model_tokens = body.get('zero_model_tokens', False)
                if type(zero_model_tokens) is not bool or (route == 'retry' and 'zero_model_tokens' in body):
                    raise ValueError('本輪 0 模型 tokens 只適用於新訊息。')
                local_lookup = self.mode == 'off' or zero_model_tokens
                sid = body['sid']
                self.require_session(sid)
                question = body.get('question')
                submission = None
                expected_run = None
                before = None
                quantity_parent = None
                named_parent = None
                if route == 'retry':
                    expected_run = body.get('expected_run_id')
                    if not isinstance(expected_run, str) or not re.fullmatch(r'[0-9a-f]{32}', expected_run):
                        raise answer_runs.RetryConflict('請重新載入對話，核對要重試的問題。')
                    target = answer_runs.retry_target(self.store, sid, expected_id=expected_run)
                    question, before = target['question'], target['user_message_id']
                    quantity_parent = target.get('quantity_parent')
                    named_parent = target.get('named_confirmation_parent')
                    local_lookup = local_lookup or target.get('paired_handoff_opening', False)
                else:
                    learning_queue.text(question, MAX_QUESTION_CHARS, '問題')
                    normalized_question = question.strip()
                    if confirmed_source_chat.natural_quantity_followup(normalized_question):
                        with self.store.connect() as db:
                            value_parent, choice_parent = confirmed_source_chat.quantity_parents(db, sid)
                        quantity_parent = choice_parent if confirmed_source_chat.is_all_subjects_reply(normalized_question) else value_parent
                repair_upload = body.get('document_repair_upload')
                if 'document_repair_upload' in body and (
                        route != 'ask' or not confirmed_source_chat.natural_repair_request(question.strip())
                        or type(repair_upload) is not int or not 0 < repair_upload < 2**63):
                    raise ValueError('請核對目前對話剛匯入的補件文件。')
                if 'expected_named_confirmation' in body:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        selection = confirmed_answer_read.named_parent(db, sid)
                        if route != 'ask' or selection is None or body['expected_named_confirmation'] != str(selection[0]):
                            raise ValueError(confirmed_answer_read.NAMED_PARENT_CHANGED)
                        if not confirmed_answer_read.named_reply(db, selection[1], question.strip()):
                            if selection[1]['policy'] in (schedule_lookup.POLICY, schedule_intent.POLICY):
                                raise ValueError('請回覆能唯一核對的日期、時間或上一則列出的定案編號。')
                            raise ValueError(confirmed_answer_read.NAMED_PARENT_CHANGED)
                    named_parent = selection[0]
                expected_intent = None
                if 'expected_schedule_intent' in body:
                    parsed = schedule_intent.parse(question.strip()) if route == 'ask' else None
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        intent_parent = schedule_intent.anchor(db, sid, keep_time=bool(parsed and parsed.get('keep_time')))
                    if not parsed or not intent_parent or body['expected_schedule_intent'] != str(intent_parent['answer']):
                        raise ValueError(schedule_intent.SOURCE_CHANGED)
                    expected_intent = intent_parent['answer']
                current_field_parent = None
                field_request = question.strip()
                numbered_plan = None
                if (route == 'ask' and numbered_handoff.matches(field_request)
                        or route == 'retry' and numbered_handoff.FIELD in target):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        numbered_plan = numbered_handoff.capture(db, sid, field_request, before or 2**63 - 1)
                    if route == 'retry' and numbered_plan != target[numbered_handoff.FIELD]:
                        raise ValueError(numbered_handoff.STALE)
                if 'expected_numbered_handoff' in body and (
                    route != 'ask' or numbered_plan is None or numbered_plan['parent'] is None
                    or body['expected_numbered_handoff'] != str(numbered_plan['parent'])
                ):
                    raise ValueError(numbered_handoff.STALE)
                ability_review = web_ability_review.references(field_request) is not None
                cost_plan = None
                cost_question = web_capabilities.cost_followup(field_request)
                if cost_question:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        cost_plan = web_capabilities.capture_cost_followup(db, sid, before or 2**63 - 1, field_request)
                if 'expected_coding_help_parent' in body and (
                    route != 'ask' or not cost_question
                    or body['expected_coding_help_parent'] != (str(cost_plan['parent']) if cost_plan else None)
                ):
                    raise ValueError(web_capabilities.COST_SOURCE_CHANGED)
                if cost_question and cost_plan is None and local_lookup:
                    raise ValueError(web_capabilities.COST_SCOPE_REQUIRED)
                local_lookup = local_lookup or cost_plan is not None or ability_review
                provenance = None
                if web_answer_read.pinned_request(field_request):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        provenance = web_answer_read.capture(db, sid, before or 2**63 - 1, field_request)
                    local_lookup = True
                if 'expected_answer_read_parent' in body and (
                    route != 'ask' or provenance is None or 'parent_message_id' not in provenance
                    or body['expected_answer_read_parent'] != str(provenance['parent_message_id'])
                ):
                    raise ValueError(web_answer_read.UNAVAILABLE)
                paired_handoff_opening = local_lookup and current_handoff_context.requested_fields(field_request) is not None
                if paired_handoff_opening:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        if current_handoff_context.capture_local(db, sid, field_request, before or 2**63 - 1) is None:
                            raise ValueError(current_handoff_context.UNVERIFIED)
                if paired_handoff_export.source(field_request):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        if paired_handoff_export.capture(db, sid, field_request, before or 2**63 - 1) is None:
                            raise ValueError(paired_handoff_export.error(field_request))
                if current_chat_field.named_revision(field_request):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        current_chat_field.capture_named_revision(db, sid, field_request, before or 2**63 - 1)
                if update_policy := current_chat_field.update_policy(field_request):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        prepared = current_chat_field.capture_update(db, sid, field_request, before or 2**63 - 1, update_policy)
                        if prepared is None and update_policy == current_chat_field.JSON_REPLY_POLICY:
                            prepared = current_handoff_reply.capture(db, sid, field_request, before or 2**63 - 1)
                    if prepared is not None:
                        current_field_parent = prepared['anchor']['answer']
                    if route == 'retry' and target.get('current_field_reply_parent') not in (None, current_field_parent):
                        raise ValueError(current_chat_field.PARENT_CHANGED)
                elif current_chat_field.followup_field(field_request) is not None:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        current_field = current_chat_field.anchor(db, sid, before or 2**63 - 1)
                    if current_field is not None:
                        current_field_parent = current_field['answer']
                if 'expected_current_field' in body and (
                    route != 'ask' or current_field_parent is None
                    or body['expected_current_field'] != str(current_field_parent)
                ):
                    raise ValueError(current_chat_field.PARENT_CHANGED)
                line_choice_parent = None
                if current_line_delivery.continuation_request(field_request):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        line_choice = current_line_delivery.pending_choice(
                            db, sid, before or 2**63 - 1, request=field_request)
                    if line_choice is not None:
                        line_choice_parent = line_choice[0]
                if 'expected_line_choice' in body and (
                    route != 'ask' or line_choice_parent is None or body['expected_line_choice'] != str(line_choice_parent)
                ):
                    raise ValueError(current_line_delivery.PARENT_CHANGED)
                if route == 'retry' and target.get('line_choice_parent') not in (None, line_choice_parent):
                    raise ValueError(current_line_delivery.PARENT_CHANGED)
                personal_format_parent = None
                if format_reply := personal_format_delivery.reply(field_request):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        format_pending = personal_format_delivery.pending(
                            db, sid, before or 2**63 - 1, request=field_request)
                        if (format_pending is not None and format_reply.position is not None
                                and not personal_format_delivery.choices_current(db, sid, format_pending)):
                            raise ValueError(personal_format_delivery.CHOICES_CHANGED)
                        if (format_pending is None and format_reply.position is not None
                                and personal_format_delivery.pending(db, sid, before or 2**63 - 1)):
                            raise ValueError('這則追問沒有這個選項。請核對編號及範圍後再回覆。')
                    if format_pending is not None:
                        personal_format_parent = format_pending[0]
                if 'expected_personal_format' in body and (
                    route != 'ask' or personal_format_parent is None
                    or body['expected_personal_format'] != str(personal_format_parent)
                ):
                    raise ValueError(personal_format_delivery.PARENT_CHANGED)
                if route == 'retry' and target.get('personal_format_reply_parent') not in (None, personal_format_parent):
                    raise ValueError(personal_format_delivery.PARENT_CHANGED)
                local_work_parent = None
                if work_delivery.matches_local_reply(question):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        local_work = work_delivery.local_reply_parent(db, sid, question, before=before or 2**63 - 1)
                    if local_work is not None:
                        local_work_parent = local_work[0]
                if 'expected_local_work_parent' in body and (
                    route != 'ask' or local_work_parent is None or body['expected_local_work_parent'] != str(local_work_parent)
                ):
                    raise ValueError(work_delivery.PARENT_CHANGED)
                json_request = confirmed_json_delivery.request(question.strip())
                json_parent = None
                if confirmed_json_delivery.followup(question.strip()):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        source = confirmed_json_delivery.anchor(db, sid, before if before is not None else 2**63 - 1)
                    json_parent = source[0] if source else None
                if 'expected_confirmed_json' in body and (
                    route != 'ask' or json_parent is None or body['expected_confirmed_json'] != str(json_parent)
                ):
                    raise ValueError(confirmed_json_delivery.SOURCE_ERROR)
                json_lookup = bool(json_request or json_parent is not None)
                handoff_parent = None
                if document_handoff_choice.request(question.strip()):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        parent = document_handoff_choice.resolve(
                            db, sid, question.strip(), before if before is not None else document_handoff_choice.MAX_ID)
                    handoff_parent = parent[0] if parent is not None else None
                if 'expected_handoff_parent' in body and (
                    route != 'ask' or handoff_parent is None or body['expected_handoff_parent'] != str(handoff_parent)
                ):
                    raise ValueError(document_handoff_choice.PARENT_CHANGED)
                batch_parent = None
                if batch_choice_read.reply(question.strip()):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        parent = batch_choice_read.resolve(db, sid, question.strip(), before or batch_choice_read.MAX_ID)
                    batch_parent = parent[0] if parent else None
                if 'expected_batch_parent' in body and (
                    route != 'ask' or batch_parent is None or body['expected_batch_parent'] != str(batch_parent)
                ):
                    raise ValueError(batch_choice_read.PARENT_CHANGED)
                if approval_replenishment.matches(question.strip()):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        approval_replenishment.validate_reference(db, sid, question.strip(), before or 2**63 - 1)
                approval_parent = None
                if approval_ledger.reply(question.strip()) is not None:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        boundary = before or 2**63 - 1
                        parent = approval_ledger.anchor(db, sid, boundary)
                        if parent:
                            approval_parent = parent[0]
                            if 'expected_approval_parent' in body and body['expected_approval_parent'] != str(approval_parent):
                                raise ValueError(approval_ledger.PARENT_CHANGED)
                            approval_ledger.capture(db, sid, question.strip(), before=boundary,
                                                    expected_parent=approval_parent)
                if 'expected_approval_parent' in body and (
                    route != 'ask' or approval_parent is None or body['expected_approval_parent'] != str(approval_parent)
                ):
                    raise ValueError(approval_ledger.PARENT_CHANGED)
                if 'expected_document_quantity' in body and (
                    route != 'ask' or quantity_parent is None or body['expected_document_quantity'] != str(quantity_parent)
                ):
                    raise ValueError('上一則文件數值答覆已變更，請重新載入對話後核對來源。')
                scenario_search = None
                if document_calculation.matches_scenario_selection(question):
                    with self.store.connect() as db:
                        scenario_search = document_calculation.scenario_search_id(db, sid, before)
                if 'expected_scenario_search' in body and (
                    route != 'ask' or scenario_search is None or body['expected_scenario_search'] != str(scenario_search)
                ):
                    raise ValueError('文件試算清單已變更，請重新查詢後再選擇。')
                formal_pending = None
                if mixed_trial.pending_quantity(question):
                    with self.store.connect() as db:
                        formal_pending = document_calculation.formal_pending_state(db, sid, before)
                if 'expected_formal_pending' in body:
                    parent = None if not formal_pending or formal_pending['id'] is None else str(formal_pending['id'])
                    if route != 'ask' or formal_pending is None or body['expected_formal_pending'] != parent:
                        raise ValueError(mixed_trial.PENDING_CHANGED)
                tool_source = None
                if web_tool_continue.parse(question) is not None:
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        tool_source = web_tool_continue.resolve(db, sid, question, before=before)
                if 'expected_tool_source' in body and (
                    route != 'ask' or tool_source is None or body['expected_tool_source'] != str(tool_source[0])
                ):
                    raise ValueError('待補的工具工作已變更，請重新載入對話。')
                local_handoff = None
                if route == 'ask' or target.get(scoped_handoff_table.FIELD) is True:
                    local_handoff = scoped_handoff_table.prepare(self.driver, sid, question.strip(), before)
                    if route == 'retry' and local_handoff is None:
                        raise ValueError('交接所需的原話已變更，請核對後重新送出。')
                if scoped_handoff_table.is_published_revision(question.strip()) and local_handoff is None:
                    raise ValueError(scoped_handoff_table.REVISION_UNAVAILABLE)
                if 'expected_scoped_handoff_parent' in body and (
                    route != 'ask' or local_handoff is None or local_handoff[2] is None
                    or body['expected_scoped_handoff_parent'] != str(local_handoff[2])
                ):
                    raise ValueError('交接的待補欄位已變更，請重新載入對話。')
                resource_plan = None
                if route == 'ask' or resource_planning.FIELD in target:
                    text = question.strip()
                    if (resource_planning.opening(text) is not None or resource_planning.reply(text) is not None
                            or resource_planning.is_revision(text) or resource_planning.named_reply(text) is not None):
                        with self.store.connect() as db:
                            db.execute('BEGIN')
                            previous = target.get(resource_planning.FIELD) if route == 'retry' else None
                            schema = previous.get('schema') if isinstance(previous, dict) else None
                            resource_plan = resource_planning.capture(db, sid, text, before or 2**63 - 1, schema=schema)
                    if route == 'retry' and (resource_plan is None or resource_plan != target[resource_planning.FIELD]):
                        raise ValueError(resource_planning.STALE)
                if 'expected_resource_plan' in body and (
                    route != 'ask' or resource_plan is None or resource_plan['parent'] is None
                    or body['expected_resource_plan'] != str(resource_plan['parent'])
                ):
                    raise ValueError(resource_planning.STALE)
                revised_permission = None
                if (route == 'ask' and permission_revision.request(question.strip()) is not None
                        or route == 'retry' and permission_revision.FIELD in target):
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        revised_permission = permission_revision.capture(db, sid, question.strip(), before or 2**63 - 1)
                    if route == 'retry' and (revised_permission is None or revised_permission != target[permission_revision.FIELD]):
                        raise ValueError(permission_revision.STALE)
                if 'expected_permission_revision' in body and (
                    route != 'ask' or revised_permission is None or body['expected_permission_revision'] != str(revised_permission['parent'])
                ):
                    raise ValueError(permission_revision.STALE)
                setting_lookup = setting_followup.accepts(self.store, sid, question.strip(), before or 2**63 - 1)
                setting_parent = None
                if 'expected_setting_parent' in body:
                    expected = body['expected_setting_parent']
                    if (route != 'ask' or not setting_lookup or not setting_followup.reply_owner(question.strip())
                            or not isinstance(expected, str) or not re.fullmatch(r'[1-9][0-9]{0,18}', expected)):
                        raise ValueError(setting_followup.PARENT_CHANGED)
                    setting_parent = int(expected)
                    with self.store.connect() as db:
                        db.execute('BEGIN')
                        selected = setting_followup.pending(db, sid, 2**63 - 1)
                    if selected is None or selected[0] != setting_parent:
                        raise ValueError(setting_followup.PARENT_CHANGED)
                current_field_handoff = current_chat_field.accepts_structured(
                    self.store, sid, question.strip(), before or 2**63 - 1)
                current_line = current_line_delivery.accepts(
                    self.store, sid, question.strip(), before or 2**63 - 1)
                if not current_field_handoff:
                    field_read_policy = current_chat_field.structured_read_policy(question.strip())
                    if field_read_policy in (current_chat_field.REISSUE_REVISION_POLICY,
                                             current_chat_field.REISSUE_MULTI_REVISION_POLICY,
                                             current_chat_field.REISSUE_MIXED_EDITS_POLICY):
                        raise ValueError('無法核對這次更正及重發。請確認交接編號、完整工作名稱和欄位，或補上其他欄位的原話。')
                    if field_read_policy == current_chat_field.REISSUE_POLICY:
                        if current_chat_field.reissue_source(question.strip()) is not None:
                            raise ValueError('無法核對指定的交接或最新原話。請核對這段對話的原回答編號或補上原話。')
                        raise ValueError('無法核對這段對話的交接格式或最新原話。請確認交接的完整名稱或補上原話。')
                    if field_read_policy == current_chat_field.SUMMARY_RESUME_CHANGE_POLICY:
                        if current_chat_field.resume_change(question.strip()) is None:
                            raise ValueError('請明確說明要更正的欄位和確定的新值，再匯出交接 CSV。')
                        raise ValueError('無法核對這段對話的交接與要更正的欄位。請確認完整名稱和原摘要中的欄名。')
                    if field_read_policy == current_chat_field.SUMMARY_RESUME_WITHDRAWAL_POLICY:
                        raise ValueError('無法核對這段對話的交接與要撤回的欄位。請確認完整名稱和原摘要中的欄名。')
                    if field_read_policy == current_chat_field.SUMMARY_RESUME_POLICY:
                        raise ValueError('無法核對這段對話中該名稱的交接摘要或最新原話。請確認完整名稱，或補上明確紀錄。')
                    if local_lookup and field_read_policy:
                        raise ValueError('這些欄位的原話無法完整核對。可補上明確紀錄，或打開使用模型開關並解除本輪 0 模型 tokens。')
                local_lookup = (local_lookup or current_field_handoff or current_line or setting_lookup or approval_ledger.matches(question.strip())
                                or named_setting_read.matches(question.strip())
                                or approval_parent is not None
                                or scenario_search is not None or tool_source is not None
                                or schedule_lookup.accepts(self.store, sid, question.strip(), before or 2**63 - 1)
                                or schedule_intent.accepts(self.store, sid, question.strip(), before or 2**63 - 1)
                                or schedule_add.parse(question.strip()) is not None
                                or named_parent is not None or handoff_parent is not None
                                or current_field_parent is not None or personal_format_parent is not None
                                or json_lookup or local_work_parent is not None or local_handoff is not None or resource_plan is not None
                                or revised_permission is not None or numbered_plan is not None
                                or confirmed_answer_read.conversation_question(question.strip()) is not None
                                or confirmed_answer_read.independent_lookup(question.strip())
                                or previous_reply.numbered_copy_matches(question, store=self.store, sid=sid,
                                                                       before=before or 2**63 - 1)
                                or chat_message_compare.matches(question, store=self.store, sid=sid,
                                                                before=before or 2**63 - 1)
                                or project_history.requested_count(question) is not None
                                or github_public.requested_count(question) is not None
                                or github_review.requested_listing(question) is not None
                                or github_source.requested_source(question) is not None
                                or github_followup.request(question) is not None
                                or github_change.request(question) is not None
                                or github_change_diff.request(question) is not None
                                or project_sync.matches(question)
                                or project_source.requested_source(question) is not None
                                or web_capabilities.requested_topic(question) is not None
                                or web_learning_status.matches(question)
                                or web_exact_tools.plan(question) is not None
                                or web_game.plan(question) is not None
                                or web_game_revision.parse(question) is not None
                                or quantity_parent is not None)
                if (not local_lookup or ability_review) and 'expected_model' in body and body['expected_model'] != self.model_state():
                    raise ValueError('其他分頁已變更模型。請核對頁首後再送出。')
                if not local_lookup and self.batch is not None:
                    self.require_saved_model()
                    qwen27_learning.available_candidate(self.store, self.batch)
                is_lookup = (scenario_search is not None or formal_pending is not None or tool_source is not None or named_parent is not None
                             or current_field_parent is not None or personal_format_parent is not None or current_field_handoff or current_line
                             or handoff_parent is not None or batch_parent is not None or approval_parent is not None
                             or json_lookup or local_work_parent is not None or local_handoff is not None or resource_plan is not None
                             or paired_handoff_opening or cost_plan is not None
                             or revised_permission is not None or numbered_plan is not None
                             or is_local_chat_lookup(question, store=self.store, sid=sid, before=before or 2**63 - 1)
                             or (local_lookup and (confirmed_source_chat.local_document_request(question.strip())
                                 or confirmed_source_chat.prose_lookup(question.strip(), quantity_parent=quantity_parent))))
                if local_lookup and not is_lookup and scoped_handoff_table.possible_opening(question.strip()):
                    raise ValueError('交接的原話無法逐欄核對。可補上明確紀錄，或打開使用模型開關並解除本輪 0 模型 tokens 後再送出。')
                if local_lookup and not is_lookup and current_line_delivery.contract(
                        question.strip(), policy=current_line_delivery.SHORTHAND_POLICY):
                    raise ValueError('交接欄位缺少可核對的正式原話。可補上紀錄，或開啟使用模型並解除本輪 0 模型 tokens。')
                if zero_model_tokens and not (
                    is_lookup or possible_short_web_reply(question)
                    or confirmed_answer_read.find_repeat(self.store, sid, question.strip())
                ):
                    raise ValueError('本輪限 0 模型 tokens。可計算明寫的算式或指定文件行的數值，也可查閱本機 Git 提交、已保存的回答、語氣及文件。')
                if local_lookup and not zero_model_tokens and not is_lookup:
                    raise ValueError('請先打開使用模型開關。關閉時可查閱本機 Git 提交、已確認答案和文件，也可做精確計算。')
                if route == 'ask' and 'draft_revision' in body:
                    snapshot = self.draft(sid)
                    revision = body['draft_revision']
                    if type(revision) is not int or revision < 1 or snapshot['revision'] != revision or snapshot['content'].strip() != question.strip():
                        raise chat_drafts.DraftConflict('草稿或送出內容已變更，請先核對草稿。')
                    submission = chat_drafts.submission(snapshot)
                driver = self.driver

                def answer(cancel, progress):
                    report_chat_stage('chat_context')
                    if numbered_plan is not None:
                        return numbered_handoff.deliver(self.store, sid, numbered_plan, cancel, submission,
                                                       retry=target if route == 'retry' else None)
                    if ability_review:
                        return driver.read_ability_review(sid, field_request, cancel,
                                                          retry=target if route == 'retry' else None, draft=submission)
                    if cost_plan is not None:
                        return driver.read_web_capability(sid, field_request, cost_plan, cancel,
                                                          retry=target if route == 'retry' else None, draft=submission)
                    if provenance is not None:
                        return driver.read_answer_provenance(sid, field_request, provenance, cancel,
                                                             retry=target if route == 'retry' else None, draft=submission)
                    if personal_format_parent is not None:
                        return driver.ask_confirmed_field(sid, question.strip(), None, cancel,
                                                          retry=target if route == 'retry' else None, draft=submission,
                                                          personal_format_reply_parent=personal_format_parent)
                    if revised_permission is not None:
                        from .context import make_context
                        text = question.strip()
                        context = make_context(text, [], [])
                        context.update(response_mode=permission_revision.MODE, documents={'catalog': [], 'excerpts': []})
                        context[permission_revision.FIELD] = revised_permission
                        return permission_revision.deliver(self.store, sid, text, context, cancel, submission,
                                                           retry=target if route == 'retry' else None)
                    if local_handoff is not None:
                        context, text, _ = local_handoff
                        return scoped_handoff_table.deliver(self.store, sid, context, text, cancel, submission,
                                                            retry=target if route == 'retry' else None)
                    if resource_plan is not None:
                        from .context import make_context
                        text = question.strip()
                        context = make_context(text, [], [])
                        context.update(response_mode=resource_planning.MODE, documents={'catalog': [], 'excerpts': []})
                        context[resource_planning.FIELD] = resource_plan
                        return resource_planning.deliver(self.store, sid, text, context, cancel, submission,
                                                         retry=target if route == 'retry' else None)
                    if local_work_parent is not None:
                        return driver.continue_verified_work(sid, question.strip(), local_work_parent, cancel,
                                                             retry=target if route == 'retry' else None, draft=submission)
                    if batch_parent is not None:
                        return driver.read_batch(sid, question.strip(), cancel, parent=batch_parent,
                                                 retry=target if route == 'retry' else None, draft=submission)
                    if approval_parent is not None:
                        return driver.read_approval(sid, question.strip(), cancel, parent=approval_parent,
                                                    retry=target if route == 'retry' else None, draft=submission)
                    if handoff_parent is not None:
                        return driver.continue_document_handoff(sid, question.strip(), handoff_parent, cancel,
                                                               retry=target if route == 'retry' else None, draft=submission)
                    if json_lookup:
                        return driver.ask_confirmed_json(sid, question.strip(), json_parent, cancel,
                                                         retry=target if route == 'retry' else None, draft=submission)
                    if paired_handoff_opening or any(parent is not None for parent in (
                        named_parent, expected_intent, current_field_parent, line_choice_parent
                    )):
                        return driver.ask_confirmed_field(sid, question.strip(), named_parent, cancel,
                                                          retry=target if route == 'retry' else None, draft=submission,
                                                          schedule_parent=expected_intent,
                                                          current_field_parent=current_field_parent,
                                                          line_choice_parent=line_choice_parent)
                    if tool_source is not None:
                        return driver.complete_tool_reply(sid, question, tool_source, cancel,
                                                          retry=target if route == 'retry' else None, draft=submission)
                    if route == 'ask':
                        if formal_pending is not None:
                            return driver.ask(sid, question, cancel, draft=submission,
                                              expected_formal_pending=formal_pending)
                        if quantity_parent is not None:
                            return driver.ask(sid, question, cancel, draft=submission, confirmed_source_parent=quantity_parent)
                        if scenario_search is not None:
                            return driver.ask(sid, question, cancel, draft=submission,
                                              expected_scenario_search=scenario_search)
                        return driver.ask(sid, question, cancel, draft=submission, expected_setting_parent=setting_parent,
                                          repair_upload=repair_upload)
                    return driver.retry(sid, cancel, expected_run_id=expected_run)

                return self.start('chat', answer, sid=sid, draft=submission, local_lookup=local_lookup)
        raise ValueError('找不到本機操作。')

    def close(self):
        with self.guard:
            self._closing = True
            try:
                if self._read_power() is not None:
                    self._write_power('stopping')
            except (sqlite3.Error, ValueError):
                self._sql_stop_pending = True
            self._power_permit = None
            worker, task = self.worker, self.model_task
        self._stop_model_work(worker, task, timeout=30)
        with self.guard:
            if self._read_power() is not None:
                self._write_power('off')
            else:
                self._sql_stop_pending = False


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, status, body, kind):
        self.send_response(status)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy',
                         "default-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        try:
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            self.close_connection = True

    def json(self, value, status=HTTPStatus.OK):
        self.send(status, json.dumps(value, ensure_ascii=False).encode('utf-8'), 'application/json')

    def authorized(self):
        return secrets.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + self.server.key)

    def do_GET(self):
        self.handle_route(post=False)

    def do_POST(self):
        self.handle_route(post=True)

    def handle_route(self, *, post):
        if self.headers.get('Host') != self.server.authority:
            return self.json({'error': '此服務只接受桌面視窗的本機位址。'}, HTTPStatus.FORBIDDEN)
        url = urlsplit(self.path)
        if not post and url.path in FILES and not url.query:
            filename, kind = FILES[url.path]
            return self.send(HTTPStatus.OK, (STATIC / filename).read_bytes(), kind)
        if not url.path.startswith('/api/') or not self.authorized():
            return self.json({'error': '請從個人助理的啟動程式開啟視窗。'}, HTTPStatus.UNAUTHORIZED)
        route = url.path[5:]
        state = self.server.app
        try:
            if post:
                if self.headers.get('Origin') != self.server.address:
                    return self.json({'error': '無法核對本機視窗來源。'}, HTTPStatus.FORBIDDEN)
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError('操作只接受 JSON。')
                size = int(self.headers.get('Content-Length', 0))
                limits = {'draft': MAX_DRAFT_BODY, 'import-document': MAX_DOCUMENT_IMPORT_BODY}
                limit = limits.get(route, MAX_BODY)
                if not 1 <= size <= limit:
                    raise ValueError('本機請求大小不符。')
                self.connection.settimeout(5)
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('本機請求必須是 JSON 物件。')
                return self.json(state.dispatch(route, body))
            if route == 'view':
                arguments = parse_qs(url.query, keep_blank_values=True)
                if 'work_document' in arguments:
                    if set(arguments) != {'sid', 'work_document'} or any(len(item) != 1 for item in arguments.values()):
                        raise ValueError('請指定同一對話中的工作單回答。')
                    return self.json(state.work_document(arguments['sid'][0], arguments['work_document'][0]))
                return self.json(state.view(arguments.get('sid', [None])[0], before=arguments.get('before', [None])[0]))
            if route == 'message-lines':
                args = parse_qs(url.query, keep_blank_values=True, max_num_fields=3)
                if (set(args) != {'sid', 'message_id', 'start'} or any(len(values) != 1 for values in args.values())
                        or not re.fullmatch(r'[1-9][0-9]{0,18}', args['message_id'][0])
                        or not re.fullmatch(r'[1-9][0-9]{0,5}', args['start'][0])):
                    raise ValueError('請指定同一對話的訊息編號和起始行。')
                return self.json(state.message_lines(args['sid'][0], int(args['message_id'][0]), int(args['start'][0])))
            if route == 'documents':
                args = parse_qs(url.query, keep_blank_values=True)
                if set(args) != {'sid'} or len(args['sid']) != 1:
                    raise ValueError('請選擇一段對話以查閱文件清單。')
                return self.json(state.documents(args['sid'][0]))
            if route == 'document-line' and state.controlled:
                args = parse_qs(url.query, keep_blank_values=True, max_num_fields=6)
                required = {'sid', 'document_id', 'line_number', 'start_char', 'version'}
                if not required <= args.keys() <= (required | {'stop_char'}) or any(len(row) != 1 for row in args.values()):
                    raise ValueError('請指定同一文件版本、行號、起始字元與選用的結束字元。')
                fields = {'document_id', 'line_number', 'start_char'}
                numbers = {key: args[key][0] for key in fields | (args.keys() & {'stop_char'})}
                if any(not re.fullmatch(r'[1-9][0-9]{0,11}', value) for value in numbers.values()):
                    raise ValueError('文件編號、行號與字元位置須為正整數。')
                stop = int(numbers['stop_char']) if 'stop_char' in numbers else None
                return self.json(state.document_line(args['sid'][0], {key: int(numbers[key]) for key in fields},
                                                     args['version'][0], stop))
            if route == 'goals' and state.controlled:
                from .autonomy import goals
                args = parse_qs(url.query, keep_blank_values=True)
                if set(args) != {'sid'} or len(args['sid']) != 1:
                    raise ValueError('請選擇要查閱目標的對話。')
                sid = chat_history.session_id(args['sid'][0])
                return self.json({'sid': sid, 'goals': goals(state.store, sid, limit=24, active_session=True)})
            if route == 'goal' and state.controlled:
                from . import web_goals
                args = parse_qs(url.query, keep_blank_values=True)
                download_fields = {'sid', 'goal', 'name', 'sha256'}
                if set(args) in (download_fields, download_fields | {'stage'}) and all(len(values) == 1 for values in args.values()):
                    if 'stage' in args and args['stage'][0] != 'previous':
                        raise ValueError('請選擇目前或直接上一階段的成果檔案。')
                    sid = chat_history.session_id(args['sid'][0])
                    return self.json(web_goals.download(state.store, sid, args['goal'][0], args['name'][0],
                                                        args['sha256'][0], previous_stage='stage' in args))
                if set(args) != {'sid', 'goal'} or any(len(values) != 1 for values in args.values()):
                    raise ValueError('請選擇要查閱的目標。')
                return self.json(web_goals.read(state.store, chat_history.session_id(args['sid'][0]), args['goal'][0]))
            if route == 'draft':
                return self.json(state.draft(parse_qs(url.query).get('sid', [None])[0]))
            if route == 'learn-draft' and not url.query:
                return self.json(learning_draft.get(state.store))
            if route == 'profile' and not url.query:
                return self.json({'profile': companion_profile.get_profile(state.store),
                                  'options': companion_profile.OPTIONS, 'defaults': companion_profile.DEFAULTS})
            if route == 'game-html':
                args = parse_qs(url.query)
                if (set(args) != {'sid', 'message_id'} or any(len(values) != 1 for values in args.values())
                        or not re.fullmatch(r'[1-9][0-9]{0,18}', args['message_id'][0])):
                    raise ValueError('請選擇要下載的遊戲版本。')
                return self.json({'html': web_game_export.game_html(state.store, args['sid'][0], int(args['message_id'][0]))})
            if route in ('schedule-json', 'current-field-json', 'current-field-partial-json', 'current-field-history-json',
                         'current-field-csv', 'current-field-history-csv', 'comparison-json',
                         'comparison-partial-json'):
                schedule = route == 'schedule-json'
                args = parse_qs(url.query, keep_blank_values=True)
                if (set(args) != {'sid', 'message_id'} or any(len(values) != 1 for values in args.values())
                        or not re.fullmatch(r'[1-9][0-9]{0,18}', args['message_id'][0])):
                    raise ValueError('請選擇要下載的行程回答。' if schedule else '請選擇要下載的交接回答。')
                download = {'schedule-json': schedule_lookup.download_json,
                            'current-field-json': current_chat_field.download_json,
                            'current-field-partial-json': current_chat_field.download_partial_json,
                            'current-field-history-json': current_chat_field.download_historical_json,
                            'current-field-csv': current_chat_field.download_csv,
                            'current-field-history-csv': current_chat_field.download_historical_csv,
                            'comparison-json': confirmed_answer_read.download_comparison_json,
                            'comparison-partial-json': confirmed_answer_read.download_comparison_partial}[route]
                content = download(state.store, args['sid'][0], int(args['message_id'][0]))
                return self.json({'content': content})
            if route == 'improvement-previews' and not url.query:
                from .evolution_preview import list_previews
                return self.json({'previews': list_previews(root=state.improvement_root)})
            if route == 'improvement-preview':
                from .evolution_preview import review_preview
                args = parse_qs(url.query, keep_blank_values=True)
                if set(args) != {'id'} or len(args['id']) != 1:
                    raise ValueError('請選擇一筆本機改碼試跑。')
                return self.json(review_preview(args['id'][0], root=state.improvement_root))
            if route == 'correction':
                args = parse_qs(url.query, keep_blank_values=True)
                message_id = args.get('message_id', [''])[0]
                if len(message_id) > 19 or not message_id.isascii() or not message_id.isdecimal():
                    raise ValueError('回答編號無效。')
                if 'batches' in args:
                    if (set(args) != {'sid', 'message_id', 'batches'} or args['batches'] != ['related']
                            or any(len(values) != 1 for values in args.values())):
                        raise ValueError('請選擇一則回答以查閱相關微調候選。')
                    return self.json(state.correction_candidates(args['sid'][0], int(message_id)))
                if 'history' in args:
                    if set(args) != {'sid', 'message_id', 'history'} or any(len(values) != 1 for values in args.values()):
                        raise ValueError('請選擇一則回答以查閱更正歷史。')
                    cursor = args['history'][0]
                    if cursor == 'latest':
                        before = None
                    elif len(cursor) <= len(str(learning_queue.MAX_REVISIONS)) and cursor.isascii() and cursor.isdecimal():
                        before = int(cursor)
                    else:
                        raise ValueError('更正歷史頁碼無效。')
                    return self.json(state.correction_history(args['sid'][0], int(message_id), before=before))
                return self.json(state.correction(args.get('sid', [None])[0], int(message_id)))
            if route == 'status':
                if url.query == 'power=1':
                    return self.json(state.status(details=False))
                return self.json(state.status())
            if route == 'trash':
                return self.json({'sessions': chat_history.trash(state.store)})
            if route == 'learning':
                args = parse_qs(url.query, keep_blank_values=True)
                if 'example' in args:
                    if set(args) != {'example', 'revision'} or any(len(values) != 1 for values in args.values()):
                        raise ValueError('請提供一筆待學例子及目前版本。')
                    revision = args['revision'][0]
                    if (not re.fullmatch(r'[1-9][0-9]{0,3}', revision)
                            or int(revision) > learning_queue.MAX_REVISIONS):
                        raise ValueError('待學例子版本無效。')
                    return self.json(state.learning_example(args['example'][0], int(revision)))
                if 'job' in args:
                    if set(args) == {'job', 'preflight'} and args['preflight'] == ['candidate'] and len(args['job']) == 1:
                        return self.json(qwen27_learning.candidate_preflight(state.store, args['job'][0]))
                    if set(args) != {'job'} or len(args['job']) != 1:
                        raise ValueError('請選擇一個本機學習批次。')
                    return self.json(qwen27_learning.evaluation_details(state.store, args['job'][0]))
                return self.json(state.learning())
            return self.json({'error': '找不到本機頁面。'}, HTTPStatus.NOT_FOUND)
        except (chat_drafts.DraftConflict, CorrectionConflict, answer_runs.RetryConflict, companion_profile.ProfileConflict,
                StaleGuidance, StaleReply, document_lines.DocumentVersionChanged) as exc:
            return self.json({'error': str(exc)}, HTTPStatus.CONFLICT)
        except qwen27_learning.SelectionRejected as exc:
            return self.json({'error': str(exc), 'selection_issues': exc.issues}, HTTPStatus.BAD_REQUEST)
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error, subprocess.SubprocessError) as exc:
            return self.json({'error': str(exc)[:4000]}, HTTPStatus.BAD_REQUEST)


@contextmanager
def server_for(app):
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        server.app = app
        server.key = secrets.token_urlsafe(24)
        server.authority = '127.0.0.1:' + str(server.server_port)
        server.address = 'http://' + server.authority
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.address, server.key
        finally:
            server.shutdown()
            thread.join()
            app.close()


def edge_executable():
    if os.name == 'nt':
        import winreg
        key = r'Software\Microsoft\Windows\CurrentVersion\App Paths\msedge.exe'
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for bits in (winreg.KEY_WOW64_32KEY, winreg.KEY_WOW64_64KEY):
                try:
                    with winreg.OpenKey(hive, key, access=winreg.KEY_READ | bits) as handle:
                        path = Path(winreg.QueryValueEx(handle, '')[0].strip('"'))
                    if path.is_file():
                        return path
                except OSError:
                    continue
    system = os.environ.get('SystemDrive', 'C:') + '/'
    homes = (os.environ.get('ProgramFiles(x86)', system + 'Program Files (x86)'),
             os.environ.get('ProgramFiles', system + 'Program Files'), os.environ.get('LOCALAPPDATA'))
    for directory in homes:
        path = Path(directory or '.') / 'Microsoft/Edge/Application/msedge.exe'
        if directory and path.is_file():
            return path
    raise OSError('找不到 Microsoft Edge，本機 HTML 視窗無法開啟。')


def run_window(store):
    app = ChatApp(store)
    workspace = store.path.parent / 'local-engine-workspace'
    workspace.mkdir(parents=True, exist_ok=True)
    edge = edge_executable()
    with server_for(app) as (address, key):
        # The Edge profile is unique to this session. Its job owns browser children.
        with TemporaryDirectory(prefix='html-profile-', dir=workspace, ignore_cleanup_errors=True) as profile:
            command = [str(edge), '--app=' + address + '/#key=' + key, '--user-data-dir=' + profile,
                       '--no-first-run', '--no-default-browser-check', '--disable-background-mode',
                       '--disable-extensions']
            with windows_process(command, hidden=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
                while process.poll() is None:
                    time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description='啟動本機 HTML 聊天視窗')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    args = parser.parse_args()
    try:
        run_window(Store(args.data_dir / 'assistant.sqlite3'))
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, '本機助理無法開啟視窗。' + str(exc) + '\n')


if __name__ == '__main__':
    main()
