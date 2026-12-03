"""Run idle-only 27B LoRA batches and resume an existing candidate's evaluation."""
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import re
from shutil import copyfile
import sqlite3
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile, mkdtemp
import time
import unicodedata
import uuid

from . import companion_profile, idle_learning, learning_batches as batches, learning_draft, learning_queue as queue, local_chat_budget
from .acceptance import strict_json
from .answer_feedback import linked_scopes, preferred_scope, question_variant_key, scope_state
from .engine import EngineError, ROOT, render_prompt_parts
from .local_models import read_json
from .owned_process import windows_process
from .qwen27_engine import (ASSETS, BUILD, CONTEXT, IIS_PROMPT_POLICY, IIS_SHORT_GUIDANCE,
                            MODEL_REVISION, MODEL_SHA256, SYSTEM_GUIDANCE, THINKING,
                            Qwen27Engine, chat_prompt, evaluation_messages_without_adapter, generation_settings, identity,
                            model_assets, possible_short_web_reply)
from .store import Store
from scripts.daily_delivery import WebChatEngine
from scripts.learning import checkpoint_state, qwen27_checkpoints
from scripts.learning.qwen27_inputs import MAX_SEQUENCE
from scripts.learning.runtime import (EVALUATION_STAGES, GpuLeaseBusy, ModelPowerRequired, capture_evaluation_reports,
                                      fit_launch_ticket, gpu_lease, observe_evaluation_stages, report_chat_stage,
                                      report_learning_wait, require_web_model, web_model_task)


TRAIN_REVISION = '37561816e66b5b9153b1b64c10968c18c1e6f4a0'
CONVERTER_SHA256 = '9d278b02b1a7a848372f893015c078d150b5c0590859310c1a133440e772ff95'
CONTROLS = (
    {'prompt': '只回答一個繁體中文字。英文 cat 的中文是什麼？', 'answer': '貓'},
    {'prompt': '請只回答數字。17 加 26 等於多少？', 'answer': '43'},
)
SINGLE_HOLDOUT_SCHEMA = 'qwen27_idle_lora_v1'
DOUBLE_HOLDOUT_SCHEMA = 'qwen27_idle_lora_v2'
HISTORY_SCHEMA = 'qwen27_idle_lora_v3'
DIALOGUE_SCHEMA = 'qwen27_idle_lora_v4'
ANSWER_VARIANTS_SCHEMA = 'qwen27_idle_lora_v5'
RECALL_SCHEMA = 'qwen27_idle_lora_v6'
RECALL_PROFILE_POLICY = 'omit_unsaved_profile_v1'
MATCHED_REQUEST_POLICY = 'same_messages_v1'
EXTENDED_CASE_SCHEMAS = (HISTORY_SCHEMA, DIALOGUE_SCHEMA, ANSWER_VARIANTS_SCHEMA, RECALL_SCHEMA)
MAX_RETENTION = 2
IDLE_SECONDS = 600
WAIT_SECONDS = 3600
WORK_SECONDS = 1800
EVALUATION_CASE_SECONDS = 650
_OUTPUT_LIMIT = {'error': 'local_generation_limit'}
ACTIVE_STAGES = {'waiting', 'baseline', 'training', 'converting', 'checking'}
FIT_ADAPTER_FILES = ('adapter/adapter_config.json', 'adapter/adapter_model.safetensors')
CONVERSION_INPUTS = ('fit.json', *FIT_ADAPTER_FILES)
CONVERSION_RECEIPT = 'conversion-output.json'
FIT_ATTEMPT_OUTPUTS = ('adapter', 'fit.log', 'progress.json', 'progress.json.tmp', 'fit.json.tmp', 'fit-admission.json')
_CONVERSION_WRITE_INTERRUPTED = 'GGUF 轉檔寫入未完成，已保存原微調結果。可用同一批權重續做轉檔。'
_SCOPE_REASONS = {
    'superseded': '同一問題已有較新的確認答案',
    'scope_withdrawn': '同一問題的最新更正已撤回',
    'scope_needs_review': '同一問題的最新更正待重新核對',
    'cross_chat_conflict': '不同對話對同一問題有不同的確認答案',
}
_EVALUATION_PREFACE = re.compile(
    r'^(?:想請問|我想請問|請問一下|請(?:你)?(?:幫我確認(?:一下)?|告訴我)|'
    r'麻煩(?:你)?(?:幫我)?(?:確認(?:一下)?|告訴我|問一下)|'
    r'(?:可以|能不能|能否)(?:請你)?(?:告訴我|確認一下))\s*[，,：:]\s*')
_EVALUATION_PARTICLE = re.compile(
    r'(?:哪(?:一)?位|哪(?:一)?個|是誰|由誰|何時|何處|哪[裡裏]|幾(?:樓|點)|多少|是什麼|為什麼|為何)[呢呀]$')


class CandidateUnavailable(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class EvaluationToolCase(CandidateUnavailable):
    def __init__(self, message):
        super().__init__('local_evaluation_case', message + '請改用需要模型作答的問題。')


class EvaluationInputTooLarge(CandidateUnavailable):
    def __init__(self, label, phase, used, limit):
        from .local_models import input_budget_message
        super().__init__('evaluation_input_too_large', f'{label}的{phase}。' + input_budget_message(used, limit))


class TrainingInputRejected(ValueError):
    pass


def evaluation_profile():
    context = {'engine_selection': {'interface': WebChatEngine.interface},
               'current_request': '請用一個字猜這張驗收卡的內容。'}
    guide, data = render_prompt_parts(context)
    compact_guide = chat_prompt(guide + data).rpartition(local_chat_budget.DATA_BOUNDARY)[0]
    return {'schema': 'qwen27_iis_chat_evaluation_v3', 'base_revision': MODEL_REVISION, 'llama_build': BUILD,
            'context_tokens': CONTEXT, 'generation': generation_settings(), **THINKING,
            'guide_sha256': queue.digest([SYSTEM_GUIDANCE, guide, compact_guide, IIS_SHORT_GUIDANCE, IIS_PROMPT_POLICY])}


def file_hash(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def training_assets():
    python = ASSETS / 'train-env/Scripts/python.exe'
    converter = ASSETS / 'converter/llama.cpp-b12758/convert_lora_to_gguf.py'
    receipt = read_json(ASSETS / 'train-verified.json')
    manifest = read_json(ASSETS / 'train-sources.json')
    if (not python.is_file() or file_hash(converter) != CONVERTER_SHA256 or manifest['revision'] != TRAIN_REVISION
            or set(receipt['files']) != {row['rfilename'] for row in manifest['files']}):
        raise ValueError('27B 訓練環境或原始 BF16 權重尚未核對。')
    files = {}
    for row in manifest['files']:
        name = row['rfilename']
        path = ASSETS / 'train' / name
        observed = identity(path)
        if Path(name).name != name or observed[0] != row['size']:
            raise ValueError('27B BF16 權重分片與驗證清單不符。')
        files[name] = list(observed)
    return python, converter, files


def prepared_training_assets(manifest):
    message = '訓練權重或分詞檔自準備後已有變更，請重新核對並準備批次。'
    if manifest.get('train_revision') != TRAIN_REVISION:
        raise batches.Stale(message)
    try:
        python, converter, observed = training_assets()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise batches.Stale('原批次的訓練權重或分詞檔無法核對，請檢查本機檔案並重新準備批次。') from exc
    if manifest.get('weights') != observed:
        raise batches.Stale(message)
    return python, converter


def job_path(data_dir, job_id):
    return Path(data_dir).resolve() / 'learning-batches' / '_qwen27_jobs' / batches.identifier(job_id)


def save_receipt(path, receipt):
    # A Windows reader can briefly prevent atomically replacing the receipt.
    for attempt in range(5):
        try:
            batches.save(path / 'receipt.json', receipt)
            return
        except PermissionError as exc:
            if attempt == 4 or getattr(exc, 'winerror', None) not in (5, 32):
                raise
            time.sleep(0.05)


def normalize_prompt(value):
    return ''.join(unicodedata.normalize('NFKC', value).split())


def evaluation_question_scope(prompt):
    """Identify standalone questions that differ only in their framing."""
    question = question_variant_key(prompt)
    if question is None:
        return None
    question = _EVALUATION_PREFACE.sub('', question, count=1)
    return question[:-1] if _EVALUATION_PARTICLE.search(question) else question


def holdout_count(manifest):
    if manifest.get('schema') in EXTENDED_CASE_SCHEMAS:
        return manifest['holdouts']
    return 2 if manifest.get('schema') == DOUBLE_HOLDOUT_SCHEMA else 1


def valid_suite_size(size, holdouts):
    return type(holdouts) is int and holdouts in (1, 2) and len(CONTROLS) <= size - holdouts <= len(CONTROLS) + MAX_RETENTION


def history_key(case):
    return tuple((role, normalize_prompt(text)) for role, text in learning_draft.history_messages(case))


def _case_schema(suite):
    if any(case.get('recall') for case in suite):
        return RECALL_SCHEMA
    if any('alternate_answer' in case for case in suite):
        return ANSWER_VARIANTS_SCHEMA
    if any(isinstance(case.get('history'), list) for case in suite):
        return DIALOGUE_SCHEMA
    if any('history' in case for case in suite):
        return HISTORY_SCHEMA
    return None


def check_recall_inputs(case, texts, label, *, location='問題或前文'):
    if case.get('recall') is not True:
        return

    def literal(text):
        return ''.join(char for char in unicodedata.normalize('NFKC', text).casefold() if char.isalnum())

    answers = [literal(case[key]) for key in ('answer', 'alternate_answer') if key in case]
    if not all(answers):
        raise ValueError(f'{label}的無提示回想需提供含文字或數字的預期答案。')
    if any(answer in text for text in map(literal, texts) for answer in answers):
        raise CandidateUnavailable('evaluation_answer_visible',
                                   f'{label}的{location}已出現預期答案或替代答案，請移除提示後再核對無提示回想。')


def recall_messages(case, messages, label):
    if case.get('recall') is not True:
        return messages
    if case.get('_recall_profile_policy') == RECALL_PROFILE_POLICY:
        expected = {'source': 'default', 'revision': 0, 'updated_at': None, 'settings': companion_profile.DEFAULTS}
        cleaned = []
        for message in messages:
            if message['role'] == 'user':
                prefix, marker, payload = message['content'].rpartition(local_chat_budget.DATA_LABEL)
                if marker:
                    try:
                        data = strict_json(payload)
                    except (ValueError, RecursionError):
                        data = None
                    if (isinstance(data, dict) and data.get('current_request') == case['prompt'].strip()
                            and data.get('companion_profile') == expected):
                        data.pop('companion_profile')
                        message = {**message, 'content': prefix + marker + json.dumps(data, ensure_ascii=False, separators=(',', ':'))}
            cleaned.append(message)
        messages = cleaned
    check_recall_inputs(case, (row['content'] for row in messages), label, location='實際模型輸入')
    return messages


def evaluation_messages(case, messages, label):
    if case.get('_matched_request'):
        messages = evaluation_messages_without_adapter(messages)
    return recall_messages(case, messages, label)


def check_question_scopes(items, suite):
    def key(row):
        prompt = row['prompt']
        variant = question_variant_key(prompt)
        return ('question', variant) if variant is not None else ('literal', prompt.strip())

    def evaluation_key(case):
        prompt = case['prompt']
        scope = evaluation_question_scope(prompt)
        return ('question', scope) if scope is not None else ('literal', prompt.strip())

    cases = [(evaluation_key(case), history_key(case)) for case in suite]
    if len(set(cases)) != len(cases):
        raise CandidateUnavailable('evaluation_overlap', '有兩道驗收或對照題的範圍相同。只改禮貌詞或語氣詞仍算同題，請改用獨立題目。')
    scopes = {scope for scope, _ in cases}
    answers = {}
    for row in items:
        scope = key(row)
        if evaluation_key(row) in scopes:
            raise CandidateUnavailable('evaluation_overlap', '訓練題與驗收題是同一範圍。只改禮貌詞或語氣詞仍算同題，請改用獨立驗收題。')
        answer = row['answer'].strip()
        if answers.setdefault(scope, answer) != answer:
            raise CandidateUnavailable('training_conflict', f'同一範圍有不同答案，請核對「{scope[1][:100]}」。')


def missing_evaluation_source(question, case=None):
    from . import document_calculation, document_chat_compare, document_line_copy, previous_reply, web_answer_read
    from .context import _instruction_text, imported_documents_only
    from .document_ranges import requested_ranges

    scope = previous_reply.requested_scope(question)
    history = {role for role, _ in learning_draft.history_messages(case)} if case is not None else set()
    if (scope == previous_reply.SCOPE and 'assistant' in history
            or scope == previous_reply.USER_SCOPE and 'user' in history
            or scope == previous_reply.TURN_SCOPE and _last_complete_turn(case) is not None):
        return None
    prior = {previous_reply.SCOPE: '上一則助理回答', previous_reply.USER_SCOPE: '上一則使用者訊息',
             previous_reply.SELECTED_SCOPE: '指定的歷史訊息', previous_reply.PAIR_SCOPE: '指定的歷史訊息',
             previous_reply.LINES_SCOPE: '指定的歷史訊息行',
             previous_reply.TURN_SCOPE: '上一輪已完成的問答',
             previous_reply.CONTINUED_SCOPE: '上一輪比較的來源'}
    if scope in prior:
        return prior[scope]
    if previous_reply.copy_matches(question) or web_answer_read.matches(question):
        return '上一則助理回答'
    if document_calculation.matches_scenario_selection(question) and 'assistant' not in history:
        return '先前顯示的清單'
    visible = _instruction_text(question, mask_unclosed=True).strip()
    if (imported_documents_only(question) or document_line_copy.parse(question) or document_chat_compare.matches(question)
            or (re.match(r'^文件問答[ \t]*:', visible) and requested_ranges(visible)[0])):
        return '匯入文件'
    return None


def evaluation_cases(items, suite, holdouts, *, recall_policy=None):
    labels = ['未見題'] if holdouts == 1 else [f'第 {index} 道未見題' for index in range(1, holdouts + 1)]
    labels.extend(f'第 {index} 道舊技能對照' for index in range(1, len(CONTROLS) + 1))
    retention_count = len(suite) - holdouts - len(CONTROLS)
    labels.extend('自訂舊技能對照' + (f' {index}' if retention_count > 1 else '')
                  for index in range(1, retention_count + 1))
    cases = [(label, {**case, '_recall_profile_policy': recall_policy} if recall_policy and case.get('recall') is True else case)
             for label, case in zip(labels, suite, strict=True)]
    cases.extend((f'第 {index} 筆確認更正', row) for index, row in enumerate(items, 1))
    return cases


def manifest_evaluation_cases(manifest):
    cases = evaluation_cases(manifest['items'], manifest['suite'], holdout_count(manifest),
                             recall_policy=manifest.get('recall_profile_policy'))
    if manifest.get('request_comparison') == MATCHED_REQUEST_POLICY:
        return [(label, {**case, '_matched_request': True}) for label, case in cases]
    return cases


def check_model_cases(items, suite, *, holdouts=1, probe_dir=None, recall_policy=None):
    from . import approval_ledger, chat_calculation, chat_evidence, chat_transcription, document_calculation, memory_commands, named_setting_read, previous_reply, profile_tone_read, project_history, project_review, project_source, setting_followup, web_capabilities, web_exact_tools, web_game, web_learning_status
    from . import chat_message_compare, github_change, github_change_diff, github_followup, github_public, github_review, github_source, project_sync, web_game_choice, web_game_revision, web_tool_task
    from scripts import daily_counts, daily_deadline, daily_explicit_json

    routes = (
        ('本機連線或 IQ 快速回覆', possible_short_web_reply),
        ('本機計算', chat_calculation.parse_request),
        ('本機文件計算', document_calculation.matches_offline_request),
        ('本機逐字轉錄', chat_transcription.parse_request),
        ('本機上一則回答重貼', previous_reply.copy_matches),
        ('本機指定訊息重貼', previous_reply.numbered_copy_matches),
        ('本機訊息逐行比較', chat_message_compare.matches),
        ('本機條件核對', chat_evidence.matches_request),
        ('文件決議核對', approval_ledger.matches),
        ('記憶指令', memory_commands.parse_command),
        ('本機語氣設定查閱', profile_tone_read.matches),
        ('具名助理設定查閱', named_setting_read.matches),
        ('對話助理設定接續', lambda prompt: setting_followup.opening(prompt, without_focus=True)),
        ('本機 Git 查閱', project_history.requested_count),
        ('本機 Git 原文查閱', project_source.requested_source),
        ('GitHub 公開庫查詢', github_public.requested_count),
        ('GitHub 變更總覽', github_review.requested_listing),
        ('GitHub 公開庫原文查閱', github_source.requested_source),
        ('GitHub 清單接續查閱', github_followup.request),
        ('GitHub 提交變更查閱', github_change.request),
        ('GitHub 檔案逐行比較', github_change_diff.request),
        ('本機與 GitHub 版本比對', project_sync.matches),
        ('本機功能說明', web_capabilities.requested_topic),
        ('本機學習進度', web_learning_status.matches),
        ('本機日期與單位試算', web_exact_tools.plan),
        ('本機反應遊戲交付', web_game.plan),
        ('本機反應遊戲修改', web_game_revision.parse),
        ('模型遊戲設定與本機範本交付', web_game.proposal_plan),
        ('模型選擇遊戲範本並交付', web_game_choice.proposal_plan),
        ('模型選擇工具並交付', web_tool_task.proposal_plan),
        ('本機計數', daily_counts.parse),
        ('本機期限核對', daily_deadline.parse),
        ('本機 JSON 輸出', daily_explicit_json.parse),
    )
    cases = evaluation_cases(items, suite, holdouts, recall_policy=recall_policy)
    for label, row in cases:
        prompt = row['prompt'].strip()
        for tool, matches in routes:
            if matches(prompt):
                raise EvaluationToolCase(f'{label}會由{tool}處理。')
        source = ('本機 Git 提交資料' if project_review.requested_count(prompt) is not None
                  else missing_evaluation_source(prompt, row))
        if source:
            raise CandidateUnavailable('evaluation_missing_source',
                                       f'{label}需要{source}。請把必要原文與條件寫入同一道題目。')
    if probe_dir is not None:
        probe_evaluation_routes(probe_dir, cases)


def _last_complete_turn(case):
    turns = learning_draft.history_turns(case) if case is not None else ()
    if turns and all(turns[-1][role].strip() for role in learning_draft.HISTORY_ROLES):
        return turns[-1]


class _LearningEvaluationEngine(WebChatEngine):
    # Resolve the saved turn inside the isolated evaluation chat.
    evaluates_completed_turn = True


def evaluation_session(store, case):
    from . import answer_runs, previous_reply
    from .context import make_context

    sid = store.new_session()
    history = learning_draft.history_messages(case)
    pair = _last_complete_turn(case) if previous_reply.requested_scope(case['prompt']) == previous_reply.TURN_SCOPE else None
    earlier_messages = history if pair is None else history[:-2]
    for role, text in earlier_messages:
        store.add_message(sid, role, text)
    if pair is not None:
        context = make_context(pair['user'], [], [])
        run_id = uuid.uuid4().hex
        with answer_runs.lease(store, run_id):
            answer_runs.begin(store, sid, run_id, pair['user'], context)
            answer_runs.finish(store, run_id, pair['assistant'], context, [])
    return sid


@contextmanager
def _evaluation_chat_admission(isolated, description):
    """Classify the ordinary chat route without starting its action."""
    from .html_chat import ALIAS, ChatApp
    from scripts.daily_expenses import DailyAssistant

    class AdmissionEngine:
        display_name = 'Qwen3.8-27B BF16'

        def describe(self):
            return description

        def answer(self, prompt, cancel=None):
            raise AssertionError('Admission must finish before invoking the engine.')

    class AdmissionApp(ChatApp):
        def set_engine(self, model, batch=None, *, persist=False):
            self.model, self.batch = ALIAS, None
            self.engine = AdmissionEngine()
            self.driver = DailyAssistant(self.store, WebChatEngine(self.engine))

        def start(self, kind, action, *, sid=None, draft=None, local_lookup=False):
            return local_lookup

    app = AdmissionApp(isolated, controlled=True)

    def check(sid, prompt, label):
        # Admission uses ordinary chat routing, independently of the scoring observer.
        with observe_evaluation_stages(None), web_model_task('chat'):
            try:
                local = app.dispatch('ask', {'sid': sid, 'question': prompt})
            except (ValueError, EngineError) as exc:
                raise EvaluationToolCase(f'{label}未通過一般網頁聊天的送出核對。{exc}') from None
        if local:
            raise EvaluationToolCase(f'{label}會由一般網頁聊天的本機流程處理。')

    try:
        # Only this evaluation database receives a synthetic chat permit.
        app.change_mode('chat')
        yield check
    finally:
        app.close()


def probe_evaluation_routes(data_dir, cases, *, description=None, cancel=None):
    """Exercise the independent chat entry with a disposable store and stop at the model boundary."""
    from . import qwen27_engine as native
    from scripts.daily_expenses import DailyAssistant

    limit = CONTEXT - native.REPLY_TOKENS - 4
    description = description or native.engine_description()
    phase = '候選重載驗收' if description['confirmed_batch'] else '底座驗收'
    budgets = []

    class ReachedModel(Exception):
        pass

    class RouteProbe:
        display_name = 'Qwen3.8-27B BF16'
        tokenizer = None
        deadline = None

        def describe(self):
            return description

        def answer(self, prompt, cancel=None):
            messages = native.Qwen27Engine.format_messages(prompt, alias=native.ALIAS, description=description,
                                                          pack_history=False)
            messages = evaluation_messages(case, messages, label)
            data = native.preflight_input(messages)
            budget = {'status': 'unmeasured'}
            if data is not None and len(data) <= limit:
                budget = {'status': 'within_bound'}
            if data is not None and len(data) > limit:
                if self.deadline is None:
                    self.deadline = time.monotonic() + 18
                    self.tokenizer = native.offline_bf16_tokenizer(Path(work))
                remaining = self.deadline - time.monotonic()
                if self.tokenizer is not None and remaining > 0:
                    used = native.count_input_tokens(*self.tokenizer, data, Path(work), cancel,
                                                      timeout=min(8, remaining))
                    if used is not None and used > limit:
                        raise EvaluationInputTooLarge(label, phase, used, limit)
                    if used is not None:
                        budget = {'status': 'measured', 'input_tokens': used}
            budgets.append({'label': label, **budget})
            raise ReachedModel()

    class DisposableStore(Store):
        @contextmanager
        def connect(self):
            with super().connect() as db:
                # This database is recreated for each probe and discarded after it.
                db.execute('PRAGMA synchronous = OFF')
                yield db

    with TemporaryDirectory(dir=data_dir, prefix='evaluation-route-') as work, observe_evaluation_stages(lambda stage: None):
        isolated = DisposableStore(Path(work) / 'assistant.sqlite3')
        driver = DailyAssistant(isolated, _LearningEvaluationEngine(RouteProbe()))
        with _evaluation_chat_admission(isolated, description) as check_admission:
            for label, case in cases:
                if cancel is not None and cancel.is_set():
                    raise batches.Stopped('已停止本機學習。')
                sid = evaluation_session(isolated, case)
                check_admission(sid, case['prompt'], label)
                try:
                    driver.ask(sid, case['prompt'], cancel)
                except ReachedModel:
                    continue
                except CandidateUnavailable:
                    raise
                except (ValueError, EngineError) as exc:
                    if cancel is not None and cancel.is_set():
                        raise batches.Stopped('已停止本機學習。') from None
                    raise EvaluationToolCase(f'{label}未能在獨立對話到達模型作答。{exc}') from None
                raise EvaluationToolCase(f'{label}會由本機流程處理，未呼叫模型。')
    return budgets


def read_job(path):
    manifest = read_json(path / 'manifest.json', 1024 * 1024)
    receipt = read_json(path / 'receipt.json', 1024 * 1024)
    schema = manifest.get('schema')
    if (manifest.get('id') != path.name or schema not in (SINGLE_HOLDOUT_SCHEMA, DOUBLE_HOLDOUT_SCHEMA, *EXTENDED_CASE_SCHEMAS)
            or manifest.get('base_sha256') != MODEL_SHA256
            or receipt.get('manifest_sha256') != queue.digest(manifest)):
        raise ValueError('27B 學習批次與保存規約不符。')
    if schema in (DOUBLE_HOLDOUT_SCHEMA, *EXTENDED_CASE_SCHEMAS):
        suite = manifest.get('suite')
        held_out = holdout_count(manifest)
        if (not isinstance(suite, list) or not valid_suite_size(len(suite), held_out)
                or suite[held_out:held_out + len(CONTROLS)] != list(CONTROLS)):
            raise ValueError('27B 學習批次的未見題及對照無法核對。')
        if schema in EXTENDED_CASE_SCHEMAS:
            for case in suite:
                check_case(case, '保存的驗收')
    case_schema = _case_schema(manifest['suite'])
    if any('alternate_answer' in row or 'recall' in row for row in manifest['items']):
        raise ValueError('27B 學習批次的驗收題規約不符。')
    if 'recall_profile_policy' in manifest and (schema != RECALL_SCHEMA or manifest['recall_profile_policy'] != RECALL_PROFILE_POLICY):
        raise ValueError('27B 學習批次的無提示回想設定不符。')
    if 'request_comparison' in manifest and (manifest['request_comparison'] != MATCHED_REQUEST_POLICY
                                             or 'parent_adapter' not in manifest):
        raise ValueError('27B 學習批次的接續驗收設定不符。')
    if 'training_inputs' in manifest:
        inputs = manifest['training_inputs']
        if (not isinstance(inputs, list) or len(inputs) != len(manifest['items'])
                or not all(valid_training_input_evidence(row, MAX_SEQUENCE) for row in inputs)):
            raise ValueError('27B 學習批次的訓練分詞紀錄不符。')
    if (any('history' in row for row in manifest['items'])
            or case_schema != (schema if schema in EXTENDED_CASE_SCHEMAS else None)):
        raise ValueError('27B 學習批次的驗收前文規約不符。')
    return manifest, receipt


def check_case(case, label):
    learning_draft.validate_case(case)
    queue.text(case['prompt'], 2000, label + '問題')
    answer = queue.text(case['answer'], 2000, label + '答案')
    if 'alternate_answer' in case and queue.text(case['alternate_answer'], 2000, label + '替代答案').strip() == answer.strip():
        raise ValueError(f'{label}題的替代答案需與原預期答案不同。')
    if any(not turn['user'].strip() for turn in learning_draft.history_turns(case)):
        raise ValueError(f'{label}題的前文每輪都需填寫使用者訊息。')
    check_recall_inputs(case, (case['prompt'], *(text for _, text in learning_draft.history_messages(case))), label)


def training_scope_check(store, db):
    """Compare chat confirmations within one SQLite read transaction."""
    sessions_by_question = None
    linked_by_session = {}
    effective = {}

    def peer_sessions(variant):
        nonlocal sessions_by_question
        if sessions_by_question is None:
            sessions_by_question = {}
            rows = db.execute('WITH latest AS (' + queue.LATEST + ''')
                SELECT q.prompt,m.session_id FROM latest q JOIN messages m
                ON m.id=CASE WHEN json_valid(q.source_json) THEN json_extract(q.source_json, '$.message_id') END
                WHERE m.role='assistant' ''')
            for prompt, sid in rows:
                if key := question_variant_key(prompt):
                    sessions_by_question.setdefault(key, set()).add(sid)
        return sessions_by_question.get(variant, ())

    def effective_answer(sid, variant, question):
        key = (sid, variant)
        if key not in effective:
            state, _ = scope_state(store, db, sid, question)
            answer = None
            if not state:
                if sid not in linked_by_session:
                    linked_by_session[sid] = linked_scopes(db, sid)
                linked = linked_by_session[sid]
                message_id = preferred_scope(store, db, linked, question, variant)
                if message_id is not None:
                    answer = linked[message_id]['answer'].strip()
            effective[key] = (state, answer)
        return effective[key]

    def check(item):
        source = item['source']
        question = item['prompt'].strip()
        variant = question_variant_key(question)
        if source is None or item['answer'] != source['correction'] or variant is None:
            return None
        message = db.execute('SELECT session_id FROM messages WHERE id=?', (source['message_id'],)).fetchone()
        if message is None:
            return None  # The feedback source check already handles missing messages.
        sid = message[0]
        state, current = effective_answer(sid, variant, question)
        if state:
            return state
        answer = item['answer'].strip()
        if current is not None and current != answer:
            return 'superseded'
        # The worker sees the prompt and answer only. A different conversation's
        # still-effective answer needs a scope in the prompt itself.
        for peer in peer_sessions(variant):
            if peer != sid:
                _, peer_answer = effective_answer(peer, variant, question)
                if peer_answer is not None and peer_answer != answer:
                    return 'cross_chat_conflict'
        return None

    return check


def _scope_error(item, state):
    if state == 'cross_chat_conflict':
        return f'{_SCOPE_REASONS[state]}。請在「{item["prompt"][:100]}」加上工作名稱或對象後重新確認。'
    return f'{_SCOPE_REASONS[state]}，請核對「{item["prompt"][:100]}」。'


def example_source_state(store, db, item, check_scope):
    status = batches.example_source_state(store, db, item)
    if status['source_state'] == 'current' and (issue := check_scope(item)):
        status['source_state'] = issue
    return status


class ExampleSourceChanged(batches.Stale):
    def __init__(self, state, message):
        self.state = state
        super().__init__(message)


def examples_current(store, manifest, *, db=None):
    with (nullcontext(db) if db is not None else store.connect()) as connection:
        if db is None:
            connection.execute('BEGIN')
        check_scope = training_scope_check(store, connection)
        for row in manifest['items']:
            state = example_source_state(store, connection, row, check_scope)['source_state']
            if state in _SCOPE_REASONS:
                raise ExampleSourceChanged(state, _scope_error(row, state))
            if state != 'current':
                raise ExampleSourceChanged(state, '確認例子、回饋來源或撤回狀態已變更；批次不能繼續。')


class SelectionRejected(batches.Stale):
    def __init__(self, issues, remaining):
        self.issues = issues
        super().__init__('只能使用仍有效的已確認例子。'
                         f'目前有 {remaining} 筆可保留，請先處理以下選取。\n'
                         + '\n'.join(row['message'] for row in issues))


def _selected_training_rows(store, selection):
    rows = []
    issues = []
    ids = set()
    with store.connect() as db:
        db.execute('BEGIN')
        check_scope = training_scope_check(store, db)
        for index, choice in enumerate(selection, 1):
            if (not isinstance(choice, dict) or set(choice) != {'id', 'revision'}
                    or not isinstance(choice['id'], str) or not re.fullmatch('[0-9a-f]{32}', choice['id'])
                    or type(choice['revision']) is not int or not 1 <= choice['revision'] <= queue.MAX_REVISIONS):
                raise ValueError('確認例子選擇格式錯誤。')
            item_id, revision = choice['id'], choice['revision']
            try:
                row = queue.latest(db, item_id)
            except ValueError:
                row = None
            current_revision = row['revision'] if row else None
            if row is None:
                state, detail = 'unavailable', '找不到可核對的更正。'
            elif row['status'] == 'withdrawn':
                state, detail = 'withdrawn', '已撤回，請解除選取。'
            elif not queue.source_current(store, db, row['source']):
                state, detail = 'needs_review', '原回饋已變更，請到原回答重新確認更正。'
            elif state := check_scope(row):
                detail = _scope_error(row, state)
            elif current_revision != revision:
                state, detail = 'revised', f'版本 {revision} 已改為版本 {current_revision}，請核對並重新選取。'
            elif item_id in ids:
                state, detail = 'duplicate', '已選過這個版本，請只保留一次。'
            else:
                rows.append(row)
                ids.add(item_id)
                continue
            prompt = ' '.join(row['prompt'].split())[:100] if row else ''
            label = f'第 {index} 筆' + (f'「{prompt}」' if prompt and state not in _SCOPE_REASONS else '')
            issues.append({'index': index, **choice, 'current_revision': current_revision, 'state': state,
                           'message': f'{label}：{detail}'})
    if issues:
        raise SelectionRejected(issues, len(rows))
    return rows


def checked_batch(store, selection, holdout, *, second_holdout=None, retention=None, reuse_baseline=None,
                  reuse_controls=None, continue_from=None):
    if not isinstance(selection, list) or not 1 <= len(selection) <= 8:
        raise ValueError('每批請選取 1 至 8 個確認例子。')
    check_case(holdout, '獨立驗收')
    held_out = [holdout]
    if second_holdout is not None:
        check_case(second_holdout, '第二道獨立驗收')
        held_out.append(second_holdout)
    suite = [*held_out, *CONTROLS]
    if retention is not None:
        controls = retention if isinstance(retention, list) else [retention]
        if len(controls) > MAX_RETENTION:
            raise ValueError('每批最多兩道自訂舊技能對照。')
        for control in controls:
            check_case(control, '自訂舊技能對照')
        suite.extend(controls)
    seen = {normalize_prompt(row['prompt']) for row in suite}
    if len({(normalize_prompt(row['prompt']), history_key(row)) for row in suite}) != len(suite):
        raise ValueError('驗收題與對照題是同一範圍，請改用獨立題目。')
    rows = _selected_training_rows(store, selection)
    check_question_scopes(rows, suite)
    training = {normalize_prompt(row['prompt']) for row in rows}
    if seen.intersection(training) or len(training) != len(rows):
        raise ValueError('只能使用仍有效的已確認例子，且訓練題與驗收題需不同。')
    case_schema = _case_schema(suite)
    recall_policy = RECALL_PROFILE_POLICY if case_schema == RECALL_SCHEMA else None
    if continue_from is not None and (reuse_baseline is not None or reuse_controls is not None):
        raise ValueError('從已驗收適配器接續時，底座與對照需由該適配器重新作答。')
    check_model_cases(rows, suite, holdouts=len(held_out),
                      probe_dir=store.path.parent if continue_from is None else None, recall_policy=recall_policy)
    manifest = {'schema': DOUBLE_HOLDOUT_SCHEMA if len(held_out) == 2 else SINGLE_HOLDOUT_SCHEMA,
                'base_sha256': MODEL_SHA256, 'items': rows, 'suite': suite, 'evaluation': evaluation_profile()}
    if case_schema:
        manifest.update(schema=case_schema, holdouts=len(held_out))
    if recall_policy:
        manifest['recall_profile_policy'] = recall_policy
    if continue_from is not None:
        manifest['parent_adapter'], _ = continuation_snapshot(store, continue_from, rows)
        manifest['request_comparison'] = MATCHED_REQUEST_POLICY
        probe_evaluation_routes(store.path.parent, manifest_evaluation_cases(manifest), description=baseline_description(manifest))
    if reuse_baseline is not None and reuse_controls is not None:
        raise ValueError('請選擇一種底座驗收沿用方式。')
    if reuse_baseline is not None:
        manifest['baseline_reuse'], _ = reusable_baseline(store, manifest, reuse_baseline)
    if reuse_controls is not None:
        manifest['baseline_reuse'], _ = reusable_controls(store, manifest, reuse_controls)
    return manifest


def valid_training_input_evidence(row, limit):
    return (isinstance(row, dict) and set(row) == {'sequence_tokens', 'target_tokens', 'sequence_sha256', 'target_sha256'}
            and type(row['sequence_tokens']) is int and type(row['target_tokens']) is int
            and 0 < row['target_tokens'] < row['sequence_tokens'] <= limit
            and all(isinstance(row[key], str) and re.fullmatch('[0-9a-f]{64}', row[key]) is not None
                    for key in ('sequence_sha256', 'target_sha256')))


def training_input_length(row):
    return row['sequence_tokens'] if isinstance(row, dict) else row


def probe_training_inputs(directory, items):
    """Return CPU-only sequence evidence or recognized errors from the pinned tokenizer."""
    python = ASSETS / 'train-env/Scripts/python.exe'
    if os.name != 'nt' or not python.is_file():
        return None
    rows = [{key: row[key] for key in ('prompt', 'answer')} for row in items]
    source_bytes = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    temporary = str(Path(directory).resolve())
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '-1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'TOKENIZERS_PARALLELISM': 'false', 'TEMP': temporary, 'TMP': temporary, 'TMPDIR': temporary}
    try:
        with TemporaryFile(dir=directory) as source, TemporaryFile(dir=directory) as output:
            source.write(source_bytes)
            source.seek(0)
            command = [str(python), '-I', str(ROOT / 'scripts/learning/qwen27_inputs.py'), '--evidence']
            with windows_process(command, cwd=ROOT, env=env, stdin=source, stdout=output,
                                 stderr=subprocess.DEVNULL) as process:
                if process.wait(timeout=8) != 0:
                    return None
            output.seek(0)
            raw = output.read(4097)
            evidence = strict_json(raw.decode('ascii')) if len(raw) <= 4096 else None
    except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired):
        return None
    if (isinstance(evidence, list) and len(evidence) == len(items) and all(
            row in ('reserved', 'tool_response') or valid_training_input_evidence(row, 20000) for row in evidence)):
        return evidence
    return None


def check_training_inputs(store, items):
    evidence = probe_training_inputs(store.path.parent, items)
    if evidence is None:
        return None
    for index, row in enumerate(evidence, 1):
        value = training_input_length(row)
        label = f'第 {index} 筆確認更正'
        if value == 'reserved':
            raise TrainingInputRejected(f'{label}含保留的角色或控制標記，請檢查問答後重新確認。')
        if value == 'tool_response':
            raise TrainingInputRejected(f'{label}使用了工具結果格式，請改寫成使用者問題後重新確認。')
        if value > MAX_SEQUENCE:
            raise TrainingInputRejected(f'{label}的問題、答案及角色格式共 {value:,} tokens，'
                                        f'微調上限為 {MAX_SEQUENCE:,} tokens。請修訂後重新確認。')
    return evidence


def check_batch_training_inputs(store, manifest):
    evidence = check_training_inputs(store, manifest['items'])
    if evidence is not None and 'training_inputs' in manifest and evidence != manifest['training_inputs']:
        raise batches.Stale('確認更正的訓練分詞與批次準備時不同，請重新核對並準備批次。')


def preflight(store, **request):
    manifest = checked_batch(store, **request)
    unseen = holdout_count(manifest)
    evidence = check_training_inputs(store, manifest['items'])
    lengths = None if evidence is None else [training_input_length(row) for row in evidence]
    result = {'examples': len(manifest['items']), 'holdouts': unseen, 'controls': len(manifest['suite']) - unseen,
              'reuses_baseline': 'baseline_reuse' in manifest, 'training_input_tokens': lengths, 'training_token_limit': MAX_SEQUENCE}
    if recall := sum(row.get('recall') is True for row in manifest['suite']):
        result['recall_cases'] = recall
    if request.get('reuse_controls') is not None:
        result['reused_fixed_controls'] = len(CONTROLS)
    if parent := manifest.get('parent_adapter'):
        result['continues_from'] = parent['job']
    examples_current(store, manifest)
    return result


def prepare(store, selection, holdout, *, second_holdout=None, retention=None, reuse_baseline=None,
            reuse_controls=None, continue_from=None):
    manifest = checked_batch(store, selection, holdout, second_holdout=second_holdout,
                             retention=retention, reuse_baseline=reuse_baseline, reuse_controls=reuse_controls,
                             continue_from=continue_from)
    evidence = check_training_inputs(store, manifest['items'])
    if (isinstance(evidence, list) and len(evidence) == len(manifest['items'])
            and all(valid_training_input_evidence(row, MAX_SEQUENCE) for row in evidence)):
        manifest['training_inputs'] = evidence
    model_assets()
    _, _, weights = training_assets()
    examples_current(store, manifest)
    continuation_adapter(store, manifest)
    job_id = uuid.uuid4().hex
    path = job_path(store.path.parent, job_id)
    manifest.update(id=job_id, train_revision=TRAIN_REVISION, weights=weights, created=time.time())
    path.mkdir(parents=True)
    batches.save(path / 'manifest.json', manifest)
    receipt = {'status': 'prepared', 'manifest_sha256': queue.digest(manifest)}
    save_receipt(path, receipt)
    return job_id


class EvaluationGate:
    timeout_notice = '已達重載驗收時間上限。'

    def __init__(self, store, manifest, cancel, seconds):
        self.store, self.manifest, self.cancel = store, manifest, cancel
        self.deadline = time.monotonic() + seconds
        self.next_poll = 0
        self.reason = None

    def check(self):
        if self.cancel is not None and self.cancel.is_set():
            raise batches.Stopped('已停止本機學習。')
        if time.monotonic() >= self.deadline:
            raise batches.Stopped(self.timeout_notice)
        examples_current(self.store, self.manifest)

    def is_set(self):
        if time.monotonic() >= self.next_poll or (self.cancel and self.cancel.is_set()):
            self.next_poll = time.monotonic() + 0.5
            try:
                self.check()
            except (ValueError, OSError, RuntimeError, sqlite3.Error) as exc:
                self.reason = exc
        return self.reason is not None


class IdleGate(EvaluationGate):
    timeout_notice = '已達閒置等待或本機工作的時間上限。'

    def __init__(self, store, manifest, cancel, sensor, idle_seconds, wait_seconds, work_seconds):
        super().__init__(store, manifest, cancel, wait_seconds)
        self.sensor = sensor
        self.idle_seconds, self.work_seconds = idle_seconds, work_seconds
        self.admitted = None

    def check(self):
        super().check()
        sample = idle_learning.validate_sample(self.sensor())
        if self.admitted and (sample['last_input_tick'] != self.admitted['last_input_tick']
                or sample['idle_ms'] < self.idle_seconds * 1000 or sample['ticks_ms'] < self.admitted['ticks_ms']):
            raise batches.Stopped('偵測到鍵盤或滑鼠恢復使用，已停止學習。')
        return sample

    def wait(self):
        while True:
            sample = self.check()
            observed = sample['idle_ms'] // 1000
            if observed < self.idle_seconds:
                report_learning_wait('idle', observed, self.idle_seconds)
            else:
                try:
                    with gpu_lease():
                        self.admitted = sample
                except GpuLeaseBusy:
                    report_learning_wait('gpu_lease', observed, self.idle_seconds)
                else:
                    self.deadline = time.monotonic() + self.work_seconds
                    self.check()
                    return
            time.sleep(0.5)


def process_job(path, phase, command, gate, *, gpu=False):
    gate.check()
    with ExitStack() as stack:
        if gpu:
            try:
                stack.enter_context(gpu_lease())
            except GpuLeaseBusy as exc:
                raise batches.Stopped('微調開始前 GPU 正由其他工作使用。已保存底座驗收，可稍後續做微調。') from exc
            proof = stack.enter_context(fit_launch_ticket(path))
        log = stack.enter_context((path / (phase + '.log')).open('w+b'))
        temporary = stack.enter_context(TemporaryDirectory(prefix=f'{phase}-tmp-', dir=path.resolve()))
        environment = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'HF_HUB_DISABLE_PROGRESS_BARS': '1', 'PYTHONUTF8': '1',
                       'TEMP': temporary, 'TMP': temporary, 'TMPDIR': temporary}
        process = stack.enter_context(windows_process([str(part) for part in command], cwd=ROOT, env=environment,
                         stdin=subprocess.PIPE if gpu else subprocess.DEVNULL, stdout=log, stderr=log))
        if gpu:
            with process.stdin as pipe:
                # The worker is blocked on stdin until this final admission check.
                gate.check()
                require_web_model('training')
                pipe.write((proof + '\n').encode('ascii'))
        while process.poll() is None:
            if gate.is_set():
                raise gate.reason
            time.sleep(0.12)
        if process.returncode:
            gate.check()
            if phase == 'fit' and process.returncode == qwen27_checkpoints.UNVERIFIED_EXIT:
                raise CandidateUnavailable('fit_checkpoint_unverified', '微調檢查點與目前批次或本機環境不符。詳細原因保存在 fit.log。')
            if phase == 'fit' and process.returncode == qwen27_checkpoints.WRITE_INTERRUPTED_EXIT:
                raise batches.Stopped('微調寫入未完成，已停止工作。下次續做會核對最後一次完整保存的進度。')
            if phase == 'fit' and process.returncode == 1 and _fit_cuda_oom(log):
                raise batches.Stopped('CUDA 可用顯存不足，微調已停止。釋放顯存後可續做同一批次。')
            if phase == 'convert' and process.returncode == qwen27_checkpoints.WRITE_INTERRUPTED_EXIT:
                raise batches.Stopped(_CONVERSION_WRITE_INTERRUPTED)
            raise ValueError(f'{phase} 程序結束碼 {process.returncode}。詳細紀錄存於本機 {phase}.log。')
    gate.check()


def _fit_cuda_oom(log):
    try:
        end = log.seek(0, os.SEEK_END)
        log.seek(max(0, end - 8192))
        final = log.read(8192).rstrip().rsplit(b'\n', 1)[-1]
    except OSError:
        return False
    # Require the terminal typed exception, not a warning or earlier traceback line.
    return re.match(rb'torch(?:\.cuda)?\.OutOfMemoryError: CUDA out of memory(?:[.: ]|$)', final) is not None


def score(store, path, suite, gate, *, adapter=None, on_case=None, phase=None):
    from scripts.daily_expenses import DailyAssistant

    phase = phase or ('candidate' if adapter else 'baseline')
    phase_dir = path / phase
    matched = bool(suite and suite[0].get('_matched_request'))
    if matched:
        phase_dir.mkdir(parents=True, exist_ok=True)
    raw = Qwen27Engine(store.path.parent, timeout=EVALUATION_CASE_SECONDS)
    description = raw.describe()
    if adapter:
        description = _adapter_description(description, adapter.parent.name, file_hash(adapter))
    answers = []
    calls_by_case = []
    calls = 0
    server = None
    try:
        with ExitStack() as resources:
            class CheckedEngine:
                display_name = raw.display_name

                def describe(self):
                    return description

                def answer(self, prompt, cancel=None):
                    nonlocal calls, server
                    # Keep the pinned evaluation input format when resuming frozen batches.
                    messages = raw.messages(prompt, description=self.describe(), pack_history=False)
                    messages = evaluation_messages(case, messages, '無提示回想題')
                    calls += 1
                    if server is None:
                        server = resources.enter_context(raw.session(gate, test_adapter=adapter))
                        server.deadline = time.monotonic() + EVALUATION_CASE_SECONDS
                    return server.answer(messages)

            def start_driver(database, scope):
                isolated = Store(database)
                admission = scope.enter_context(_evaluation_chat_admission(isolated, description))
                return isolated, DailyAssistant(isolated, _LearningEvaluationEngine(CheckedEngine())), admission

            if not matched:
                isolated, driver, check_admission = start_driver(phase_dir / 'assistant.sqlite3', resources)
            for case in suite:
                gate.check()
                with ExitStack() as attempt:
                    if matched:
                        folder = Path(mkdtemp(prefix='attempt-', dir=phase_dir))
                        isolated, driver, check_admission = start_driver(folder / 'assistant.sqlite3', attempt)
                    report_chat_stage('chat_context')
                    sid = evaluation_session(isolated, case)
                    check_admission(sid, case['prompt'], '驗收題')
                    if server is not None:
                        server.deadline = time.monotonic() + EVALUATION_CASE_SECONDS
                    before = calls
                    try:
                        reply = driver.ask(sid, case['prompt'], gate)
                        result = reply['content'].strip()
                    except EngineError as exc:
                        if exc.code != _OUTPUT_LIMIT['error'] or calls == before or gate.reason:
                            raise
                        gate.check()
                        result = _OUTPUT_LIMIT.copy()
                    answers.append(result)
                    calls_by_case.append(calls - before)
                    if on_case is not None:
                        gate.check()
                        on_case(answers[-1], calls_by_case[-1])
                    if calls == before:
                        raise EvaluationToolCase('驗收題已由本機流程處理，未呼叫模型。')
    except EngineError:
        if gate.reason:
            raise gate.reason
        raise
    gate.check()
    return answers, calls_by_case


def answer_match(answer, case):
    if answer == case['answer'].strip():
        return 'primary'
    if 'alternate_answer' in case and answer == case['alternate_answer'].strip():
        return 'alternate'
    return None


def assessment(suite, baseline, updated, *, holdouts=1):
    if len(suite) != len(baseline) or len(suite) != len(updated) or not valid_suite_size(len(suite), holdouts):
        raise ValueError('27B 驗收結果數量不符。')
    return {'baseline': [answer_match(answer, case) is not None for answer, case in zip(baseline, suite, strict=True)],
            'candidate': [answer_match(answer, case) is not None for answer, case in zip(updated, suite, strict=True)]}


def passes(result, *, holdouts=1):
    candidate = result['candidate']
    baseline = result['baseline']
    return (valid_suite_size(len(candidate), holdouts) and len(baseline) == len(candidate)
            and not all(baseline[:holdouts]) and all(baseline[holdouts:]) and all(candidate))


def called_model(calls, suite):
    return isinstance(calls, list) and len(calls) == len(suite) and all(type(count) is int and count > 0 for count in calls)


def matches_answers(outputs, cases):
    return (isinstance(outputs, list) and len(outputs) == len(cases)
            and all(answer_match(answer, case) is not None for answer, case in zip(outputs, cases, strict=True)))


def failed_retention_label(outputs, suite, *, holdouts=1):
    offset = holdouts + len(CONTROLS)
    controls = suite[offset:]
    missed = [str(index) for index, (answer, case) in enumerate(
        zip(outputs[offset:], controls, strict=True), 1) if answer_match(answer, case) is None]
    if missed:
        return '自訂舊技能對照' + (' ' + '、'.join(missed) if len(controls) > 1 else '')
    return None


def saved_progress(manifest, receipt, phase):
    key = phase + '_progress'
    if key not in receipt:
        return []
    progress = receipt[key]
    cases = manifest['suite'] + manifest['items']
    if (not isinstance(progress, dict) or not isinstance(rows := progress.get('rows'), list)
            or len(rows) > len(cases) or any(not isinstance(row, list) or len(row) != 2
                or type(row[1]) is not int or row[1] < 0
                or not (isinstance(row[0], str) or row[0] == _OUTPUT_LIMIT and row[1] > 0) for row in rows)
            or progress.get('sha256') != progress_hash(receipt, rows, phase)):
        label = '底座' if phase == 'baseline' else '重載'
        raise ValueError(f'已保存的{label}驗收進度無法核對。')
    return rows


def progress_hash(receipt, rows, phase):
    identity = 'baseline_evaluation_v1' if phase == 'baseline' else receipt['adapter_sha256']
    return queue.digest([receipt['manifest_sha256'], identity, rows])


def _progress_record(receipt, rows, phase):
    return {'rows': rows, 'sha256': progress_hash(receipt, rows, phase)}


def _measurement_record(receipt, phase, scores, measurements):
    return {'rows': measurements, 'sha256': queue.digest([progress_hash(receipt, scores, phase), measurements])}


def _saved_measurements(receipt, phase, scores):
    record = receipt.get(phase + '_measurements')
    if (not isinstance(record, dict) or set(record) != {'rows', 'sha256'}
            or not isinstance(rows := record['rows'], list) or not 1 <= len(rows) <= len(scores)):
        return []
    for index, row in enumerate(rows):
        if row is None:
            continue
        if not isinstance(row, dict):
            return []
        fields = row.keys() - {'inference', 'requests'}
        if fields not in ({'elapsed_ms'}, {'elapsed_ms', 'input_tokens', 'output_tokens'}):
            return []
        values = [row[key] for key in fields]
        if 'requests' in row:
            requests = row['requests']
            score = scores[index]
            if (not isinstance(requests, list) or not requests or score is None or len(requests) != score[1]
                    or any(not isinstance(item, dict) or set(item) != {'request_sha256', 'adapter_neutral_sha256'}
                           or not all(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) for value in item.values())
                           for item in requests)):
                return []
        if 'inference' in row:
            inference = row['inference']
            if not isinstance(inference, dict) or set(inference) != {'input_ms', 'generation_ms'}:
                return []
            values.extend(inference.values())
        if (any(type(value) is not int or not 0 <= value < 2**53 for value in values)
                or min(row.get('input_tokens', 1), row.get('output_tokens', 1)) <= 0):
            return []
    try:
        expected = _measurement_record(receipt, phase, scores[:len(rows)], rows)
    except KeyError:
        return []
    return rows if record == expected else []


def _case_measurement(started, calls, reports, requests):
    measured = {'elapsed_ms': round((time.monotonic() - started) * 1000)}
    if calls > 0 and len(requests) == calls:
        measured['requests'] = list(requests)
    if calls <= 0 or len(reports) != calls:
        return measured
    inputs, outputs, inference = zip(*reports, strict=True)
    if all(type(value) is int and 0 < value < 2**53 for value in (*inputs, *outputs)):
        input_total, output_total = sum(inputs), sum(outputs)
        if max(input_total, output_total) < 2**53:
            measured.update(input_tokens=input_total, output_tokens=output_total)
    if all(row is not None for row in inference):
        combined = {key: sum(row[key] for row in inference) for key in inference[0]}
        if max(combined.values()) < 2**53:
            measured['inference'] = combined
    return measured


def record_scores(store, path, manifest, gate, receipt, *, adapter=None):
    cases = [case for _, case in manifest_evaluation_cases(manifest)]
    phase = 'candidate' if adapter is not None else 'baseline'
    label = '重載驗收' if phase == 'candidate' else '底座驗收'
    key = phase + '_progress'
    rows = saved_progress(manifest, receipt, phase)
    reused = reused_baseline_positions(store, manifest) if phase == 'baseline' else {}
    check_reused_rows(rows, reused)
    measurements = list(_saved_measurements(receipt, phase, rows))
    measurements.extend([None] * (len(rows) - len(measurements)))

    def persist_evaluation(changes):
        try:
            save_receipt(path, {**receipt, **changes})
        except OSError as exc:
            saved = len(receipt.get(key, {}).get('rows', ()))
            raise batches.Stopped(f'{label}寫入未完成，已保存 {saved}/{len(cases)} 題。可從同批次續做。') from exc
        receipt.update(changes)

    def save_progress(next_rows, measurement=None):
        changes = {key: _progress_record(receipt, next_rows, phase)}
        next_measurements = measurements.copy()
        if measurement is not None:
            next_measurements.append(measurement)
        next_measurements.extend([None] * (len(next_rows) - len(next_measurements)))
        if any(row is not None for row in next_measurements):
            changes[phase + '_measurements'] = _measurement_record(receipt, phase, next_rows, next_measurements)
        persist_evaluation(changes)
        measurements[:] = next_measurements

    def include_reused(prefix):
        while len(prefix) in reused:
            prefix.append(reused[len(prefix)])
        return prefix

    def checkpoint(answer, calls):
        nonlocal started
        measurement = _case_measurement(started, calls, reports, requests)
        reports.clear()
        requests.clear()
        save_progress(include_reused([*receipt[key]['rows'], [answer, calls]]), measurement)
        started = time.monotonic()

    pending = [index for index in range(len(rows), len(cases)) if index not in reused]
    remaining = [cases[index] for index in pending]
    initial = include_reused(list(rows))
    if key not in receipt or initial != rows:
        save_progress(initial)

    def observe(stage):
        position = len(receipt[key]['rows']) + 1
        if position > len(cases):
            return
        current = {'phase': phase, 'stage': stage, 'question': position, 'total': len(cases)}
        previous = receipt.get('evaluation_activity', {})
        if any(previous.get(field) != value for field, value in current.items()):
            persist_evaluation({'evaluation_activity': {**current, 'started_at': time.time()}})

    try:
        with observe_evaluation_stages(observe), capture_evaluation_reports() as (reports, requests):
            started = time.monotonic()
            parent = continuation_adapter(store, manifest) if phase == 'baseline' else None
            options = {'adapter': parent, 'phase': 'baseline'} if parent else {'adapter': adapter}
            answers, calls = score(store, path, remaining, gate, on_case=checkpoint, **options) if remaining else ([], [])
            if parent:
                continuation_adapter(store, manifest)
    except EngineError as exc:
        reason = {
            'timeout': '已達時限',
            'local_process_failed': '已退出',
            'local_gpu_busy': '暫時無法取得 GPU',
        }.get(exc.code)
        if reason is None:
            raise
        count = len(receipt[key]['rows'])
        raise batches.Stopped(f'{label}的本機模型{reason}，已保存 {count}/{len(cases)} 題。') from exc
    if len(answers) != len(pending) or len(calls) != len(pending):
        raise ValueError('27B 驗收回覆或模型呼叫數量不符。')
    fresh = dict(zip(pending, zip(answers, calls, strict=True), strict=True))
    completed = [*rows, *((reused[index] if index in reused else fresh[index]) for index in range(len(rows), len(cases)))]
    answers = [row[0] for row in completed]
    calls = [row[1] for row in completed]
    split = len(manifest['suite'])
    results = {phase: answers[:split], phase + '_calls': calls[:split],
               phase + '_examples': answers[split:], phase + '_example_calls': calls[split:]}
    return results, called_model(calls, cases)


def current_evaluation(manifest, receipt):
    return (manifest.get('evaluation') == evaluation_profile()
            and all(called_model(receipt.get(phase + '_calls'), manifest['suite'])
                    and called_model(receipt.get(phase + '_example_calls'), manifest['items'])
                    for phase in ('baseline', 'candidate')))


def baseline_answers_saved(manifest, receipt):
    suite, items = manifest['suite'], manifest['items']
    return (isinstance(suite, list) and valid_suite_size(len(suite), holdout_count(manifest))
            and isinstance(items, list) and 1 <= len(items) <= 8
            and called_model(receipt.get('baseline_calls'), suite)
            and called_model(receipt.get('baseline_example_calls'), items)
            and isinstance(examples := receipt.get('baseline_examples'), list) and len(examples) == len(items)
            and isinstance(baseline := receipt.get('baseline'), list) and len(baseline) == len(suite)
            and all(isinstance(answer, str) and answer.strip() for answer in (*baseline, *examples)))


def baseline_allows_fit(manifest, receipt):
    suite = manifest['suite']
    held_out = holdout_count(manifest)
    return (baseline_answers_saved(manifest, receipt)
            and not matches_answers(receipt['baseline'][:held_out], suite[:held_out])
            and matches_answers(receipt['baseline'][held_out:], suite[held_out:]))


def replacement_holdout_advice(manifest, receipt):
    if not baseline_answers_saved(manifest, receipt) or not matches_answers(receipt['baseline'], manifest['suite']):
        return None
    items = manifest['items']
    missed = sum(answer != row['answer'].strip() for answer, row in zip(receipt['baseline_examples'], items, strict=True))
    if missed:
        return f'底座已答對驗收題，但仍有 {missed}/{len(items)} 筆已確認更正未答對。請換一道與這些更正相關的獨立驗收題。'
    return None


def reusable_baseline(store, manifest, job_id):
    if job_id == manifest.get('id'):
        raise ValueError('底座紀錄必須來自另一個批次。')
    earlier, receipt = read_job(job_path(store.path.parent, job_id))
    if ('parent_adapter' in earlier or receipt.get('status') not in ('already_correct', 'needs_new_holdout')
            or not replacement_holdout_advice(earlier, receipt)):
        raise ValueError('原批次缺少可沿用的底座驗收紀錄。')
    settings = ('base_sha256', 'evaluation')
    prior_count, new_count = holdout_count(earlier), holdout_count(manifest)
    control_cases = manifest['suite'][new_count:]
    if (any(earlier.get(key) != manifest[key] for key in settings)
            or earlier['suite'][prior_count:] != control_cases
            or (any(case.get('recall') is True for case in control_cases)
                and earlier.get('recall_profile_policy') != manifest.get('recall_profile_policy'))):
        raise ValueError('底座、驗收設定或舊技能題已變更，請使用一般新批次。')
    old = {row['id']: row for row in earlier['items']}
    new = {row['id']: row for row in manifest['items']}
    if old != new or len(old) != len(earlier['items']) or len(new) != len(manifest['items']):
        raise ValueError('沿用底座紀錄需使用同一組確認更正及版本。')
    before = earlier['suite'][:prior_count]
    after = manifest['suite'][:new_count]

    def already_checked(case):
        question = case['prompt']
        scope = evaluation_question_scope(question)
        history = history_key(case)
        return any(history_key(old) == history and (normalize_prompt(old['prompt']) == normalize_prompt(question)
                   or scope is not None and evaluation_question_scope(old['prompt']) == scope) for old in before)

    if all(already_checked(case) for case in after):
        raise ValueError('請使用不同的驗收題。只改禮貌詞或語氣詞仍算原題。')
    controls = [[answer, count] for answer, count in
                zip(receipt['baseline'][prior_count:], receipt['baseline_calls'][prior_count:], strict=True)]
    examples = {row['id']: [answer, count] for row, answer, count in
                zip(earlier['items'], receipt['baseline_examples'], receipt['baseline_example_calls'], strict=True)}
    rows = controls + [examples[row['id']] for row in manifest['items']]
    return {'job': job_id, 'sha256': queue.digest([receipt['manifest_sha256'], rows])}, rows


def _saved_fixed_controls(manifest, receipt):
    finished = ('cancelled', 'interrupted', 'validated', 'rejected', 'already_correct', 'needs_new_holdout', 'stale', 'failed')
    if (receipt.get('status') not in finished
            or 'parent_adapter' in manifest
            or manifest.get('baseline_reuse') is not None or manifest.get('evaluation') != evaluation_profile()
            or not baseline_answers_saved(manifest, receipt)):
        return []
    start = holdout_count(manifest)
    end = start + len(CONTROLS)
    answers = receipt['baseline'][start:end]
    if manifest['suite'][start:end] != list(CONTROLS) or not matches_answers(answers, CONTROLS):
        return []
    return [[answer, calls] for answer, calls in zip(answers, receipt['baseline_calls'][start:end], strict=True)]


def reusable_controls(store, manifest, job_id):
    if job_id == manifest.get('id'):
        raise ValueError('底座對照需來自另一個批次。')
    earlier, receipt = read_job(job_path(store.path.parent, job_id))
    if (earlier['base_sha256'] != manifest['base_sha256'] or earlier.get('evaluation') != manifest['evaluation']
            or not (rows := _saved_fixed_controls(earlier, receipt))):
        raise ValueError('原批次的固定底座對照無法核對。請重新驗收底座。')
    return {'kind': 'fixed_controls', 'job': job_id, 'sha256': queue.digest([receipt['manifest_sha256'], rows])}, rows


def reused_baseline_rows(store, manifest):
    reference = manifest.get('baseline_reuse')
    if reference is None:
        return []
    message = '沿用的底座驗收紀錄已變更或無法核對。請使用一般新批次。'
    try:
        reuse = reusable_controls if reference.get('kind') == 'fixed_controls' else reusable_baseline
        observed, rows = reuse(store, manifest, reference['job'])
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        raise CandidateUnavailable('checkpoint_unverified', message) from exc
    if reference != observed:
        raise CandidateUnavailable('checkpoint_unverified', message)
    return rows


def reused_baseline_positions(store, manifest):
    return dict(enumerate(reused_baseline_rows(store, manifest), holdout_count(manifest)))


def check_reused_rows(rows, reused):
    if any(rows[index] != row for index, row in reused.items() if index < len(rows)):
        raise CandidateUnavailable('checkpoint_unverified', '新批次的底座進度與沿用紀錄不符。')


def check_reused_baseline(store, manifest, receipt):
    if not (reused := reused_baseline_positions(store, manifest)):
        return
    answers = receipt['baseline'] + receipt['baseline_examples']
    calls = receipt['baseline_calls'] + receipt['baseline_example_calls']
    rows = [[answer, count] for answer, count in zip(answers, calls, strict=True)]
    if len(rows) != len(manifest['suite']) + len(manifest['items']):
        raise CandidateUnavailable('checkpoint_unverified', '新批次的底座結果與沿用紀錄不符。')
    check_reused_rows(rows, reused)


def resume_ready(manifest, receipt):
    adapter = receipt.get('adapter_sha256')
    trained = receipt.get('trained_weights_sha256')
    return (receipt['status'] in ('cancelled', 'interrupted')
            and manifest.get('evaluation') == evaluation_profile()
            and isinstance(adapter, str) and re.fullmatch(r'[0-9a-f]{64}', adapter) is not None
            and isinstance(trained, str) and re.fullmatch(r'[0-9a-f]{64}', trained) is not None
            and baseline_allows_fit(manifest, receipt))


def conversion_resume_ready(path, manifest, receipt):
    trained = receipt.get('trained_weights_sha256')
    stage = receipt.get('interrupted_stage')
    recorded_fit = (stage in ('converting', 'waiting') and isinstance(trained, str)
                    and re.fullmatch(r'[0-9a-f]{64}', trained) is not None and 'conversion_inputs_sha256' in receipt)
    saved_fit = stage == 'training' and (path / 'fit.json').is_file()
    return (receipt['status'] in ('cancelled', 'interrupted')
            and manifest.get('evaluation') == evaluation_profile()
            and (recorded_fit or saved_fit)
            and 'adapter_sha256' not in receipt and 'candidate_progress' not in receipt
            and baseline_allows_fit(manifest, receipt))


def has_fit_completion_evidence(path):
    return any(artifact.exists() or artifact.is_symlink() for artifact in (path / 'fit.json', path / 'adapter.gguf'))


def fit_restart_ready(path, manifest, receipt):
    stage = receipt.get('interrupted_stage')
    fit_stage = stage == 'training' or (stage == 'waiting' and receipt.get('fit_restart_pending') is True)
    later_results = {'trained_weights_sha256', 'conversion_inputs_sha256', 'adapter_sha256',
                     'candidate_progress', 'candidate', 'candidate_calls', 'candidate_examples',
                     'candidate_example_calls', 'assessment'}
    return (receipt['status'] in ('cancelled', 'interrupted') and fit_stage
            and manifest.get('train_revision') == TRAIN_REVISION
            and manifest.get('evaluation') == evaluation_profile()
            and not later_results.intersection(receipt)
            and not has_fit_completion_evidence(path)
            and baseline_allows_fit(manifest, receipt))


def incomplete_fit_outputs(path):
    root = path.resolve()
    archive = path / 'fit-attempts'
    outputs = [path / name for name in FIT_ATTEMPT_OUTPUTS]
    present = [source for source in outputs if source.exists() or source.is_symlink()]
    if (archive.resolve() != root / archive.name or (archive.exists() and not archive.is_dir())
            or any(source.resolve() != root / source.name for source in present)):
        raise CandidateUnavailable('fit_restart_unverified', '無法核對上次微調的檔案位置。')
    return present


def archive_fit_attempt(path):
    if has_fit_completion_evidence(path):
        raise CandidateUnavailable('fit_restart_unverified', '微調結果已變更，請重新核對學習批次。')
    outputs = incomplete_fit_outputs(path)
    if outputs:
        folder = path / 'fit-attempts' / uuid.uuid4().hex
        try:
            folder.mkdir(parents=True)
            if folder.resolve().parent != path.resolve() / 'fit-attempts':
                raise CandidateUnavailable('fit_restart_unverified', '無法核對上次微調的封存位置。')
            for source in outputs:
                source.rename(folder / source.name)
        except OSError as exc:
            raise batches.Stopped('無法封存上次的微調檔案，請核對檔案是否仍由其他程式開啟。') from exc


def fit_checkpoint(path, manifest):
    try:
        return qwen27_checkpoints.current(path, manifest)
    except (OSError, ValueError, RecursionError) as exc:
        raise CandidateUnavailable('fit_checkpoint_unverified', '上次微調的檢查點無法核對。') from exc


def baseline_resume_ready(manifest, receipt):
    stage = receipt.get('interrupted_stage')
    # Older receipts can stop before the initial checkpoint is written.
    later_results = {'baseline', 'baseline_calls', 'baseline_examples', 'baseline_example_calls',
                     'trained_weights_sha256', 'conversion_inputs_sha256', 'adapter_sha256',
                     'candidate_progress', 'candidate', 'candidate_calls', 'candidate_examples',
                     'candidate_example_calls', 'assessment'}
    return (receipt['status'] in ('cancelled', 'interrupted')
            and stage in ('baseline', 'waiting')
            and manifest.get('evaluation') == evaluation_profile()
            and ('baseline_progress' in receipt or 'evaluation_activity' not in receipt)
            and not later_results.intersection(receipt))


def check_saved_fit(path, receipt):
    message = '已保存的 LoRA 訓練結果無法核對。'
    trained = receipt.get('trained_weights_sha256')
    if not isinstance(trained, str) or not re.fullmatch(r'[0-9a-f]{64}', trained):
        raise CandidateUnavailable('fit_unverified', message)
    report_path = path / 'fit.json'
    try:
        fit = read_json(report_path)
        if 'conversion_inputs_sha256' in receipt:
            hashes = receipt['conversion_inputs_sha256']
            if not isinstance(hashes, dict) or hashes.get('fit.json') != file_hash(report_path):
                raise ValueError(message)
    except (OSError, ValueError, RecursionError) as exc:
        raise CandidateUnavailable('fit_unverified', message) from exc
    if (not isinstance(fit, dict) or not isinstance(initial := fit.get('initial'), str) or not initial
            or initial == trained or fit.get('weights') != trained
            or not isinstance(steps := fit.get('steps'), list) or len(steps) < 2):
        raise CandidateUnavailable('fit_unverified', message)
    if 'manifest_sha256' in fit and fit['manifest_sha256'] != receipt.get('manifest_sha256'):
        raise CandidateUnavailable('fit_unverified', message)


def conversion_hashes(path):
    try:
        return {name: file_hash(path / name) for name in CONVERSION_INPUTS}
    except OSError as exc:
        raise CandidateUnavailable('conversion_inputs_unverified', '已保存的 LoRA 權重或轉檔設定無法核對。') from exc


def check_conversion_inputs(path, receipt):
    check_saved_fit(path, receipt)
    if conversion_hashes(path) != receipt['conversion_inputs_sha256']:
        raise CandidateUnavailable('conversion_inputs_unverified', '已保存的 LoRA 權重或轉檔設定無法核對。')


def _conversion_record(receipt, digest):
    return {'schema': 'qwen27_gguf_conversion_v1', 'manifest_sha256': receipt['manifest_sha256'],
            'conversion_inputs_sha256': receipt['conversion_inputs_sha256'], 'converter_sha256': CONVERTER_SHA256,
            'adapter_sha256': digest}


def recover_converted_adapter(path, receipt):
    """Return a published output only if its conversion and saved contents agree."""
    marker, adapter = path / CONVERSION_RECEIPT, path / 'adapter.gguf'
    try:
        if not marker.is_file() or not adapter.is_file():
            return None
        if marker.resolve() != marker or adapter.resolve() != adapter or adapter.stat().st_size == 0:
            return None
        record = read_json(marker, limit=4096)
        digest = record.get('adapter_sha256') if isinstance(record, dict) else None
        if (not isinstance(digest, str) or re.fullmatch('[0-9a-f]{64}', digest) is None
                or record != _conversion_record(receipt, digest) or file_hash(adapter) != digest):
            return None
        return digest
    except (OSError, ValueError, RecursionError):
        return None


def save_fit_result(path, manifest, report, *, check_sources=None):
    adapter_hashes = {name: file_hash(path / name) for name in FIT_ADAPTER_FILES}
    if check_sources is not None:
        check_sources()
    batches.save(path / 'fit.json', {**report, 'manifest_sha256': queue.digest(manifest),
                                    'adapter_files_sha256': adapter_hashes})


def recover_completed_fit(path, receipt, manifest):
    message = '微調完成紀錄、批次或已保存的 LoRA 檔案無法核對。'
    try:
        hashes = conversion_hashes(path)
        report = read_json(path / 'fit.json')
        if (not isinstance(report, dict) or report.get('manifest_sha256') != receipt['manifest_sha256']
                or report.get('adapter_files_sha256') != {name: hashes[name] for name in FIT_ADAPTER_FILES}
                or ('training_inputs' in manifest and report.get('training_inputs') != manifest['training_inputs'])
                or ('parent_adapter' in manifest and (report.get('parent_adapter') != manifest['parent_adapter']
                    or report.get('initial') != manifest['parent_adapter']['trained_weights_sha256']))):
            raise ValueError(message)
        recovered = {'trained_weights_sha256': report.get('weights'), 'conversion_inputs_sha256': hashes}
        check_conversion_inputs(path, {**receipt, **recovered})
    except (OSError, ValueError, RecursionError) as exc:
        raise CandidateUnavailable('conversion_inputs_unverified', message) from exc
    return recovered


def _adapter_description(description, job_id, digest):
    return {**description, 'confirmed_batch': True, 'adapter_batch': job_id, 'adapter_sha256': digest}


def baseline_description(manifest):
    from .qwen27_engine import engine_description

    if parent := manifest.get('parent_adapter'):
        return _adapter_description(engine_description(), parent['job'], parent['adapter_sha256'])
    return None


def _probe_candidate_input(store, path, manifest, receipt, cancel=None):
    from .qwen27_engine import engine_description

    completed = len(saved_progress(manifest, receipt, 'candidate'))
    cases = manifest_evaluation_cases(manifest)
    if completed == len(cases):
        return []
    description = _adapter_description(engine_description(), path.name, receipt['adapter_sha256'])
    budgets = probe_evaluation_routes(store.path.parent, cases[completed:], description=description, cancel=cancel)
    return [{'question': question, **budget} for question, budget in enumerate(budgets, completed + 1)]


def check_resume(store, path, manifest, receipt, *, phase, probe=False):
    check_question_scopes(manifest['items'], manifest['suite'])
    held_out = holdout_count(manifest)
    check_model_cases(manifest['items'], manifest['suite'], holdouts=held_out,
                      probe_dir=store.path.parent if probe and phase in ('conversion', 'fit') and 'parent_adapter' not in manifest else None,
                      recall_policy=manifest.get('recall_profile_policy'))
    if phase in ('baseline', 'fit'):
        continuation_adapter(store, manifest)
    if phase == 'baseline':
        if not baseline_resume_ready(manifest, receipt):
            raise ValueError('這個批次沒有可續做的底座驗收。')
        if any((path / name).exists() for name in ('fit.json', 'adapter', 'adapter.gguf')):
            raise CandidateUnavailable('training_artifacts_present', '批次已有訓練檔案，請重新核對目前階段。')
        rows = saved_progress(manifest, receipt, phase)
        reused = reused_baseline_positions(store, manifest)
        check_reused_rows(rows, reused)
        examples_current(store, manifest)
        if probe:
            pending = [case for index, case in enumerate(manifest_evaluation_cases(manifest))
                       if index >= len(rows) and index not in reused]
            if pending:
                probe_evaluation_routes(store.path.parent, pending, description=baseline_description(manifest))
        return
    if phase == 'conversion':
        if not conversion_resume_ready(path, manifest, receipt):
            raise ValueError('這個批次沒有可續做的 GGUF 轉檔。')
        check_reused_baseline(store, manifest, receipt)
        examples_current(store, manifest)
        if receipt.get('interrupted_stage') == 'training':
            return recover_completed_fit(path, receipt, manifest)
        check_conversion_inputs(path, receipt)
        return
    if phase == 'fit':
        if not fit_restart_ready(path, manifest, receipt):
            raise ValueError('這個批次沒有可續做的未完成微調。')
        check_reused_baseline(store, manifest, receipt)
        examples_current(store, manifest)
        incomplete_fit_outputs(path)
        fit_checkpoint(path, manifest)
        return
    if phase != 'candidate' or not resume_ready(manifest, receipt):
        raise ValueError('這個批次沒有可續查的重載驗收。')
    check_reused_baseline(store, manifest, receipt)
    saved_progress(manifest, receipt, phase)
    examples_current(store, manifest)
    check_saved_fit(path, receipt)
    message = 'GGUF 適配器檔案遺失或內容已變更，無法續做驗收。'
    try:
        actual = file_hash(path / 'adapter.gguf')
    except OSError as exc:
        raise CandidateUnavailable('adapter_unverified', message) from exc
    if actual != receipt['adapter_sha256']:
        raise CandidateUnavailable('adapter_unverified', message)
    if probe:
        return _probe_candidate_input(store, path, manifest, receipt)


def require_resume(store, job_id, *, phase):
    path = job_path(store.path.parent, job_id)
    manifest, receipt = read_job(path)
    check_resume(store, path, manifest, receipt, phase=phase, probe=True)
    if phase in ('baseline', 'fit'):
        check_batch_training_inputs(store, manifest)
    _recheck_resume_snapshot(store, path, manifest, receipt)


def _recheck_resume_snapshot(store, path, manifest, receipt):
    if read_job(path) != (manifest, receipt):
        raise CandidateUnavailable('checkpoint_unverified', '驗收紀錄已更新，請重新核對剩餘題目。')
    examples_current(store, manifest)


def candidate_preflight(store, job_id):
    from .qwen27_engine import REPLY_TOKENS

    path = job_path(store.path.parent, job_id)
    manifest, receipt = read_job(path)
    remaining = check_resume(store, path, manifest, receipt, phase='candidate', probe=True)
    model_assets()
    _recheck_resume_snapshot(store, path, manifest, receipt)
    progress = evaluation_summary(manifest, receipt)['evaluation_progress']
    return {'id': job_id, 'evaluation_progress': progress, 'remaining': remaining,
            'input_limit': CONTEXT - REPLY_TOKENS - 4}


def check_reload(store, path, manifest, gate, receipt, stage):
    adapter = path / 'adapter.gguf'
    if file_hash(adapter) != receipt['adapter_sha256']:
        raise batches.Stale('GGUF 適配器於驗收前變更。')
    stage('checking')
    gate.check()
    _probe_candidate_input(store, path, manifest, receipt, gate.cancel)
    gate.check()
    if file_hash(adapter) != receipt['adapter_sha256']:
        raise batches.Stale('GGUF 適配器於輸入核對期間變更。')
    results, used_model = record_scores(store, path, manifest, gate, receipt, adapter=adapter)
    if file_hash(adapter) != receipt['adapter_sha256']:
        raise batches.Stale('GGUF 適配器於驗收期間變更。')
    held_out = holdout_count(manifest)
    updated = results['candidate']
    result = assessment(manifest['suite'], receipt['baseline'], updated, holdouts=held_out)
    results['assessment'] = result
    gate.check()
    if manifest['evaluation'] != evaluation_profile():
        raise batches.Stale('網頁聊天驗收設定已變更，請重新準備批次。')
    check_saved_fit(path, receipt)
    check_reused_baseline(store, manifest, receipt)
    error = None
    if not used_model:
        error = '至少一項重載驗收由本機工具處理，需使用可測模型作答的驗收題。'
    elif _OUTPUT_LIMIT in (*updated, *results['candidate_examples']):
        error = '重載驗收有題目達到輸出上限，候選無法選用。'
    elif (comparison := request_match_summary(manifest, {**receipt, **results})) and comparison['matched'] != comparison['total']:
        error = ('原適配器和新候選的實際模型請求只核對一致 '
                 f'{comparison["matched"]}/{comparison["total"]} 題，候選無法選用。')
    elif label := failed_retention_label(updated, manifest['suite'], holdouts=held_out):
        error = f'候選在{label}退步，無法選用。'
    elif not matches_answers(results['candidate_examples'], manifest['items']):
        error = '重載後至少有一筆已確認更正未答對。'
    elif held_out > 1 and (missed := [str(index) for index, passed in enumerate(result['candidate'][:held_out], 1) if not passed]):
        error = f'候選未通過第 {"、".join(missed)} 道未見題，無法選用。'
    if error is not None:
        results['error'] = error
    status = 'validated' if error is None and passes(result, holdouts=held_out) else 'rejected'
    gate.check()
    stage(status, evaluation=('candidate', results))


def convert_and_reload(store, path, manifest, gate, receipt, stage):
    python, converter = prepared_training_assets(manifest)
    check_conversion_inputs(path, receipt)
    if digest := recover_converted_adapter(path, receipt):
        gate.check()
        receipt['adapter_sha256'] = digest
        check_reload(store, path, manifest, gate, receipt, stage)
        return
    stage('converting')
    try:
        with TemporaryDirectory(dir=path, prefix='conversion-') as temporary:
            workspace = Path(temporary)
            staged_adapter = workspace / 'adapter'
            staged_adapter.mkdir()
            for name in CONVERSION_INPUTS[1:]:
                dest = workspace / name
                copyfile(path / name, dest)
                if file_hash(dest) != receipt['conversion_inputs_sha256'][name]:
                    raise CandidateUnavailable('conversion_inputs_unverified', '已保存的 LoRA 權重或轉檔設定無法核對。')
            output = workspace / 'adapter.gguf'
            worker = ROOT / 'scripts/learning/qwen27_convert.py'
            process_job(path, 'convert', [python, '-E', '-s', worker, converter, '--base', ASSETS / 'train', '--outfile',
                        output, '--outtype', 'f32', staged_adapter], gate)
            prepared_training_assets(manifest)
            if not output.is_file() or output.stat().st_size == 0:
                raise ValueError('未產出可重載的 GGUF 適配器。')
            check_conversion_inputs(path, receipt)
            digest = file_hash(output)
            gate.check()
            # Flush the expected output identity before the final file can become visible.
            record = _conversion_record(receipt, digest)
            checkpoint_state.commit_bytes(path / CONVERSION_RECEIPT, queue.encoded(record).encode('utf-8'))
            gate.check()
            output.replace(path / 'adapter.gguf')
            receipt['adapter_sha256'] = digest
    except OSError as exc:
        check_conversion_inputs(path, receipt)
        if 'adapter_sha256' in receipt:
            raise batches.Stopped('GGUF 已保存，轉檔暫存未能清理。可續做重載驗收。') from exc
        raise batches.Stopped(_CONVERSION_WRITE_INTERRUPTED) from exc
    check_reload(store, path, manifest, gate, receipt, stage)


def fit_and_reload(store, path, manifest, gate, receipt, stage, *, restart=False, baseline_results=None):
    # Baseline inference and idle waiting can outlast the earlier asset check.
    python, _ = prepared_training_assets(manifest)
    gate.check()
    checkpoint = None
    if restart:
        checkpoint = fit_checkpoint(path, manifest)
        archive_fit_attempt(path)
        receipt.pop('fit_restart_pending', None)
    stage('training', evaluation=('baseline', baseline_results) if baseline_results is not None else None)
    command = [python, '-I', ROOT / 'scripts/learning/qwen27_worker.py',
               '--manifest-sha256', queue.digest(manifest), '--source-database', store.path.resolve(), '--checkpoint-fit']
    if checkpoint:
        command.extend(('--resume-checkpoint', checkpoint['sha256']))
    command.append(path)
    try:
        process_job(path, 'fit', command, gate, gpu=True)
    except ValueError:
        prepared_training_assets(manifest)
        check_batch_training_inputs(store, manifest)
        raise
    receipt.update(recover_completed_fit(path, receipt, manifest))
    convert_and_reload(store, path, manifest, gate, receipt, stage)


def run(store, job_id, cancel=None, *, on_progress=None, sensor=idle_learning.idle_sample,
        idle_seconds=IDLE_SECONDS, wait_seconds=WAIT_SECONDS, work_seconds=WORK_SECONDS, resume=None,
        interactive_evaluation=False):
    if interactive_evaluation and resume != 'candidate':
        raise ValueError('使用模型模式只可續做已保存的候選驗收。')
    require_web_model('chat' if interactive_evaluation else 'training')
    path = job_path(store.path.parent, job_id)
    with batches.owner(path):
        manifest, receipt = read_job(path)
        if resume:
            recovered = check_resume(store, path, manifest, receipt, phase=resume, probe=resume != 'candidate')
            receipt['last_interruption'] = {key: receipt.pop(key) for key in ('status', 'error', 'ended', 'interrupted_stage',
                                                                           'evaluation_activity')
                                            if key in receipt}
            receipt['resume_count'] = receipt.get('resume_count', 0) + 1
            if recovered:
                receipt.update(recovered)
            if resume == 'fit':
                receipt['fit_restart_pending'] = True
        elif receipt['status'] != 'prepared':
            raise ValueError('這個閒置批次已開始過，請建立新批次。')
        gate = (EvaluationGate(store, manifest, cancel, work_seconds) if interactive_evaluation else
                IdleGate(store, manifest, cancel, sensor, idle_seconds, wait_seconds, work_seconds))

        def stage(status, *, evaluation=None):
            next_receipt = {**receipt, 'status': status}
            if status in ('waiting', 'training', 'converting'):
                next_receipt.pop('evaluation_activity', None)
            if evaluation is not None:
                phase, results = evaluation
                next_receipt.update(results)
                next_receipt.pop(phase + '_progress', None)
            if status not in ACTIVE_STAGES:
                next_receipt['ended'] = time.time()
            try:
                save_receipt(path, next_receipt)
            except OSError as exc:
                if evaluation is None:
                    raise
                label = '底座' if phase == 'baseline' else '重載'
                raise batches.Stopped(f'{label}驗收結果未能寫入。可從同批次續做並核對已保存的作答。') from exc
            receipt.clear()
            receipt.update(next_receipt)
            if on_progress:
                on_progress(status)

        if not resume:
            receipt['started'] = time.time()
        receipt['automatic_activation'] = False
        try:
            if manifest.get('evaluation') != evaluation_profile():
                raise batches.Stale('網頁聊天驗收設定已變更，請重新準備批次。')
            if interactive_evaluation:
                check_reload(store, path, manifest, gate, receipt, stage)
                return receipt
            if not resume:
                check_question_scopes(manifest['items'], manifest['suite'])
                check_model_cases(manifest['items'], manifest['suite'], holdouts=holdout_count(manifest),
                                  probe_dir=store.path.parent if 'parent_adapter' not in manifest else None,
                                  recall_policy=manifest.get('recall_profile_policy'))
                if 'parent_adapter' in manifest:
                    continuation_adapter(store, manifest)
                    probe_evaluation_routes(store.path.parent, manifest_evaluation_cases(manifest),
                                            description=baseline_description(manifest))
            if resume in (None, 'baseline', 'fit'):
                check_batch_training_inputs(store, manifest)
            stage('waiting')
            gate.wait()
            if manifest['evaluation'] != evaluation_profile():
                raise batches.Stale('網頁聊天驗收設定已變更，請重新準備批次。')
            prepared_training_assets(manifest)
            if resume == 'candidate':
                check_saved_fit(path, receipt)
                check_reload(store, path, manifest, gate, receipt, stage)
                return receipt
            if resume == 'conversion':
                convert_and_reload(store, path, manifest, gate, receipt, stage)
                return receipt
            if resume == 'fit':
                fit_and_reload(store, path, manifest, gate, receipt, stage, restart=True)
                return receipt
            if 'baseline_progress' not in receipt:
                receipt['baseline_progress'] = _progress_record(receipt, [], 'baseline')
            stage('baseline')
            suite = manifest['suite']
            held_out = holdout_count(manifest)
            results, used_model = record_scores(store, path, manifest, gate, receipt)
            baseline = results['baseline']
            completed = {**receipt, **results}
            check_reused_baseline(store, manifest, completed)
            if manifest['evaluation'] != evaluation_profile():
                raise batches.Stale('網頁聊天驗收設定已變更，請重新準備批次。')
            status = 'rejected'
            if not used_model:
                results['error'] = '驗收題和已確認例子都需經過本機模型作答，請核對題目。'
            elif _OUTPUT_LIMIT in (*baseline, *results['baseline_examples']):
                results['error'] = '底座驗收有題目達到輸出上限，這批已在微調前停止。'
            elif not matches_answers(baseline[held_out:], suite[held_out:]):
                label = failed_retention_label(baseline, suite, holdouts=held_out) or '舊技能對照'
                results['error'] = f'底座未通過{label}，這批已在微調前停止。'
            elif matches_answers(baseline[:held_out], suite[:held_out]):
                if advice := replacement_holdout_advice(manifest, completed):
                    results['error'] = advice
                    status = 'needs_new_holdout'
                else:
                    status = 'already_correct'
            else:
                fit_and_reload(store, path, manifest, gate, receipt, stage, baseline_results=results)
                return receipt
            gate.check()
            stage(status, evaluation=('baseline', results))
        except EvaluationInputTooLarge as exc:
            receipt['error'] = str(exc)
            receipt['evaluation_input_rejected'] = True
            stage('failed')
        except EvaluationToolCase as exc:
            receipt['error'] = str(exc)
            stage('rejected')
        except TrainingInputRejected as exc:
            receipt['error'] = str(exc)
            stage('rejected')
        except (batches.Stale, CandidateUnavailable) as exc:
            receipt['error'] = str(exc)
            stage('stale')
        except (batches.Stopped, ModelPowerRequired) as exc:
            receipt['error'] = str(exc)
            receipt['interrupted_stage'] = receipt['status']
            stage('cancelled')
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, sqlite3.Error) as exc:
            receipt['error'] = str(exc)
            if cancel and cancel.is_set():
                receipt['interrupted_stage'] = receipt['status']
                stage('cancelled')
            else:
                stage('failed')
        return receipt


def check_candidate(store, path, manifest, receipt, *, verify_file=False):
    if receipt['status'] == 'validated':
        if not current_evaluation(manifest, receipt):
            raise CandidateUnavailable('needs_chat_validation', '此候選需用目前網頁聊天設定重新驗收。')
        check_question_scopes(manifest['items'], manifest['suite'])
        check_model_cases(manifest['items'], manifest['suite'], holdouts=holdout_count(manifest))
    adapter = path / 'adapter.gguf'
    digest = receipt.get('adapter_sha256')
    held_out = holdout_count(manifest)
    try:
        passed = (receipt['status'] == 'validated'
                  and baseline_allows_fit(manifest, receipt)
                  and passes(assessment(manifest['suite'], receipt['baseline'], receipt['candidate'], holdouts=held_out),
                             holdouts=held_out)
                  and matches_answers(receipt['candidate_examples'], manifest['items']))
    except (ValueError, TypeError, KeyError, AttributeError):
        passed = False
    if not passed or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise CandidateUnavailable('candidate_unavailable', '只可選用已通過完整驗收的 27B 適配器。')
    if (comparison := request_match_summary(manifest, receipt)) and comparison['matched'] != comparison['total']:
        raise CandidateUnavailable('needs_chat_validation', '無法核對接續前後的實際模型請求一致。')
    check_reused_baseline(store, manifest, receipt)
    check_saved_fit(path, receipt)
    try:
        examples_current(store, manifest)
    except (ValueError, TypeError, KeyError, sqlite3.Error) as exc:
        raise CandidateUnavailable('source_changed', '此適配器使用的更正已撤回、改版或無法核對。請改用底座或其他可用模型。') from exc
    if not adapter.is_file():
        raise CandidateUnavailable('candidate_unavailable', '找不到此適配器的本機檔案。請改用底座或其他可用模型。')
    if verify_file:
        try:
            actual = file_hash(adapter)
        except OSError as exc:
            raise CandidateUnavailable('candidate_unavailable', '無法讀取此適配器的本機檔案。') from exc
        if actual != digest:
            raise CandidateUnavailable('candidate_unavailable', '此適配器的本機檔案已變更。請改用底座或其他可用模型。')
    return adapter, digest


def available_candidate(store, job_id, *, verify_file=False):
    path = job_path(store.path.parent, job_id)
    return check_candidate(store, path, *read_job(path), verify_file=verify_file)


def continuation_snapshot(store, job_id, items):
    path = job_path(store.path.parent, job_id)
    if path.resolve() != path:
        raise batches.Stale('原適配器的批次位置無法核對。')
    manifest, receipt = read_job(path)
    selected = {row['id']: row for row in items}
    if any(selected.get(row['id']) != row for row in manifest['items']):
        raise ValueError('接續微調需保留原適配器使用的所有有效更正版次。')
    adapter, digest = check_candidate(store, path, manifest, receipt, verify_file=True)
    prepared_training_assets(manifest)
    check_conversion_inputs(path, receipt)
    pin = {'job': job_id, 'manifest_sha256': receipt['manifest_sha256'], 'adapter_sha256': digest,
           'trained_weights_sha256': receipt['trained_weights_sha256'],
           'training_files': {name: receipt['conversion_inputs_sha256'][name] for name in FIT_ADAPTER_FILES}}
    return pin, adapter


def continuation_adapter(store, manifest):
    if 'parent_adapter' not in manifest:
        return None
    pin = manifest['parent_adapter']
    if not isinstance(pin, dict) or pin.get('job') == manifest.get('id'):
        raise batches.Stale('原適配器的保存來源無法核對。')
    snapshot, adapter = continuation_snapshot(store, pin.get('job'), manifest['items'])
    if snapshot != pin:
        raise batches.Stale('原適配器的權重或批次自準備後已有變更。')
    return adapter


def verified_candidate(data_dir, job_id):
    from scripts.learning.qwen27_worker import FitSourceReader

    source = FitSourceReader(Path(data_dir) / 'assistant.sqlite3')
    return available_candidate(source, job_id, verify_file=True)


def observed_job(path):
    manifest, receipt = read_job(path)
    if receipt['status'] not in ACTIVE_STAGES:
        return manifest, receipt
    acquired = False
    try:
        with batches.owner(path):
            acquired = True
            manifest, receipt = read_job(path)
            if receipt['status'] in ACTIVE_STAGES:
                receipt.update(status='interrupted', interrupted_stage=receipt['status'], ended=time.time(),
                               error='本機學習程序已失去批次工作鎖。')
                save_receipt(path, receipt)
            return manifest, receipt
    except sqlite3.OperationalError as exc:
        if (acquired or (getattr(exc, 'sqlite_errorcode', 0) & 255)
                not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)):
            raise
        return read_job(path)


def saved_phase(receipt, phase, *, examples, size, index):
    answers = receipt.get(phase + ('_examples' if examples else ''))
    if not isinstance(answers, list) or len(answers) != size:
        return None
    counts = receipt.get(phase + ('_example_calls' if examples else '_calls'))
    count = _recorded_call_count(counts[index]) if isinstance(counts, list) and len(counts) == size else None
    answer = answers[index]
    if isinstance(answer, str) or answer == _OUTPUT_LIMIT and count:
        return {'answer': answer, 'model_calls': count}
    return None


def _recorded_call_count(count):
    return count if type(count) is int and 0 <= count < 2**53 else None


def _evaluation_results(manifest, receipt, *, strict=False):
    suite, items = manifest['suite'], manifest['items']
    held_out = holdout_count(manifest)
    if (not isinstance(suite, list) or not valid_suite_size(len(suite), held_out)
            or not isinstance(items, list) or not 1 <= len(items) <= 8):
        raise ValueError('學習批次的驗收題資料不符。')
    total = len(suite) + len(items)
    reference = manifest.get('baseline_reuse')
    if reference is not None and (not isinstance(reference, dict) or not isinstance(reference.get('job'), str)):
        raise ValueError('底座沿用參考無法核對。')
    reuse_end = held_out + len(CONTROLS) if reference and reference.get('kind') == 'fixed_controls' else total
    phases = {}
    for phase in ('baseline', 'candidate'):
        try:
            progress = saved_progress(manifest, receipt, phase)
        except (ValueError, KeyError):
            if strict:
                raise
            phases[phase] = None
            continue
        cases = []
        for size, examples in ((len(suite), False), (len(items), True)):
            for index in range(size):
                position = len(cases)
                result = saved_phase(receipt, phase, examples=examples, size=size, index=index)
                if result is None and position < len(progress):
                    answer, count = progress[position]
                    result = {'answer': answer, 'model_calls': _recorded_call_count(count)}
                if result and phase == 'baseline' and reference and held_out <= position < reuse_end:
                    result['reused_from'] = reference['job']
                cases.append(result)
        if phase + '_measurements' in receipt:
            scores = [[row['answer'], row['model_calls']] if row is not None else None for row in cases]
            for index, measurement in enumerate(_saved_measurements(receipt, phase, scores)):
                result = cases[index]
                if measurement is not None and result is not None and 'reused_from' not in result:
                    result['measurement'] = measurement
        phases[phase] = cases
    return total, phases


def _evaluation_progress(total, phases):
    return {'total': total, **{phase: None if rows is None else sum(row is not None for row in rows)
                              for phase, rows in phases.items()}}


def evaluation_progress(manifest, receipt):
    return _evaluation_progress(*_evaluation_results(manifest, receipt))


def _saved_model_usage(rows):
    if rows is None:
        return None
    own = [row for row in rows if row is not None and 'reused_from' not in row]
    reused = sum(row is not None and 'reused_from' in row for row in rows)
    counts = [row['model_calls'] for row in own if row['model_calls'] is not None]
    return {'own_cases': len(own), 'reused_cases': reused, 'recorded_model_calls': _recorded_call_count(sum(counts)),
            'unknown_call_cases': len(own) - len(counts)}


def _rejected_evaluation(manifest, receipt, phases):
    if receipt.get('status') != 'rejected':
        return None
    suite = manifest['suite']
    cases = [*suite, *manifest['items']]
    held_out = holdout_count(manifest)
    baseline, candidate = (phases[name] or () for name in ('baseline', 'candidate'))
    if candidate and all(candidate):
        name, results = 'candidate', candidate
    elif (not any(candidate) and baseline and all(baseline)
          and (any(row['model_calls'] == 0 or row['answer'] == _OUTPUT_LIMIT for row in baseline)
               or any(answer_match(row['answer'], case) is None
                      for row, case in zip(baseline[held_out:len(suite)], suite[held_out:], strict=True)))):
        name, results = 'baseline', baseline
    else:
        return None

    matches = [answer_match(result['answer'], case) is not None for result, case in zip(results, cases, strict=True)]
    control_end = held_out + len(CONTROLS)
    groups = [{'kind': kind, 'matched': sum(matches[lo:hi]), 'total': hi - lo}
              for kind, lo, hi in (('holdout', 0, held_out), ('control', held_out, control_end),
                                   ('retention', control_end, len(suite)), ('example', len(suite), len(cases)))
              if hi > lo]
    return {'phase': name, 'groups': groups}


def request_match_summary(manifest, receipt, *, evidence=None):
    if manifest.get('request_comparison') != MATCHED_REQUEST_POLICY:
        return None
    total, phases = evidence if evidence is not None else _evaluation_results(manifest, receipt)
    if phases['baseline'] is None or phases['candidate'] is None:
        return {'total': total, 'matched': 0, 'different': 0}
    matched = different = 0
    for before, after in zip(phases['baseline'], phases['candidate'], strict=True):
        left = (before or {}).get('measurement', {}).get('requests')
        right = (after or {}).get('measurement', {}).get('requests')
        if left and right:
            if [row['request_sha256'] for row in left] == [row['request_sha256'] for row in right]:
                matched += 1
            else:
                different += 1
    return {'total': total, 'matched': matched, 'different': different}


def evaluation_summary(manifest, receipt, *, evidence=None):
    total, phases = evidence if evidence is not None else _evaluation_results(manifest, receipt)
    progress = _evaluation_progress(total, phases)
    summary = {'evaluation_progress': progress,
               'evaluation_usage': {phase: _saved_model_usage(rows) for phase, rows in phases.items()}}
    if comparison := request_match_summary(manifest, receipt, evidence=(total, phases)):
        summary['request_comparison'] = comparison
    if rejected := _rejected_evaluation(manifest, receipt, phases):
        summary['rejection'] = rejected
    activity = receipt.get('evaluation_activity')
    if (isinstance(activity, dict) and set(activity) == {'phase', 'stage', 'question', 'total', 'started_at'}
            and activity['phase'] in ('baseline', 'candidate') and isinstance(activity['stage'], str)
            and activity['stage'] in EVALUATION_STAGES and type(activity['question']) is int
            and type(activity['total']) is int and 1 <= activity['question'] <= activity['total'] == progress['total']
            and type(activity['started_at']) in (int, float) and 0 <= activity['started_at'] < 2**53):
        summary['evaluation_activity'] = activity
    return summary


def fit_progress(path):
    try:
        progress = read_json(path / 'progress.json', limit=1024)
    except (OSError, ValueError):
        return None
    if not isinstance(progress, dict) or type(step := progress.get('step')) is not int:
        return None
    phase = progress.get('phase')
    if phase == 'loading' and progress.keys() == {'phase', 'step'} and step == 0:
        return progress
    if (progress.keys() != {'phase', 'step', 'total'} or type(total := progress['total']) is not int
            or total < 1):
        return None
    if (phase == 'loading' and step == 0) or (phase == 'training' and 0 <= step <= total):
        return progress
    return None


def _review_example_revision(store, db, pinned, check_scope):
    status = example_source_state(store, db, pinned, check_scope)
    if status['source_state'] != 'revised':
        return status
    if status['current_revision'] < pinned['revision']:
        return {**status, 'current_case_state': 'earlier_revision'}
    current = queue.observed(store, db, queue.latest(db, pinned['id']))
    issue = check_scope(current) if current['readiness'] == 'ready' else current['readiness']
    if issue:
        return {**status, 'current_case_state': issue}
    return {**status, 'current_case': {key: current[key] for key in ('revision', 'prompt', 'answer')}}


def evaluation_details(store, job_id):
    manifest, receipt = read_job(job_path(store.path.parent, job_id))
    evidence = _evaluation_results(manifest, receipt, strict=True)
    summary = evaluation_summary(manifest, receipt, evidence=evidence)
    _, phases = evidence
    suite, items = manifest['suite'], manifest['items']
    held_out = holdout_count(manifest)
    retention_start = held_out + len(CONTROLS)
    cases = []
    with store.connect() as db:
        db.execute('BEGIN')
        check_scope = training_scope_check(store, db)
        sources = [_review_example_revision(store, db, row, check_scope) for row in items]
    for rows, examples in ((suite, False), (items, True)):
        for index, row in enumerate(rows):
            question = queue.text(row['prompt'], 2000, '批次驗收問題')
            expected = queue.text(row['answer'], 2000, '批次預期答案').strip()
            kind = 'example' if examples else 'holdout' if index < held_out else 'control' if index < retention_start else 'retention'
            current = {'kind': kind, 'question': question, 'expected': expected}
            if row.get('recall') is True:
                current['recall'] = True
            if 'alternate_answer' in row:
                current['alternate_answer'] = row['alternate_answer'].strip()
            if history := row.get('history'):
                current['history'] = history
            if source := missing_evaluation_source(question, row):
                current['missing_source'] = source
            if examples:
                current.update(revision=row['revision'], **sources[index])
            elif kind == 'holdout' and held_out > 1:
                current['holdout_number'] = index + 1
            elif kind == 'retention' and len(suite) > retention_start + 1:
                current['retention_number'] = index - retention_start + 1
            for phase, results in phases.items():
                result = results[len(cases)]
                match = answer_match(result['answer'], row) if result else None
                if result and result['answer'] == _OUTPUT_LIMIT:
                    result = {**result, **_OUTPUT_LIMIT, 'answer': None}
                current[phase] = {**result, 'matches': match is not None} if result else None
                if match == 'alternate':
                    current[phase]['matched_alternate'] = True
            cases.append(current)
    detail = {'id': job_id, 'cases': cases, **summary}
    over_budget = receipt.get('evaluation_input_rejected') is True
    if receipt['status'] not in ACTIVE_STAGES and (
        over_budget or 'rejection' in summary or any(row['source_state'] != 'current' for row in sources)
        or any('missing_source' in row for row in cases)
    ):
        empty = {'prompt': '', 'answer': ''}
        retention = suite[retention_start:]
        baseline = {'id': job_id, 'selection': [], 'retention': [], 'kind': 'fixed_controls'} if _saved_fixed_controls(manifest, receipt) else None
        draft = {'selection': [{key: row[key] for key in ('id', 'revision')} for row in items],
                 'holdout': suite[0], 'second_holdout': suite[1] if held_out > 1 else empty,
                 'retention': retention + [empty] * (MAX_RETENTION - len(retention)), 'baseline': baseline}
        if parent := manifest.get('parent_adapter'):
            draft['continue_from'] = parent['job']
        learning_draft.validate(draft)
        detail['rebuild_draft'] = draft
        if over_budget:
            detail['rebuild_reason'] = 'input_budget'
        elif 'rejection' in summary:
            detail['rebuild_reason'] = 'evaluation_rejected'
    return detail


def _recent_job_paths(data_dir):
    parent = Path(data_dir).resolve() / 'learning-batches' / '_qwen27_jobs'
    if not parent.is_dir():
        return []
    return sorted(parent.iterdir(), key=lambda candidate: candidate.stat().st_mtime, reverse=True)[:12]


def _correction_jobs(data_dir, versions, *, with_adapter):
    parent = job_path(data_dir, '0' * 32).parent
    if not versions or not parent.is_dir():
        return []
    saved = []
    for path in parent.iterdir():
        if not re.fullmatch(r'[0-9a-f]{32}', path.name):
            continue
        try:
            if path.resolve() != path:
                continue
            manifest, receipt = read_job(path)
            digest, status = receipt.get('adapter_sha256'), receipt.get('status')
            if (with_adapter and (not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest))
                    or not isinstance(status, str) or not re.fullmatch(r'[a-z_]{1,48}', status)):
                continue
            items = manifest['items']
            ids = [row['id'] for row in items]
            if (not 1 <= len(ids) <= 8 or any(not isinstance(value, str) for value in ids)
                    or len(ids) != len(set(ids))):
                continue
            matches = [row for row in items if row == versions.get(row['revision'])]
            if len(matches) == 1:
                created = manifest.get('created')
                created = created if type(created) in (int, float) and 0 <= created < 2**53 else 0
                saved.append((created, path, manifest, receipt, matches[0]))
        except (ValueError, OSError, KeyError, TypeError, AttributeError, RecursionError):
            continue
    return sorted(saved, key=lambda row: (row[0], row[1].name), reverse=True)


def correction_candidates(store, versions, *, active=None):
    """Look up exact frozen examples in all locally saved candidate receipts."""
    saved = _correction_jobs(store.path.parent, versions, with_adapter=True)
    if not saved:
        return []
    with store.connect() as db:
        db.execute('BEGIN')
        check_scope = training_scope_check(store, db)
        rows = []
        for _, path, manifest, receipt, pinned in saved:
            job_id, status, items = path.name, receipt['status'], manifest['items']
            sources = {row['id']: example_source_state(store, db, row, check_scope) for row in items}
            rows.append({'id': job_id, 'revision': pinned['revision'], 'saved_status': status,
                         'source_blocked': any(row['source_state'] != 'current' for row in sources.values()),
                         'selected': job_id == active, **sources[pinned['id']]})
        return rows


def _saved_fit_state(path, receipt):
    if 'trained_weights_sha256' not in receipt and not has_fit_completion_evidence(path):
        return 'none'
    try:
        if 'conversion_inputs_sha256' in receipt:
            check_conversion_inputs(path, receipt)
        else:
            check_saved_fit(path, receipt)
        if 'adapter_sha256' in receipt:
            if file_hash(path / 'adapter.gguf') == receipt['adapter_sha256']:
                return 'adapter'
        elif 'conversion_inputs_sha256' in receipt:
            return 'checkpoint'
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return 'unverified'


def correction_saved_summary(store, pinned, *, selected=None):
    """Check the latest related batch, latest passed batch, and the selected one."""
    saved = _correction_jobs(store.path.parent, {pinned['revision']: pinned}, with_adapter=False)
    if not saved:
        return []
    relevant = {saved[0][1]}
    if passed := next((row for row in saved if row[3]['status'] == 'validated'), None):
        relevant.add(passed[1])
    if active := next((row for row in saved if row[1].name == selected), None):
        relevant.add(active[1])
    result = []
    for _, path, manifest, receipt, example in saved:
        if path not in relevant:
            continue
        fit = _saved_fit_state(path, receipt)
        scores = dict.fromkeys(('baseline', 'candidate'))
        try:
            _, phases = _evaluation_results(manifest, receipt, strict=True)
            index = len(manifest['suite']) + manifest['items'].index(example)
            for phase, cases in phases.items():
                if (attempt := cases[index]) and attempt['model_calls'] == 1:
                    scores[phase] = answer_match(attempt['answer'], example) is not None
        except (ValueError, KeyError, IndexError, TypeError):
            pass
        available = False
        if receipt['status'] == 'validated' and fit == 'adapter':
            try:
                check_candidate(store, path, manifest, receipt, verify_file=True)
                available = True
            except (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error):
                pass
        result.append({'id': path.name, 'status': receipt['status'], 'fit': fit, 'scores': scores,
                       'available': available, 'evidence_sha256': queue.digest([manifest, receipt])})
    return result


def _score_counts(rows, cases):
    return {'saved': sum(row is not None for row in rows),
            'matched': sum(row is not None and answer_match(row['answer'], case) is not None
                           for row, case in zip(rows, cases, strict=True))}


def _saved_rejection_reason(manifest, receipt, phases):
    rejected = _rejected_evaluation(manifest, receipt, phases)
    if rejected is None:
        return None
    phase = rejected['phase']
    rows = phases[phase]
    missed = {group['kind'] for group in rejected['groups'] if group['matched'] != group['total']}
    reason = None
    if any(row['model_calls'] == 0 for row in rows):
        reason = 'model_calls'
    elif any(row['answer'] == _OUTPUT_LIMIT for row in rows):
        reason = 'output_limit'
    elif 'retention' in missed or phase == 'baseline' and 'control' in missed:
        reason = 'retention'
    elif phase == 'candidate':
        if 'example' in missed:
            reason = 'example'
        elif holdout_count(manifest) > 1 and 'holdout' in missed:
            reason = 'holdout'
        elif 'control' in missed:
            reason = 'retention'
        elif 'holdout' in missed:
            reason = 'holdout'
    return {'phase': phase, 'reason': reason} if reason else None


def latest_saved_summary(store, *, include_rejection=False):
    """Summarize saved scoring evidence without recovering or changing a batch."""
    for path in _recent_job_paths(store.path.parent):
        try:
            if path != job_path(store.path.parent, path.name):
                continue
            manifest, receipt = read_job(path)
            total, phases = _evaluation_results(manifest, receipt, strict=True)
            cases = [*manifest['suite'], *manifest['items']]
            reused = reused_baseline_positions(store, manifest)
            check_reused_rows(saved_progress(manifest, receipt, 'baseline'), reused)
            holdouts, suite_size = holdout_count(manifest), len(manifest['suite'])
            groups = {'holdout': slice(0, holdouts), 'retention': slice(holdouts, suite_size),
                      'examples': slice(suite_size, total)}
            scores = {phase: {**_score_counts(rows, cases), 'groups': {
                group: _score_counts(rows[span], cases[span]) for group, span in groups.items()
            }} for phase, rows in phases.items()}
            status = receipt['status']
            if not isinstance(status, str) or not re.fullmatch(r'[a-z_]{1,48}', status):
                continue
            can_reload = False
            if resume_ready(manifest, receipt):
                try:
                    check_resume(store, path, manifest, receipt, phase='candidate')
                    can_reload = True
                except (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error):
                    pass
            summary = {'id': path.name, 'status': status, 'total': total, 'scores': scores,
                       'can_reload': can_reload, 'evidence_sha256': queue.digest([manifest, receipt]),
                       'fit': _saved_fit_state(path, receipt), 'group_totals': {
                           group: span.stop - span.start for group, span in groups.items()
                       }}
            if include_rejection:
                summary['rejection'] = _saved_rejection_reason(manifest, receipt, phases)
            return summary
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error):
            continue
    return None


def saved_adoption_summary(store, *, selected=None):
    """Verify the visible recent and selected LoRA batches without recovering state."""
    eligible = []
    under_review = 0
    paths = _recent_job_paths(store.path.parent)
    if selected is not None and all(path.name != selected for path in paths):
        paths.append(job_path(store.path.parent, selected))
    errors = (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error)
    for path in paths:
        try:
            if path != job_path(store.path.parent, path.name) or path.resolve() != path:
                continue
            manifest, receipt = read_job(path)
            if receipt['status'] != 'validated':
                continue
        except errors:
            continue
        try:
            _, digest = check_candidate(store, path, manifest, receipt, verify_file=True)
        except errors:
            under_review += 1
            continue
        eligible.append({'id': path.name, 'adapter_sha256': digest, 'holdouts': holdout_count(manifest),
                         'examples': len(manifest['items'])})
    return {'eligible': eligible, 'under_review': under_review}


def recent_jobs(store, *, active=None):
    data_dir = store.path.parent
    rows = []
    paths = _recent_job_paths(data_dir)
    if active is not None and all(path.name != active for path in paths):
        paths.append(job_path(data_dir, active))
    for path in paths:
        try:
            manifest, receipt = observed_job(path)
            ui_row = {key: receipt.get(key) for key in ('status', 'assessment', 'error', 'interrupted_stage')}
            ui_row.update(evaluation_summary(manifest, receipt))
            if parent := manifest.get('parent_adapter'):
                parent_id = parent['job']
                ui_row['continues_from'] = parent_id
                if path.name == active and all(row.name != parent_id for row in paths):
                    paths.append(job_path(data_dir, parent_id))
            if receipt['status'] in ('already_correct', 'needs_new_holdout'):
                if advice := replacement_holdout_advice(manifest, receipt):
                    ui_row.update(status='needs_new_holdout', error=advice)
                    try:
                        check_question_scopes(manifest['items'], manifest['suite'])
                        examples_current(store, manifest)
                    except (ValueError, OSError, KeyError, TypeError, sqlite3.Error):
                        pass
                    else:
                        ui_row['holdout_retry_examples'] = [{key: row[key] for key in ('id', 'revision')}
                                                           for row in manifest['items']]
                        if retained := manifest['suite'][holdout_count(manifest) + len(CONTROLS):]:
                            ui_row['holdout_retry_retention'] = retained[0] if len(retained) == 1 else retained
                        ui_row['baseline_reuse_available'] = ('parent_adapter' not in manifest
                                                              and manifest.get('evaluation') == evaluation_profile())
            phase = None
            if resume_ready(manifest, receipt):
                phase = 'candidate'
            elif conversion_resume_ready(path, manifest, receipt):
                phase = 'conversion'
            elif fit_restart_ready(path, manifest, receipt):
                phase = 'fit'
            elif baseline_resume_ready(manifest, receipt):
                phase = 'baseline'
            if phase:
                try:
                    check_resume(store, path, manifest, receipt, phase=phase)
                    checkpoint = fit_checkpoint(path, manifest) if phase == 'fit' else None
                except CandidateUnavailable as exc:
                    ui_row['resume_blocked'] = exc.status
                    if exc.status in ('training_conflict', 'evaluation_overlap', 'local_evaluation_case', 'evaluation_missing_source'):
                        ui_row['resume_detail'] = str(exc)
                except batches.Stale as exc:
                    ui_row['resume_blocked'] = 'source_changed'
                    ui_row['resume_detail'] = str(exc)
                except (ValueError, OSError, RuntimeError, KeyError, TypeError, sqlite3.Error):
                    ui_row['resume_blocked'] = 'checkpoint_unverified'
                else:
                    ui_row['resumable'] = True
                    ui_row['resume_phase'] = phase
                    if checkpoint:
                        ui_row['fit_checkpoint_step'] = checkpoint['step']
            if receipt['status'] == 'validated':
                try:
                    check_candidate(store, path, manifest, receipt, verify_file=True)
                except CandidateUnavailable as exc:
                    ui_row.update(status=exc.status, error=str(exc))
                else:
                    ui_row['replay_examples'] = [{key: row[key] for key in ('id', 'revision')} for row in manifest['items']]
                    hashes = receipt.get('conversion_inputs_sha256')
                    if (manifest.get('train_revision') == TRAIN_REVISION and isinstance(hashes, dict)
                            and set(CONVERSION_INPUTS) <= hashes.keys()):
                        ui_row['can_continue'] = True
            rows.append({'id': path.name, **ui_row})
        except (ValueError, OSError, KeyError, TypeError, sqlite3.Error):
            continue
    return rows
