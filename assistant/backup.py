"""Local, validated SQLite snapshots; restore never overwrites a data directory."""
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from . import __version__

MAX_DATABASE_BYTES = 512 * 1024 * 1024
TABLES = {
    'chat_history_state': {'session_id', 'state', 'changed_at'},
    'model_power': {'id', 'owner', 'mode', 'revision'},
    'learning_examples': {'id','revision','status','prompt','answer','source_json','fingerprint','recorded_at'},
    'chat_images': {'id','session_id','name','format','width','height','size_bytes','sha256','data','active','created_at'},
    'chat_drafts': {'session_id','revision','content'},
    'chat_draft_submissions': {'token','session_id','revision','message_id'},
    'feedback_versions': {'revision','message_id','order_basis','history_through'},
    'sessions': {'id', 'title', 'created_at'},
    'messages': {'id', 'session_id', 'role', 'content', 'created_at'},
    'memories': {'id', 'content', 'kind', 'created_at', 'active', 'expires_on', 'updated_at'},
    'memory_aliases': {'id', 'revision', 'groups_json', 'updated_at'},
    'memory_sequence': {'id', 'last_id'},
    'memory_drafts': {'id','session_id','status','context_json','context_sha256','proposals_json','proposals_sha256','error','attempts','created_at'},
    'memory_acceptances': {'draft_id','item_index','memory_id','content','kind','expires_on','reused','accepted_at'},
    'memory_replacements': {'draft_id','item_index','before_json','before_sha256'},
    'feedback': {'message_id', 'rating', 'correction', 'updated_at'},
    'session_briefs': {'session_id', 'objective', 'constraints_text', 'decisions', 'updated_at'},
    'answer_contexts': {'message_id', 'payload'},
    'local_memory_messages': {'message_id'},
    'answer_runs': {'id', 'session_id', 'user_message_id', 'answer_message_id', 'status', 'error_code', 'context_json', 'started_at', 'finished_at'},
    'learning_draft': {'id', 'revision', 'payload'},
    'documents': {'id', 'session_id', 'name', 'source_path', 'path_key', 'content', 'sha256', 'encoding', 'size_bytes', 'imported_at'},
    'answer_checks': {'message_id', 'payload'},
    'answer_deliveries': {'message_id', 'payload'},
    'task_runs': {'id', 'session_id', 'status', 'plan_json', 'result_json', 'error', 'created_at', 'finished_at'},
    'autonomous_goals': {'id', 'session_id', 'objective', 'status', 'sources_json', 'notes', 'question', 'result', 'notice', 'created_at', 'updated_at'},
    'autonomous_steps': {'id', 'goal_id', 'sequence', 'action_json', 'observation_json', 'created_at'},
    'autonomous_decision_scopes': {'goal_id', 'ranges_json'},
    'autonomous_quantity_scopes': {'goal_id', 'scope_json'},
    'autonomous_reply_sources': {'goal_id', 'ask_sequence', 'notes_start', 'answer'},
    'autonomous_guidance_sources': {'goal_id', 'number', 'notes_start', 'steps_seen', 'stamp', 'content'},
    'autonomous_comparison_resumes': {'goal_id', 'ask_sequence', 'receipt_json', 'receipt_sha256'},
    'autonomous_question_withdrawals': {'goal_id', 'ask_sequence', 'guidance_number', 'question_sha256', 'guidance_sha256'},
    'autonomous_partial_rechecks': {'goal_id', 'ask_sequence', 'guidance_number', 'receipt_json', 'receipt_sha256'},
    'autonomous_handoffs': {'goal_id', 'parent_goal_id', 'context_json', 'created_at'},
    'companion_profile': {'id', 'revision', 'settings_json', 'updated_at'},
    'autonomous_delivery': {'goal_id', 'enabled'},
    'autonomous_delivery_changes': {'goal_id', 'citation', 'notes_start', 'receipt_json'},
    'autonomous_delivery_attempts': {'goal_id', 'payload', 'sha256'},
    'autonomous_artifacts': {'id', 'goal_id', 'name', 'file_key', 'content', 'sha256', 'size_bytes', 'status', 'error', 'created_at', 'verified_at'},
    'goal_reviews': {'goal_id', 'fingerprint', 'hidden_at'},
    'review_reminders': {'id','revision','enabled','daily_time','last_day','snooze_until','notice_token'},
    'autonomous_csv_sources': {'goal_id', 'config_json'},
    'autonomous_csv_plans': {'id', 'goal_id', 'spec_json', 'mean_policy_json', 'status', 'report_json', 'report_sha256', 'error', 'exports_json', 'created_at'},
    'autonomous_continuous_runs': {'id', 'goal_id', 'max_steps', 'max_seconds', 'start_step', 'end_step', 'reason', 'started_at', 'stopped_at'},
    'autonomous_conversations': {'goal_id', 'context_json', 'context_sha256'},
    'autonomous_conversation_history': {'goal_id', 'context_json', 'context_sha256'},
}


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]


def readonly(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=5)
    db.execute('PRAGMA trusted_schema=OFF')
    db.execute('PRAGMA query_only=ON')
    return db


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_database(path):
    db = readonly(path)
    try:
        objects = db.execute("SELECT type, name, sql FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        if any(kind not in {'table', 'index'} or (sql and 'VIRTUAL TABLE' in sql.upper()) for kind, _, sql in objects):
            raise ValueError('備份含不支援的資料庫物件。')
        actual_tables = {name for kind, name, _ in objects if kind == 'table'}
        draft_tables = {'chat_drafts','chat_draft_submissions'}
        if len(actual_tables & draft_tables) == 1:
            raise ValueError('聊天草稿資料表不完整。')
        if len(actual_tables & {'autonomous_goals', 'autonomous_steps'}) == 1:
            raise ValueError('自主目標資料表不完整。')
        if 'autonomous_decision_scopes' in actual_tables and 'autonomous_goals' not in actual_tables:
            raise ValueError('決策規則範圍資料表不完整。')
        quantity_scope_tables = {'autonomous_quantity_scopes'}
        if quantity_scope_tables <= actual_tables and 'autonomous_goals' not in actual_tables:
            raise ValueError('數量採用範圍資料表不完整。')
        if actual_tables & {'autonomous_handoffs', 'goal_reviews', 'autonomous_conversations', 'autonomous_continuous_runs', 'autonomous_conversation_history', 'autonomous_reply_sources', 'autonomous_guidance_sources'} and 'autonomous_goals' not in actual_tables:
            raise ValueError('自主階段資料表不完整。')
        comparison_resumes = ('autonomous_comparison_resumes' in actual_tables
                              and db.execute('SELECT 1 FROM autonomous_comparison_resumes LIMIT 1').fetchone())
        if comparison_resumes and not {'autonomous_steps', 'autonomous_conversations'} <= actual_tables:
            raise ValueError('比較接續缺少原工作的資料表。')
        if actual_tables & {'autonomous_question_withdrawals', 'autonomous_partial_rechecks'} and 'autonomous_guidance_sources' not in actual_tables:
            raise ValueError('待答狀態的更正來源資料表不完整。')
        delivery_tables = {'autonomous_delivery', 'autonomous_artifacts'}
        if len(actual_tables & delivery_tables) == 1 or (delivery_tables <= actual_tables and 'autonomous_goals' not in actual_tables):
            raise ValueError('自主文件資料表不完整。')
        delivery_changes = {'autonomous_delivery_changes'}
        if delivery_changes <= actual_tables and not delivery_tables <= actual_tables:
            raise ValueError('自主交付方式更正資料表不完整。')
        delivery_attempts = {'autonomous_delivery_attempts'}
        if (delivery_attempts <= actual_tables and not delivery_tables <= actual_tables
                and db.execute('SELECT 1 FROM autonomous_delivery_attempts LIMIT 1').fetchone()):
            raise ValueError('自主交付進度缺少原檔資料表。')
        csv_tables = {'autonomous_csv_sources', 'autonomous_csv_plans'}
        if len(actual_tables & csv_tables) == 1 or (csv_tables <= actual_tables and 'autonomous_goals' not in actual_tables):
            raise ValueError('自主CSV資料表不完整。')
        memory_tables = {'memory_drafts','memory_acceptances'}
        if len(actual_tables & memory_tables) == 1:
            raise ValueError('記憶草稿資料表不完整。')
        if 'memory_replacements' in actual_tables and not memory_tables <= actual_tables:
            raise ValueError('記憶更新來源資料表不完整。')
        if not set(TABLES) - draft_tables - memory_tables - {'model_power', 'chat_history_state', 'answer_deliveries', 'learning_examples', 'chat_images', 'feedback_versions', 'memory_replacements', 'review_reminders', 'memory_aliases', 'learning_draft'} - {'task_runs', 'memory_sequence', 'local_memory_messages', 'answer_runs', 'autonomous_goals', 'autonomous_steps', 'autonomous_decision_scopes', 'autonomous_handoffs', 'companion_profile', 'goal_reviews', 'autonomous_conversations', 'autonomous_continuous_runs', 'autonomous_conversation_history', 'autonomous_reply_sources', 'autonomous_guidance_sources', 'autonomous_question_withdrawals', 'autonomous_partial_rechecks', 'autonomous_comparison_resumes'} - delivery_tables - delivery_changes - delivery_attempts - csv_tables - quantity_scope_tables <= actual_tables <= set(TABLES):
            raise ValueError('資料庫格式不相容，請使用建立備份時的相容版本。')
        for name, columns in TABLES.items():
            if name not in actual_tables:
                continue
            observed = {row[1] for row in db.execute(f'PRAGMA table_info({name})')}
            if name == 'feedback_versions' and observed == columns - {'history_through'}:
                continue
            if observed != columns:
                raise ValueError('資料庫欄位不相容：' + name)
        if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise ValueError('資料庫完整性檢查未通過。')
        if 'chat_history_state' in actual_tables:
            from .chat_history import validate_saved as validate_history
            validate_history(db)
        from .image_inputs import validate_saved as validate_images
        validate_images(db, table_present='chat_images' in actual_tables)
        if 'feedback_versions' in actual_tables:
            from .feedback_order import validate
            validate(db)
        if 'learning_examples' in actual_tables:
            from .learning_queue import validate_saved
            validate_saved(db)
        if db.execute('PRAGMA foreign_key_check').fetchone():
            raise ValueError('資料庫關聯檢查未通過。')
        if 'answer_deliveries' in actual_tables:
            from .response_delivery import validate_saved
            validate_saved(db)
        from . import approval_ledger, chat_evidence, chat_transcription, document_calculation, document_handoff, document_handoff_choice, form_choices, local_answer_receipts, named_setting_read, profile_tone_read, reference_lookup, setting_followup
        from . import confirmed_answer_read, confirmed_json_delivery, confirmed_source_chat, document_chat_compare, document_line_copy, permission_revision, previous_reply, project_history, project_source, resource_planning, web_answer_read, web_capabilities, web_exact_tools, web_game, web_learning_status
        from . import numbered_handoff, web_ability_review
        from . import batch_choice_read, chat_message_compare, github_change, github_change_diff, github_followup, github_public, github_review, github_source, project_sync, web_game_revision, web_tool_continue
        local_answer_receipts.validate_saved(db, {
            reference_lookup.MODE: (reference_lookup.FIELD, reference_lookup.validate, False, reference_lookup.validate_origin),
            chat_transcription.MODE: (chat_transcription.FIELD, chat_transcription.validate),
            chat_evidence.MODE: (chat_evidence.FIELD, chat_evidence.validate),
            # The resolver validates source lines in the receipt. [D#] in its reply selects a document.
            approval_ledger.MODE: (approval_ledger.FIELD, approval_ledger.validate, 'literal',
                                   approval_ledger.validate_history),
            profile_tone_read.MODE: (profile_tone_read.FIELD, profile_tone_read.validate),
            named_setting_read.MODE: (named_setting_read.FIELD, named_setting_read.validate, False,
                                      named_setting_read.validate_origin),
            setting_followup.MODE: (setting_followup.FIELD, setting_followup.validate, False,
                                    setting_followup.validate_origin),
            batch_choice_read.MODE: (batch_choice_read.FIELD, batch_choice_read.validate, False,
                                    batch_choice_read.validate_origin),
            project_history.MODE: (project_history.FIELD, project_history.validate),
            project_source.MODE: (project_source.FIELD, project_source.validate),
            github_public.MODE: (github_public.FIELD, github_public.validate),
            github_review.MODE: (github_review.FIELD, github_review.validate),
            github_source.MODE: (github_source.FIELD, github_source.validate),
            github_followup.MODE: (github_followup.FIELD, github_followup.validate, False, github_followup.validate_origin),
            github_change.MODE: (github_change.FIELD, github_change.validate),
            github_change_diff.MODE: (github_change_diff.FIELD, github_change_diff.validate, False, github_change_diff.validate_origin),
            web_tool_continue.MODE: (web_tool_continue.FIELD, web_tool_continue.validate, False, web_tool_continue.validate_origin),
            web_tool_continue.GAME_MODE: (web_tool_continue.GAME_FIELD, web_tool_continue.validate_game, False,
                                          web_tool_continue.validate_origin),
            project_sync.MODE: (project_sync.FIELD, project_sync.validate),
            web_capabilities.MODE: (web_capabilities.FIELD, web_capabilities.validate, False, web_capabilities.validate_origin),
            web_exact_tools.MODE: (web_exact_tools.FIELD, web_exact_tools.validate),
            web_learning_status.MODE: (web_learning_status.FIELD, web_learning_status.validate, False, web_learning_status.validate_origin),
            web_ability_review.MODE: (web_ability_review.FIELD, web_ability_review.validate, False, web_ability_review.validate_origin),
            web_game.MODE: (web_game.FIELD, web_game.validate),
            web_game_revision.MODE: (web_game_revision.FIELD, web_game_revision.validate, False,
                                     web_game_revision.validate_origin),
            web_answer_read.MODE: (web_answer_read.FIELD, web_answer_read.validate, False, web_answer_read.validate_origin),
            previous_reply.COPY_MODE: (previous_reply.COPY_FIELD, previous_reply.validate_copy, False,
                                       previous_reply.validate_copy_origin, previous_reply.MAX_SOURCE_BYTES),
            previous_reply.NUMBERED_COPY_MODE: (previous_reply.NUMBERED_COPY_FIELD, previous_reply.validate_numbered_copy,
                                                False, previous_reply.validate_numbered_copy_origin, previous_reply.MAX_SOURCE_BYTES),
            chat_message_compare.MODE: (chat_message_compare.FIELD, chat_message_compare.validate, False,
                                        chat_message_compare.validate_origin),
            confirmed_answer_read.MODE: (confirmed_answer_read.FIELD, confirmed_answer_read.validate, False,
                                         confirmed_answer_read.validate_origin),
            confirmed_json_delivery.MODE: (confirmed_json_delivery.FIELD, confirmed_json_delivery.validate, 'literal',
                                           confirmed_json_delivery.validate_origin),
            resource_planning.MODE: (resource_planning.FIELD, resource_planning.validate, False,
                                     resource_planning.validate_origin),
            permission_revision.MODE: (permission_revision.FIELD, permission_revision.validate, False,
                                        permission_revision.validate_origin),
            numbered_handoff.MODE: (numbered_handoff.FIELD, numbered_handoff.validate, False,
                                    numbered_handoff.validate_origin),
            document_handoff_choice.MODE: (document_handoff_choice.FIELD, document_handoff_choice.validate, 'literal',
                                           document_handoff_choice.validate_origin),
            document_line_copy.MODE: (document_line_copy.FIELD, document_line_copy.validate, 'literal',
                                      document_line_copy.validate_origin),
            document_chat_compare.MODE: (document_chat_compare.FIELD, document_chat_compare.validate, 'literal',
                                        document_chat_compare.validate_origin),
            document_calculation.MODE: (document_calculation.FIELD, document_calculation.validate, True,
                                        document_calculation.validate_origin),
        }, scope_validators={
            **dict.fromkeys(previous_reply.VERIFIED_SCOPES, previous_reply.validate_bound_saved),
            confirmed_source_chat.SCOPE: confirmed_source_chat.validate_saved,
            document_handoff.MODE: document_handoff.validate_saved,
            form_choices.SCOPE: form_choices.validate_saved,
            form_choices.CONTINUATION_SCOPE: form_choices.validate_saved,
            form_choices.RESUME_SCOPE: form_choices.validate_saved,
            form_choices.NAMED_CHOICE_SCOPE: form_choices.validate_saved,
        })
        if draft_tables <= actual_tables:
            from .chat_drafts import validate_saved
            validate_saved(db)
        if 'learning_draft' in actual_tables:
            from .learning_draft import validate_saved
            validate_saved(db)
        if memory_tables <= actual_tables:
            from .memory_drafts import validate_saved
            validate_saved(db)
        if 'autonomous_conversations' in actual_tables:
            from . import goal_comparison_handoff, goal_conversation, goal_delivery_handoff, goal_transfer_handoff, issued_table, issued_text
            for gid, sid, objective in db.execute('''SELECT g.id,g.session_id,g.objective
                    FROM autonomous_goals g JOIN autonomous_conversations c ON c.goal_id=g.id'''):
                value = goal_conversation.read(db, gid)
                if issued_text.KEY in value:
                    issued_text.validate_steps(db, gid, sid, objective, value[issued_text.KEY])
                for handoff in (goal_delivery_handoff, goal_transfer_handoff, issued_table):
                    if handoff.KEY in value:
                        original = handoff.original(db, sid, objective, value['messages'], value[handoff.KEY])
                        handoff.validate_steps(db, gid, objective, original)
                if goal_comparison_handoff.BASIS in value:
                    basis = value[goal_comparison_handoff.BASIS]
                    originals = goal_comparison_handoff.selected(db, sid, objective, basis)
                    goal_comparison_handoff.validate_steps(db, gid, sid, objective, originals)
        if comparison_resumes:
            from .goal_comparison_resume import validate_saved as validate_comparison_resumes
            validate_comparison_resumes(db, replies_present='autonomous_reply_sources' in actual_tables,
                                        withdrawals_present='autonomous_question_withdrawals' in actual_tables)
        if 'autonomous_conversation_history' in actual_tables:
            from .conversation_history import validate_saved
            validate_saved(db)
        if csv_tables <= actual_tables:
            from .autonomy_csv import validate_saved
            validate_saved(db)
        if 'goal_reviews' in actual_tables:
            import re
            if any(not isinstance(r[0], str) or not re.fullmatch('[0-9a-f]{64}', r[0]) for r in db.execute('SELECT fingerprint FROM goal_reviews')):
                raise ValueError('回顧狀態指紋格式不符。')
        if delivery_tables <= actual_tables:
            from .artifacts import payload, MAX_FILES
            for row in db.execute('SELECT name,file_key,content,sha256,size_bytes,status FROM autonomous_artifacts'):
                data = payload(row[0], row[2])
                if row[1] != row[0].casefold() or hashlib.sha256(data).hexdigest() != row[3] or len(data) != row[4] or row[5] not in {'prepared','verified','uncertain'}:
                    raise ValueError('自主文件內容與紀錄不符。')
            if db.execute('SELECT 1 FROM autonomous_artifacts GROUP BY goal_id HAVING COUNT(*)>? LIMIT 1', (MAX_FILES,)).fetchone():
                raise ValueError('自主文件數量超過上限。')
            from .delivery_preference import validate_saved
            validate_saved(db, changes_present=delivery_changes <= actual_tables,
                           replies_present='autonomous_reply_sources' in actual_tables,
                           guidance_present='autonomous_guidance_sources' in actual_tables)
        if 'review_reminders' in actual_tables:
            from .reminders import read
            read(db)
        if 'memory_aliases' in actual_tables:
            from .memory_aliases import read
            read(db)
        if 'companion_profile' in actual_tables:
            from .companion_profile import validate
            from .acceptance import strict_json
            profiles = db.execute('SELECT id,revision,settings_json FROM companion_profile').fetchall()
            if len(profiles) > 1 or any(row[0] != 1 or type(row[1]) is not int or row[1] < 1 for row in profiles):
                raise ValueError('夥伴設定版本不完整。')
            for row in profiles:
                validate(strict_json(row[2]))
        if 'autonomous_handoffs' in actual_tables and db.execute('''SELECT 1 FROM autonomous_handoffs h
            JOIN autonomous_goals child ON child.id=h.goal_id
            JOIN autonomous_goals parent ON parent.id=h.parent_goal_id
            WHERE child.session_id != parent.session_id OR child.id=parent.id LIMIT 1''').fetchone():
            raise ValueError('自主階段來源不屬於同一對話。')
        if 'autonomous_handoffs' in actual_tables:
            from .goal_stages import read
            for (gid,) in db.execute('SELECT goal_id FROM autonomous_handoffs'):
                read(db, gid)
        if delivery_attempts <= actual_tables:
            from .goal_delivery_attempts import validate_saved as validate_delivery_attempts
            validate_delivery_attempts(db)
        if 'autonomous_steps' in actual_tables:
            from .goal_comparison_current import CHOICE_MARK, CSV_EXPORT_MARK, EXPORT_ASK_MARK, EXPORT_MARK, KEY as CURRENT_COMPARISON
            marked_pinned = db.execute('''SELECT DISTINCT goal_id FROM autonomous_steps
                WHERE json_type(observation_json,?) IS NOT NULL OR json_type(observation_json,?) IS NOT NULL
                   OR json_type(observation_json,?) IS NOT NULL OR json_type(observation_json,?) IS NOT NULL''',
                ('$.' + CHOICE_MARK, '$.' + EXPORT_MARK, '$.' + CSV_EXPORT_MARK, '$.' + EXPORT_ASK_MARK))
            for (gid,) in marked_pinned:
                if 'autonomous_conversations' not in actual_tables or not db.execute(
                        '''SELECT 1 FROM autonomous_conversations WHERE goal_id=? AND json_type(context_json,?)='object' ''',
                        (gid, '$.' + CURRENT_COMPARISON)).fetchone():
                    raise ValueError('比較的提問或交付紀錄缺少已核對的來源。')
            marked = db.execute("""SELECT DISTINCT goal_id FROM autonomous_steps
                WHERE json_type(observation_json,'$.literal_text_revision') IS NOT NULL
                   OR json_type(observation_json,'$.drafted_sentence_revision') IS NOT NULL""")
            for (gid,) in marked:
                if 'autonomous_conversations' not in actual_tables or not db.execute(
                        """SELECT 1 FROM autonomous_conversations WHERE goal_id=? AND
                        json_type(context_json,'$.issued_text_revision')='object'""", (gid,)).fetchone():
                    raise ValueError('文字修訂紀錄缺少同一工作的對話來源。')
            from .goal_stage_files import validate_saved as validate_stage_files
            validate_stage_files(db, handoffs_present='autonomous_handoffs' in actual_tables,
                                 artifacts_present='autonomous_artifacts' in actual_tables,
                                 replies_present='autonomous_reply_sources' in actual_tables,
                                 guidance_present='autonomous_guidance_sources' in actual_tables)
            from .goal_stage_field_revisions import validate_saved as validate_field_revisions
            validate_field_revisions(db, dependencies_present=delivery_tables | {'autonomous_handoffs'} <= actual_tables)
            from .decision_table import validate_saved as validate_decisions
            validate_decisions(db, replies_present='autonomous_reply_sources' in actual_tables,
                               guidance_present='autonomous_guidance_sources' in actual_tables)
            from .work_plan import validate_saved
            from .goal_partials import validate_saved as validate_partials
            guidance_present = 'autonomous_guidance_sources' in actual_tables
            validate_saved(db, replies_present='autonomous_reply_sources' in actual_tables, guidance_present=guidance_present)
            from .quantity_evidence import validate_saved as validate_quantities
            validate_quantities(db, replies_present='autonomous_reply_sources' in actual_tables, guidance_present=guidance_present,
                                scope_present=quantity_scope_tables <= actual_tables)
            from .quantity_report import validate_saved as validate_quantity_reports
            validate_quantity_reports(db, replies_present='autonomous_reply_sources' in actual_tables,
                                      guidance_present=guidance_present, scope_present=quantity_scope_tables <= actual_tables)
            reply_sources_present = 'autonomous_reply_sources' in actual_tables
            checked_rechecks = {}
            if 'autonomous_partial_rechecks' in actual_tables:
                from .goal_partial_recheck import validate_saved as validate_rechecks
                checked_rechecks = validate_rechecks(db, replies_present=reply_sources_present)
            validate_partials(db, reply_sources_present=reply_sources_present,
                              guidance_sources_present=guidance_present, checked_rechecks=checked_rechecks)
            from .goal_calculation import validate_saved as validate_calculations
            validate_calculations(db, replies_present=reply_sources_present, guidance_present=guidance_present,
                                  checked_rechecks=checked_rechecks, artifacts_present='autonomous_artifacts' in actual_tables)
            from .goal_reply_sources import validate_saved as validate_reply_sources
            validate_reply_sources(db, table_present='autonomous_reply_sources' in actual_tables)
            from .goal_guidance_sources import validate_saved as validate_guidance_sources
            validate_guidance_sources(db, table_present=guidance_present)
            from .goal_artifact_revision import validate_saved as validate_artifact_revisions
            validate_artifact_revisions(db, replies_present=reply_sources_present, guidance_present=guidance_present)
            from .goal_prerequisite_drafts import validate_saved as validate_prerequisite_drafts
            validate_prerequisite_drafts(db, replies_present=reply_sources_present, guidance_present=guidance_present)
            from .goal_artifact_manifest import validate_saved as validate_delivery_manifests
            validate_delivery_manifests(db, artifacts_present='autonomous_artifacts' in actual_tables,
                                        replies_present=reply_sources_present, guidance_present=guidance_present)
            from .goal_required_supplement import validate_saved as validate_required_supplements
            validate_required_supplements(
                db, replies_present=reply_sources_present, guidance_present=guidance_present,
                withdrawals_present='autonomous_question_withdrawals' in actual_tables)
            from .source_decision import validate_saved as validate_source_decisions
            validate_source_decisions(db, replies_present='autonomous_reply_sources' in actual_tables,
                                      guidance_present=guidance_present,
                                      scope_present='autonomous_decision_scopes' in actual_tables)
            if 'autonomous_question_withdrawals' in actual_tables:
                from .goal_question_withdrawals import validate_saved as validate_withdrawals
                validate_withdrawals(db, replies_present='autonomous_reply_sources' in actual_tables)
        if 'memory_sequence' in actual_tables:
            counters = db.execute('SELECT id,last_id FROM memory_sequence').fetchall()
            largest = db.execute('SELECT COALESCE(MAX(id),0) FROM memories').fetchone()[0]
            if len(counters) != 1 or counters[0][0] != 1 or type(counters[0][1]) is not int or counters[0][1] < max(0, largest):
                raise ValueError('記憶編號狀態不完整。')
        return {name: db.execute(f'SELECT COUNT(*) FROM {name}').fetchone()[0] for name in TABLES if name in actual_tables}
    finally:
        db.close()


def create_backup(database, destination=None):
    database = Path(database).resolve(strict=True)
    destination = Path(destination) if destination else database.parent / 'backups' / ('assistant-' + stamp() + '.paibackup')
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError('備份目的檔已存在，不會覆寫。')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='backup-', dir=destination.parent) as tmp:
        snapshot = Path(tmp) / 'assistant.sqlite3'
        source, target = readonly(database), sqlite3.connect(snapshot)
        deadline = time.monotonic() + 60
        page_size = source.execute('PRAGMA page_size').fetchone()[0]
        def progress(status, remaining, total):
            if time.monotonic() > deadline:
                raise TimeoutError('資料庫忙碌，備份逾時，請稍後重試。')
            if total * page_size > MAX_DATABASE_BYTES:
                raise ValueError('目前備份上限為 512 MiB。')
        try:
            source.backup(target, pages=256, progress=progress, sleep=0.05)
            counts = validate_database(snapshot)
            if 'model_power' in counts:
                with target:
                    target.execute('DROP TABLE model_power')
                counts.pop('model_power')
        finally:
            source.close()
            target.close()
        manifest = {'format': 'personal-ai-assistant-backup', 'format_version': 1,
                    'app_version': __version__, 'created_at': datetime.now(timezone.utc).isoformat(),
                    'database_bytes': snapshot.stat().st_size, 'sha256': digest(snapshot), 'counts': counts}
        # Exclusive creation protects existing backups even if another process races us.
        with destination.open('xb') as output:
            try:
                with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.write(snapshot, 'assistant.sqlite3')
                    archive.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False))
                output.flush()
                os.fsync(output.fileno())
            except BaseException:
                output.close()
                destination.unlink()
                raise
    return {'path': str(destination), **manifest}


def _unpack(backup, directory):
    with zipfile.ZipFile(backup) as archive:
        if sorted(archive.namelist()) != ['assistant.sqlite3', 'manifest.json']:
            raise ValueError('備份內容不符格式，未還原。')
        if archive.getinfo('manifest.json').file_size > 65536:
            raise ValueError('備份描述過大。')
        size = archive.getinfo('assistant.sqlite3').file_size
        if size > MAX_DATABASE_BYTES or size < 512:
            raise ValueError('備份資料庫大小不符合限制。')
        manifest = json.loads(archive.read('manifest.json'))
        if not isinstance(manifest, dict) or manifest.get('format') != 'personal-ai-assistant-backup' or manifest.get('format_version') != 1:
            raise ValueError('不支援的備份格式版本。')
        snapshot = Path(directory) / 'assistant.sqlite3'
        with archive.open('assistant.sqlite3') as source, snapshot.open('xb') as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        if snapshot.stat().st_size != size or size != manifest.get('database_bytes') or digest(snapshot) != manifest.get('sha256'):
            raise ValueError('備份雜湊或大小不符，未還原。')
        counts = validate_database(snapshot)
        if counts != manifest.get('counts'):
            raise ValueError('備份資料筆數不符，未還原。')
        return snapshot, manifest


def inspect_backup(backup):
    with tempfile.TemporaryDirectory(prefix='assistant-check-') as tmp:
        _, manifest = _unpack(backup, tmp)
        return manifest


def restore_backup(backup, data_dir, *, scratch_dir=None):
    data_dir = Path(data_dir).resolve()
    if data_dir.exists():
        raise FileExistsError('還原需要不存在的新資料夾，不會取代目前資料。')
    # Validate everything before creating the requested destination.
    with tempfile.TemporaryDirectory(prefix='assistant-restore-', dir=scratch_dir) as tmp:
        snapshot, manifest = _unpack(backup, tmp)
        data_dir.mkdir(parents=True, exist_ok=False)
        destination = data_dir / 'assistant.sqlite3'
        created = False
        try:
            with destination.open('xb') as target:
                created = True
                with snapshot.open('rb') as source:
                    shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
        except BaseException:
            # Only our newly created file/directory; never recursively delete.
            if created and destination.exists():
                destination.unlink()
            if not any(data_dir.iterdir()):
                data_dir.rmdir()
            raise
    return {'data_dir': str(data_dir), **manifest}
