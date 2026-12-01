"""Validate project updates and commit approved source to the local Git repository."""
import argparse
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_DIRS = {"assistant", "prompts", "tests", "scripts", "evals", "docs", ".github"}
ALLOWED_ROOT = {".gitignore", ".gitattributes", "README.md", "AGENTS.md", "Start.cmd", "Publish.cmd", "requirements.txt"}
SECRET = re.compile(rb"(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")


def run(*args, capture=False):
    # -X utf8 on this process is not inherited by nested Python CLIs.
    # Keep validation output UTF-8 through every child generation on Windows.
    child_env = {**os.environ, 'PYTHONUTF8': '1'}
    result = subprocess.run(args, cwd=ROOT, check=True, stdout=subprocess.PIPE if capture else None,
                            encoding="utf-8", errors="replace", env=child_env)
    return result.stdout.strip() if capture else ""


def validate_path(name):
    path = Path(name)
    return (name in ALLOWED_ROOT or (path.parts and path.parts[0] in ALLOWED_DIRS)) and not any(
        p in {"__pycache__", "data", ".venv"} or p.casefold() in {'autonomy-artifacts','learning-batches','local-engine-workspace'} or p.casefold().endswith('.attempts') or p.startswith(".env") for p in path.parts
    ) and path.suffix.lower() not in {".db", ".sqlite3", ".paibackup", ".ics", ".log", ".pem", ".key", ".pyc"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--message", default="Update personal assistant with verified changes")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument('--expected-head', help='Self-improvement base commit; reject concurrent revisions')
    parser.add_argument('--verify-head', help='Validate an existing clean local commit without staging files')
    parser.add_argument('--expected-file', action='append', help='Exact allowed changed file for a self-improvement release')
    parser.add_argument('--expected-sha256', action='append', help='path=sha256 of each tested self-improvement file')
    args = parser.parse_args()
    if args.verify_head and (args.expected_head or args.expected_file or args.expected_sha256):
        parser.error('--verify-head validates an existing revision.')
    validate_project()
    commit_verified(args)


def validate_project():
    run(sys.executable, "scripts/check_workflow.py")
    run(sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v")
    run(sys.executable, "scripts/evaluate_chat_calculation.py")
    run(sys.executable, "scripts/evaluate_chat_transcription.py")
    run(sys.executable, "scripts/evaluate_chat_evidence.py")
    run(sys.executable, "scripts/evaluate_daily_conversations.py")
    run(sys.executable, "scripts/evaluate_device_components.py")
    run(sys.executable, "scripts/learning/prepare_epistemic.py")
    run(sys.executable, "scripts/evaluate.py")
    run(sys.executable, "scripts/evaluate_context.py")
    run(sys.executable, "scripts/evaluate_documents.py")
    run(sys.executable, "scripts/evaluate_search.py")
    run(sys.executable, "scripts/evaluate_understanding.py")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/claim_states.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/function_claim_extraction.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/communication_context.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/companion_profile.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/product_help.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/delivery_generalization.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/transcription.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/transcription_fidelity.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/transcription_sources.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/transcription_escapes.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/work_comprehension.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/evidence_reasoning.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/evidence_reasoning_holdout.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/work_context_budget.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/local_chat_budget.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/local_chat_continuity.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/local_document_budget.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/document_partial.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/topic_context.json")
    run(sys.executable, "scripts/evaluate_goal_drafts.py")
    run(sys.executable, "scripts/evaluate_goal_drafts.py", "--suite", "evals/goal_draft_inputs.json")
    run(sys.executable, "scripts/evaluate_goal_drafts.py", "--suite", "evals/goal_draft_planning.json")
    run(sys.executable, "scripts/evaluate_goal_drafts.py", "--suite", "evals/goal_draft_decisions.json")
    run(sys.executable, "scripts/evaluate_goal_drafts.py", "--suite", "evals/goal_draft_named_topics.json")
    run(sys.executable, "scripts/evaluate_goal_handoff.py")
    run(sys.executable, "scripts/evaluate_goal_handoff.py", "--suite", "evals/open_work_drafts.json", "--checks", "evals/open_work_handoff.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_multisource_replies.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_source_conflicts.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_progressive_replies.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_plan_dependencies.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_plan_delivery_review.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_plan_item_evidence.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_plan_operand_evidence.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_plan_operand_conversion.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_resolution.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_reuse.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_cross_document_rework.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_followup_field_scope.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_omitted_field_references.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_pending_dependencies.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_progressive_plan_reuse.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_plan_recheck_reasons.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_operand_source_separation.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_operand_field_identity.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_named_quantity_versions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_document_adoption.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_adoption_scope.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_branches.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_aligned_quantity_branches.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_field_batch.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_batch_correction.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_correction_history.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_mixed_notes.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_checked_report.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_report_fields.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_quantity_report_natural_fields.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_handover.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_scoped_amendments.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_withdrawn_questions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_questions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_coverage.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_source_decision_transcription.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_declared_rule_ranges.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_source_rule_versions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_competing_version_adoptions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_version_clarification_order.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_grounded_roles.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_source_fidelity.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_scoped_document_lookup.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_batch_document_lookup.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_multi_document_lookup.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_evidence_sufficiency.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_priority_rules.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_partial_rule_precedence.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_scoped_rule_precedence.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_revision.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_revision_comparison.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_batch_decision_revision.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_replacement.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_decision_updates.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_cross_domain_decision_status.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_correlated_decision_updates.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_correlated_partial_coverage.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_scoped_decision_row_revision.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_scoped_rule_confirmation.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_field_reference.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_reference_recheck.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_decision_ordered_reference.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_waiting_reference_recheck.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_compound_reference_waiting.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_partial_reference_reply.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_partial_reference_reply.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_partial_answer_revision.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_answer_revision.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_combined_answer_revision.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_pending_answer_conditions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_reference_planning.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_reference_planning.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_reference_dependency.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_initial_field_reference.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_initial_field_reference_history.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_initial_source_order.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_post_reply_reference.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_natural_field_answer.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_field_answer_after_lookup.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_document_rule_after_reference.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_multiple_document_rules.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_disputed_document_versions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_document_version_confirmation.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_document_version_questions.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_waiting_document_version.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_waiting_field_document_version.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_reported_document_version.json")
    run(sys.executable, "scripts/evaluate_goal_rule_supplements.py", "--suite", "evals/goal_report_rule_supplements.json")
    run(sys.executable, "scripts/evaluate_report_conflicts.py", "--suite", "evals/goal_report_conflict_choices.json")
    run(sys.executable, "scripts/evaluate_report_conflicts.py", "--suite", "evals/goal_report_choice_amendments.json")
    run(sys.executable, "scripts/evaluate_report_conflicts.py", "--suite", "evals/goal_natural_report_guidance.json")
    run(sys.executable, "scripts/evaluate_report_conflicts.py", "--suite", "evals/goal_colloquial_report_guidance.json")
    run(sys.executable, "scripts/evaluate_report_conflicts.py", "--suite", "evals/goal_ordered_report_clarification.json")
    run(sys.executable, "scripts/evaluate_report_conflicts.py", "--suite", "evals/goal_waiting_report_clarification.json")
    run(sys.executable, "scripts/evaluate_cross_task_boundaries.py")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_archive_handoff.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_projection_joint_revision.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_dock_cutoff.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_partial_answers.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_uncertain_sources.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_version_attribution.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_claim_sources.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_current_sources.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_source_scope.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_current_partial_scope.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_withdrawal_reason.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_evidence_dependencies.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_evidence_dependency_controls.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_restored_evidence.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_reconfirmation_scope.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_restored_guidance.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_partial_question_withdrawal.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_version_triage.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_field_version_handoff.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_rule_priority_ranges.json")
    run(sys.executable, "scripts/evaluate_multiturn_delivery.py", "--suite", "evals/goal_multiturn_required_source_recovery.json")
    run(sys.executable, "scripts/evaluate_multiturn_pair.py")
    run(sys.executable, "scripts/evaluate_multiturn_pair.py", "--suite", "evals/goal_multiturn_question_order.json")
    run(sys.executable, "scripts/evaluate_multiturn_pair.py", "--suite", "evals/goal_multiturn_rubric_calibration.json")
    run(sys.executable, "scripts/evaluate_multiturn_pair.py", "--suite", "evals/goal_multiturn_current_scope_chain.json")
    run(sys.executable, "scripts/evaluate_multiturn_pair.py", "--suite", "evals/goal_multiturn_prior_reply_citations.json")
    run(sys.executable, "scripts/evaluate_multiturn_pair.py", "--suite", "evals/goal_multiturn_greenhouse_handoff.json")
    run(sys.executable, "scripts/evaluate_plan_scope_cancellation.py")
    run(sys.executable, "scripts/evaluate_plan_scope_reply.py")
    run(sys.executable, "scripts/evaluate_plan_scope_reply.py", "--suite", "evals/goal_plan_reply_clarification.json")
    run(sys.executable, "scripts/evaluate_plan_scope_reply.py", "--suite", "evals/goal_plan_reply_revision.json")
    run(sys.executable, "scripts/evaluate_plan_scope_reply.py", "--suite", "evals/goal_plan_reply_pending_revision.json")
    run(sys.executable, "scripts/evaluate_plan_scope_reply.py", "--suite", "evals/goal_plan_reply_delivery.json")
    run(sys.executable, "scripts/evaluate_artifact_filenames.py")
    run(sys.executable, "scripts/evaluate_artifact_filenames.py", "--suite", "evals/goal_artifact_filename_revision.json")
    run(sys.executable, "scripts/evaluate_artifact_filenames.py", "--suite", "evals/goal_artifact_filename_deferred.json")
    run(sys.executable, "scripts/evaluate_artifact_filenames.py", "--suite", "evals/goal_artifact_filename_field_choice.json")
    run(sys.executable, "scripts/evaluate_artifact_filenames.py", "--suite", "evals/goal_artifact_filename_before_field.json")
    run(sys.executable, "scripts/evaluate_artifact_filenames.py", "--suite", "evals/goal_artifact_filename_replace.json")
    run(sys.executable, "scripts/evaluate_artifact_filenames.py", "--suite", "evals/goal_artifact_filename_guidance.json")
    run(sys.executable, "scripts/evaluate_goal_replies.py", "--suite", "evals/goal_mixed_scope_updates.json")
    run(sys.executable, "scripts/evaluate_json_documents.py")
    run(sys.executable, "scripts/evaluate_json_statistics.py")
    run(sys.executable, "scripts/evaluate_tool_recovery.py")
    run(sys.executable, "scripts/evaluate_tool_recovery.py", "--suite", "evals/goal_source_handoffs.json")
    run(sys.executable, "scripts/evaluate_date_months.py")
    run(sys.executable, "scripts/evaluate_docx_reading.py")
    run(sys.executable, "scripts/evaluate_pdf_reading.py")
    run(sys.executable, "scripts/evaluate_exact_calculation.py")
    run(sys.executable, "scripts/evaluate_feedback_order.py")
    run(sys.executable, "scripts/evaluate_conversation_text.py")
    run(sys.executable, "scripts/evaluate_conversation_priority.py")
    run(sys.executable, "scripts/evaluate_conversation_search.py")
    run(sys.executable, "scripts/evaluate_conversation_search.py", "--suite", "evals/conversation_window.json")
    run(sys.executable, "scripts/evaluate_conversation_search.py", "--suite", "evals/expression_calculation.json")
    run(sys.executable, "scripts/evaluate_conversation_search.py", "--suite", "evals/expression_diagnostics.json")
    run(sys.executable, "scripts/evaluate_conversation_search.py", "--suite", "evals/number_rounding.json")
    run(sys.executable, "scripts/evaluate_conversation_search.py", "--suite", "evals/month_schedule.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/communication_scope.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/quote_continuity.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/recent_budget.json")
    run(sys.executable, "scripts/evaluate_understanding.py", "--suite", "evals/direction_changes.json")
    run(sys.executable, "scripts/evaluate_csv_membership.py")
    run(sys.executable, "scripts/evaluate_csv_membership.py", "--suite", "evals/csv_median.json")
    run(sys.executable, "scripts/evaluate_csv_membership.py", "--suite", "evals/csv_grouping.json")
    run(sys.executable, "scripts/evaluate_images.py")
    run(sys.executable, "scripts/evaluate_goal_status.py")
    run(sys.executable, "scripts/evaluate_goal_discussion.py")
    run(sys.executable, "scripts/evaluate_reasoning_pair.py", "--profile", "baseline", "--out", "data/evaluations/offline-reasoning-baseline")
    run(sys.executable, "scripts/evaluate_reasoning_pair.py", "--profile", "challenge", "--seed", "20261104", "--out", "data/evaluations/offline-reasoning-challenge")
    run(sys.executable, "scripts/evaluate_tasks.py")
    run(sys.executable, "scripts/evaluate_workflows.py")
    run(sys.executable, "scripts/evaluate_memory_commands.py")
    run(sys.executable, "scripts/evaluate_answer_runs.py")


def commit_verified(args):
    if args.verify_head:
        if (not run('git', 'branch', '--show-current', capture=True)
                or run('git', 'rev-parse', 'HEAD', capture=True) != args.verify_head
                or run('git', 'status', '--porcelain', capture=True)):
            raise RuntimeError('Local revision or working tree changed during validation.')
        print('Verified local revision ' + args.verify_head)
        return
    changed = set(filter(None, run('git', 'diff', 'HEAD', '--no-renames', '--name-only', '-z', capture=True).split('\0')))
    untracked = set(filter(None, run('git', 'ls-files', '--others', '--exclude-standard', '-z', capture=True).split('\0')))
    if args.expected_head:
        if run('git', 'rev-parse', 'HEAD', capture=True) != args.expected_head:
            raise RuntimeError('Local commit stopped: base commit changed during validation.')
        if not args.expected_file:
            raise RuntimeError('Local commit stopped: expected files are required.')
        if not changed or changed | untracked != set(args.expected_file):
            raise RuntimeError('Local commit stopped: changes differ from the verified self-improvement files.')
        expected = dict(item.rsplit('=', 1) for item in (args.expected_sha256 or []))
        if set(expected) != set(args.expected_file) or any(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha for name, sha in expected.items()
        ):
            raise RuntimeError('Local commit stopped: source content differs from the tested self-improvement.')
    if not run("git", "branch", "--show-current", capture=True):
        raise RuntimeError("Select a local branch before saving updates.")
    tracked = run("git", "ls-files", "-z", capture=True).split("\0")
    if any(name and not validate_path(name) for name in tracked):
        raise RuntimeError("Local commit stopped: tracked files outside approved source directories.")
    indexed = set(filter(None, run('git', 'diff', '--cached', '--no-renames', '--name-only', '-z', capture=True).split('\0')))
    if args.expected_head and indexed - set(expected):
        raise RuntimeError("Local commit stopped: staged files differ from the tested manifest.")
    paths = sorted(name for name in changed | untracked | indexed
                   if name in ALLOWED_ROOT or Path(name).parts[0] in ALLOWED_DIRS)
    if any(not validate_path(name) for name in paths):
        raise RuntimeError("Local commit stopped: unapproved source path.")
    if paths:
        subprocess.run(['git', '--literal-pathspecs', 'add', '--pathspec-from-file=-', '--pathspec-file-nul'],
                       input=b'\0'.join(os.fsencode(name) for name in paths) + b'\0', cwd=ROOT, check=True)
    if args.expected_head:
        staged_files = set(run("git", "diff", "--cached", "--name-only", "-z", capture=True).split("\0"))
        if staged_files - {""} != set(expected):
            raise RuntimeError("Local commit stopped: staged files differ from the tested manifest.")
        for name, sha in expected.items():
            if (hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != sha
                    or run("git", "hash-object", "--path", name, "--", name, capture=True)
                    != run("git", "rev-parse", ":" + name, capture=True)):
                raise RuntimeError("Local commit stopped: staged content differs from the approved file.")
    staged = run("git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z", capture=True).split("\0")
    for name in filter(None, staged):
        if not validate_path(name):
            raise RuntimeError(f"Local commit stopped: unexpected file {name}")
        content = subprocess.check_output(["git", "show", ":" + name], cwd=ROOT)
        if len(content) > 2_000_000 or SECRET.search(content):
            raise RuntimeError(f"Local commit stopped: large file or possible credential in {name}")
    if args.check_only:
        print("Validation passed. Changes are staged for a local commit.")
        return
    if run("git", "diff", "--cached", "--name-only", capture=True):
        run("git", "commit", "-m", args.message)
    print("Verified local revision " + run("git", "rev-parse", "--short", "HEAD", capture=True))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
