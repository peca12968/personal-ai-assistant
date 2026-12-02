"""Display and continue the goal the user explicitly selected in IIS."""
from collections import Counter
import json
import re

from . import artifacts, chat_history, goal_conversation, goal_guidance, goal_partials, goal_stage_files, goal_stage_field_choices, goal_stages, issued_text, work_plan
from . import goal_artifact_manifest, goal_delivery_attempts, goal_delivery_recovery, goal_document_prerequisites, goal_stage_field_revisions
from .goal_prerequisite_drafts import LEGACY_STAGE_RECEIPT
from .answer_runs import LeaseBusy, lease


RUNNABLE = frozenset({'pending', 'paused', 'running', 'failed'})


class LocalRevisionEngine:
    def answer(self, prompt, cancel=None):
        raise ValueError('此目標只依指定的逐字更正執行。請核對原稿與範圍。')


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{32}', value):
        raise ValueError('請選擇有效的本機目標。')
    return value


def read(store, sid, gid):
    gid = identifier(gid)
    with store.connect() as db:
        db.execute('BEGIN')
        chat_history.assert_active(db, sid)
        return _read(store, db, sid, gid)


def _delivery_conflict(store, db, goal):
    step = db.execute('''SELECT observation_json FROM autonomous_steps WHERE goal_id=?
        ORDER BY sequence DESC LIMIT 1''', (goal['id'],)).fetchone()
    if step is None:
        return None
    observed = json.loads(step[0])
    if (observed.get('error_phase') != 'execution' or not observed.get('artifact_conflicts')
            or observed.get('goal_conditions_sha256') != work_plan.conditions(
                goal_guidance._condition_goal(db, goal, goal['notes']))):
        return None
    try:
        attempted = observed['failed_action']
        if attempted['tool'] != 'deliver':
            return None
        selection = artifacts.validate_names(attempted['args']['filenames'])
        names = artifacts.validate_names(observed['artifact_conflicts'])
    except (KeyError, TypeError, ValueError):
        return None
    if not {name.casefold() for name in names} <= {name.casefold() for name in selection}:
        return None
    try:
        folder = str(artifacts.directory(store, goal['id']))
    except (OSError, ValueError):
        folder = None
    return '上次交付 · ' + str(artifacts.ArtifactConflict(names)), folder


def _read(store, db, sid, gid):
    checked = goal_guidance._snapshot(db, sid, gid, include_work_plan=True, include_reply_positions=True)
    goal = checked['goal']
    file_delivery = artifacts.enabled(db, gid)
    inventory = artifacts.inventory(db, gid) if file_delivery else []
    retry = goal_guidance.delivery_retry(db, checked)
    literal_batch, file_path = False, None
    notice = goal['notice']
    visible_status = goal['status']
    interrupted = retry and retry.get('interrupted')
    stale_attempt = not retry and visible_status == 'running' and goal_delivery_attempts.prepared(db, checked)
    if interrupted or stale_attempt:
        try:
            with lease(store, gid):
                visible_status = 'paused'
                notice = ('上次交付在發布時中斷。可以重試已核對的交付。' if interrupted else
                          '上次交付已中斷，交付條件或參考來源已有變更，請重新核對。')
        except LeaseBusy:
            retry = None  # The owner can still commit this delivery.
    if file_delivery and checked['sources_match'] and goal['status'] in ('paused', 'failed') and visible_status == goal['status']:
        if conflict := _delivery_conflict(store, db, goal):
            notice, file_path = conflict
    recovery = goal_delivery_recovery.review(store, gid, retry, inventory)
    if recovery:
        blocked = [row['name'] for row in recovery if row['status'] in ('changed', 'unavailable', 'too_large')]
        rebuildable = [row['name'] for row in recovery if row['status'] == 'missing']
        if blocked:
            notice = '磁碟檔案待處理 ' + '、'.join(f'「{name}」' for name in blocked) + '。'
        elif rebuildable:
            notice = '重試會從已核對紀錄重建缺少的檔案。'
        else:
            notice = '磁碟上選定的檔案已核對，可重試交付。'
    if file_delivery and issued_text.local_request(goal['objective']):
        pin = (goal_conversation.read(db, gid) or {}).get(issued_text.KEY, {})
        literal_batch = pin.get('mode') in issued_text.LOCAL_MODES
        if pin.get('mode') == issued_text.BATCH and goal['status'] == 'report_ready':
            receipt, _ = artifacts.read_delivery(store, db, sid, gid, None)
            if receipt.get('disk') == 'matches':
                file_path = str(artifacts.directory(store, gid) / receipt['name'])
    files = []
    if file_delivery and goal['status'] == 'report_ready' and checked['sources_match']:
        receipt, content = artifacts.saved_delivery(db, sid, gid, None)
        delivered = ([(receipt, content)] if content is not None else
                     [artifacts.saved_delivery(db, sid, gid, name) for name in receipt.get('names', ())])
        files = [file for file, data in delivered if data is not None]
        recovery = goal_delivery_recovery.review_completed(store, gid, files, checked['fingerprint'])
    plan = checked.get('work_plan', {})
    delivery = plan.get('delivery_review', {})
    partial = None
    if 'partial_result' in goal:
        partial = {'text': goal['partial_result'], 'label': goal_partials.waiting_label(goal)}
    elif 'historical_partial' in checked:
        partial = {'text': checked['historical_partial'], 'label': '先前保存的暫表（歷史）'}
    supplement = None
    if pending := checked.get('pending_supplement'):
        ready = bool(checked.keys() & {'plan_document_supplement', 'required_document_supplement',
                                       'required_supplement_correction'})
        supplement = {'ready': ready, 'ranges': pending['ranges'],
                      'documents': [{'id': row['document_id'], 'name': row['name']} for row in pending['documents']]}
    confirmed_questions = set(checked.get('confirmed_plan_questions', ()))
    withdrawal_allowed = bool(confirmed_questions and checked['sources_match'] and goal_guidance.eligibility(checked)[0])
    active_items = {row['id'] for row in plan.get('items', ()) if row['state'] != 'superseded'}
    question_counts = Counter(row.get('confirmation_question') for row in plan.get('evidence_requirements', ())
                              if row['id'] in active_items)
    confirmations = []
    for row in sorted(delivery.get('verified_confirmations', ()), key=lambda value: value['id']):
        question = row['question']
        can_withdraw = (withdrawal_allowed and question in confirmed_questions and question_counts[question] == 1
                        and re.fullmatch(r'[^「」\r\n]{1,400}', question) is not None)
        confirmations.append({**{key: row[key] for key in ('id', 'question', 'value', 'citation')},
                              'can_withdraw': can_withdraw})
    previous = goal_stages.read(db, gid)
    prior_stage = None
    stage_confirmation = None
    if previous:
        stage_files = goal_stage_files.published_files(db, sid, gid)
        selected = goal_stage_files.requested(goal['objective'], goal.get('reply_sources', ()),
                                              goal.get('guidance_sources', ()), checked['step_count'] + 1)
        prior_stage = {'goal': previous['parent_goal_id'], 'objective': previous['objective'],
                       'files': [file['name'] for file in stage_files], 'file_receipts': stage_files,
                       'active_files': [file['name'] for file in stage_files if file['name'].casefold() in selected]}
        if file_delivery and not plan:
            last = (db.execute('SELECT observation_json FROM autonomous_steps WHERE goal_id=? ORDER BY sequence DESC LIMIT 1',
                               (gid,)).fetchone() if visible_status == 'report_ready' else None)
            legacy_delivery = last is not None and LEGACY_STAGE_RECEIPT in json.loads(last[0])
            stage_confirmation = goal_document_prerequisites.public_state(
                goal_document_prerequisites.stage_state(goal, scoped_withdrawals=not legacy_delivery))
    revision, revision_options, revision_child = goal_stage_field_revisions.review(db, sid, gid, checked)
    editable = file_delivery and goal_guidance.eligibility({**checked, 'goal': {**goal, 'status': visible_status}})[0]
    scoped_csv = (file_delivery and checked['sources_match'] and visible_status in ('paused', 'failed')
                  and editable and not revision
                  and any(row['name'].lower().endswith('.csv') for row in inventory))
    manifest = goal_artifact_manifest.plan(goal) if file_delivery else None
    manifest_status = None
    if manifest:
        delivered = {row['name'] for row in files}
        written = {row['name'] for row in inventory if row['recorded_status'] == 'verified'}
        manifest_status = {'exclusive': manifest['exclusive'], 'files': [
            {'name': name, 'status': 'delivered' if name in delivered else 'written' if name in written else 'missing'}
            for name in manifest['filenames']]}
    can_edit_manifest = bool(manifest and checked['sources_match'] and not revision
                             and visible_status in ('pending', 'paused', 'failed') and editable)
    can_add_guidance = bool(file_delivery and checked['sources_match'] and not revision and editable
                            and visible_status in ('pending', 'paused', 'failed', 'needs_input'))
    return {'sid': sid, 'goal': gid, 'objective': goal['objective'], 'status': visible_status,
            'previous_stage': prior_stage, 'stage_confirmation': stage_confirmation,
            'stage_eligible': goal_stages.eligible(goal['status'], checked['step_count']),
            'stage_file_supplement': goal_stage_files.pending_upload(db, sid, checked),
            'stage_field_choices': goal_stage_field_choices.review(db, checked),
            'can_withdraw_stage_field': visible_status in ('paused', 'needs_input', 'failed') and checked['sources_match'],
            'field_revision': revision, 'field_revision_options': revision_options, 'field_revision_child': revision_child,
            'delivery_manifest': manifest_status, 'can_edit_delivery_manifest': can_edit_manifest,
            'can_add_guidance': can_add_guidance,
            'question': goal['question'], 'result': goal['result'], 'notice': notice,
            'delivery_retry': retry['token'] if retry else None,
            'delivery_recovery': recovery,
            'literal_batch': literal_batch, 'file_path': file_path, 'files': files, 'partial': partial, 'supplement': supplement,
            'confirmations': confirmations,
            'reconfirmations': [{key: row[key] for key in ('question', 'citation')}
                                for row in delivery.get('pending_reconfirmations', ())],
            'replies': [{key: row[key] for key in ('question', 'answer', 'citation')} for row in goal.get('reply_sources', ())],
            'fingerprint': checked['fingerprint'], 'steps': checked['step_count'],
            'can_run': goal['status'] in RUNNABLE and (not revision or checked['sources_match']),
            'can_reply': goal['status'] == 'needs_input' and bool(goal['question']), 'can_correct_scoped_csv': scoped_csv}


def download(store, sid, gid, name, digest, *, previous_stage=False):
    gid = identifier(gid)
    name = artifacts.filename(name)
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('請選擇已核對的成果檔案。')
    with store.connect() as db:
        db.execute('BEGIN')
        chat_history.assert_active(db, sid)
        if previous_stage:
            key = name.casefold()
            file = goal_stage_files.available(db, sid, gid, {key: name}).get(key)
            if file is not None and file['filename'] == name and file['sha256'] == digest:
                return {'name': name, 'sha256': digest, 'content': file['content']}
            raise goal_guidance.StaleGuidance('上一階段檔案或版本已變更，請重新查看選定的階段。')
        checked = goal_guidance._snapshot(db, sid, gid)
        if checked['sources_match'] and artifacts.enabled(db, gid):
            receipt, content = artifacts.saved_delivery(db, sid, gid, name)
            if content is not None and receipt == {'name': name, 'sha256': digest}:
                return {**receipt, 'content': content}
        raise goal_guidance.StaleGuidance('成果或來源已變更，請重新核對目前交付。')


def withdraw_confirmation(store, sid, gid, item_id, *, expected_fingerprint):
    current = read(store, sid, gid)
    if expected_fingerprint != current['fingerprint']:
        raise goal_guidance.StaleGuidance('目標或來源已變更，請重新核對要撤回的答覆。')
    if type(item_id) is not int or not (target := next((row for row in current['confirmations']
                                                       if row['id'] == item_id and row['can_withdraw']), None)):
        raise ValueError('找不到目前可撤回的單一答覆。')
    goal_guidance.save(store, sid, gid, f'撤回「{target["question"]}」的答覆。',
                       expected_fingerprint=expected_fingerprint, active_session=True, confirmation_only=True)
    return read(store, sid, gid)
