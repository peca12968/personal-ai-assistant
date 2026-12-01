"""Explicit, bounded source revision with protected checks and recoverable releases.

Candidate directories isolate versions, NOT operating-system permissions.
Python tests execute candidate code under the current Windows account.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .engine import CodexEngine, EngineError, ROOT
from .acceptance import compare, grade, strict_json, validate_suite

# The model cannot edit this controller, publishing, storage, tests or credentials.
EDITABLE = ('assistant/communication.py', 'assistant/context.py',
            'assistant/retrieval.py', 'prompts/communication.txt')
FULL_TEST_CHECK = ('-m', 'unittest', 'discover', '-s', 'tests', '-v')
CHECK_TIMEOUT_SECONDS = 180
FULL_TEST_TIMEOUT_SECONDS = 600
ACCEPTANCE_TIMEOUT_SECONDS = 60
PUBLICATION_TIMEOUT_SECONDS = 900
CHECKS = [FULL_TEST_CHECK] + [
    ('scripts/' + name + '.py',) for name in
    ('evaluate', 'evaluate_context', 'evaluate_documents', 'evaluate_search',
     'evaluate_understanding', 'evaluate_tasks', 'evaluate_workflows', 'evaluate_memory_commands', 'evaluate_answer_runs')]
CHECKS.append(('scripts/evaluate_understanding.py', '--suite', 'evals/communication_context.json'))
CHECKS.append(('scripts/evaluate_understanding.py', '--suite', 'evals/communication_scope.json'))
CHECKS.append(('scripts/evaluate_understanding.py', '--suite', 'evals/companion_profile.json'))
CHECKS.append(('scripts/evaluate_understanding.py', '--suite', 'evals/product_help.json'))
CHECKS.append(('scripts/evaluate_understanding.py', '--suite', 'evals/topic_context.json'))
CHECKS.append(('scripts/evaluate_goal_drafts.py',))
CHECKS.append(('scripts/evaluate_goal_drafts.py', '--suite', 'evals/goal_draft_inputs.json'))
CHECKS.append(('scripts/evaluate_goal_drafts.py', '--suite', 'evals/goal_draft_planning.json'))
CHECKS.append(('scripts/evaluate_goal_drafts.py', '--suite', 'evals/goal_draft_decisions.json'))
CHECKS.append(('scripts/evaluate_goal_drafts.py', '--suite', 'evals/goal_draft_named_topics.json'))
CHECKS.append(('scripts/evaluate_goal_handoff.py',))
CHECKS.append(('scripts/evaluate_goal_handoff.py', '--suite', 'evals/open_work_drafts.json', '--checks', 'evals/open_work_handoff.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py',))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_multisource_replies.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_source_conflicts.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_progressive_replies.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_plan_dependencies.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_plan_delivery_review.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_plan_item_evidence.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_plan_operand_evidence.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_plan_operand_conversion.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_quantity_resolution.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_quantity_reuse.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_scoped_amendments.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_withdrawn_questions.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_decision_questions.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_decision_coverage.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_source_decision_transcription.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_declared_rule_ranges.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_source_rule_versions.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_competing_version_adoptions.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_version_clarification_order.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_grounded_roles.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_source_fidelity.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_scoped_document_lookup.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_batch_document_lookup.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_multi_document_lookup.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_evidence_sufficiency.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_priority_rules.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_partial_rule_precedence.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_scoped_rule_precedence.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_decision_revision.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_decision_revision_comparison.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_batch_decision_revision.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_decision_replacement.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_natural_decision_updates.json'))
CHECKS.append(('scripts/evaluate_goal_replies.py', '--suite', 'evals/goal_mixed_scope_updates.json'))
CHECKS.append(('scripts/evaluate_json_documents.py',))
CHECKS.append(('scripts/evaluate_tool_recovery.py',))
CHECKS.append(('scripts/evaluate_tool_recovery.py', '--suite', 'evals/goal_source_handoffs.json'))
CHECKS.append(('scripts/evaluate_date_months.py',))
CHECKS.append(('scripts/evaluate_docx_reading.py',))
CHECKS.append(('scripts/evaluate_exact_calculation.py',))
CHECKS.append(('scripts/evaluate_feedback_order.py',))
CHECKS.append(('scripts/evaluate_conversation_text.py',))
CHECKS.append(('scripts/evaluate_conversation_priority.py',))
CHECKS.append(('scripts/evaluate_json_statistics.py',))


def git(root, *args):
    return subprocess.check_output(['git', *args], cwd=root, encoding='utf-8', errors='strict',
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0).strip()


def digest(content):
    return hashlib.sha256(content).hexdigest()


def clean_head(root, *, tracked_only=False):
    scope = ['--untracked-files=no'] if tracked_only else []
    if git(root, 'status', '--porcelain', *scope):
        raise ValueError('專案有尚未提交的變更；請先完成或保存現有工作，再自我改進。')
    if not git(root, 'branch', '--show-current'):
        raise ValueError('目前不在分支上，不能自我改進。')
    return git(root, 'rev-parse', 'HEAD')


def parse_proposal(raw, selected):
    """Accept exact paths only: no deletion, new files, escaping or duplicate edits."""
    if len(raw.encode('utf-8')) > 400_000:
        raise ValueError('模型變更過大。')
    try:
        proposal = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError('模型未傳回有效 JSON 變更。') from exc
    if not isinstance(proposal, dict) or not isinstance(proposal.get('files'), list):
        raise ValueError('變更格式錯誤。')
    files = {}
    for item in proposal['files']:
        if not isinstance(item, dict):
            raise ValueError('變更項目格式錯誤。')
        name, content = item.get('path'), item.get('content')
        if not isinstance(name, str) or name not in selected or name not in EDITABLE or name in files:
            raise ValueError('變更超出選取的模組，或重複路徑。')
        if not isinstance(content, str) or not content.strip() or len(content.encode('utf-8')) > 100_000 or '\x00' in content:
            raise ValueError('變更內容空白、過大或包含無效字元。')
        if name.endswith('.py'):
            ast.parse(content, filename=name)
        files[name] = content.encode('utf-8')
    if not files:
        raise ValueError('模型沒有提出程式變更。')
    return files


def execution_limits():
    """Fresh, host-controlled limits recorded for each new revision run."""
    return {'full_test_seconds': FULL_TEST_TIMEOUT_SECONDS,
            'check_seconds': CHECK_TIMEOUT_SECONDS,
            'acceptance_seconds': ACCEPTANCE_TIMEOUT_SECONDS,
            'publication_seconds': PUBLICATION_TIMEOUT_SECONDS}


def run_checked(command, cwd, log, cancel=None, timeout=CHECK_TIMEOUT_SECONDS):
    if type(timeout) not in (int, float) or not 0 < timeout <= PUBLICATION_TIMEOUT_SECONDS:
        raise ValueError('驗證或本機提交時限需為正數，且不得超過900秒。')
    if cancel and cancel.is_set():
        raise EngineError('自我改進已停止，尚未套用的變更保留於本機紀錄。', 'cancelled')
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    with Path(log).open('wb') as output:
        process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL,
            stdout=output, stderr=subprocess.STDOUT, env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if cancel and cancel.is_set():
                    raise EngineError('自我改進已停止，尚未套用的變更保留於本機紀錄。', 'cancelled')
                if time.monotonic() >= deadline:
                    raise EngineError(f'驗證或本機提交逾時（上限{timeout:g}秒）；請查看本機紀錄。', 'validation_timeout')
                time.sleep(.1)
            if process.returncode:
                raise ValueError('驗證或本機提交失敗，詳細紀錄：' + str(log))
        finally:
            CodexEngine.stop(process)
            process.wait(timeout=10)


def unchanged(root, baseline, original, *, tracked_only=False):
    if clean_head(root, tracked_only=tracked_only) != baseline:
        raise ValueError('驗證期間版本已變動，停止套用。')
    if any((root / name).is_symlink() or digest((root / name).read_bytes()) != digest(content)
           for name, content in original.items()):
        raise ValueError('驗證期間原始檔案已變動，停止套用。')


def improve(goal, selected=None, *, root=ROOT, engine=None, cancel=None, progress=None, acceptance=None, holdout=None,
            local_style=False, preview=False, _reviewed_preview=None):
    """Evaluate one proposal against a clean base and optionally apply it."""
    from . import style_proposals
    root = Path(root).resolve()
    if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 4000:
        raise ValueError('改善方向需為 1–4000 字。')
    defaults = [style_proposals.MODULE] if local_style else [EDITABLE[0], EDITABLE[3]]
    selected = list(defaults if selected is None else selected)
    if not selected or len(selected) != len(set(selected)) or any(name not in EDITABLE for name in selected):
        raise ValueError('只可選擇列出的溝通與理解模組。')
    suite = validate_suite(acceptance, selected) if acceptance is not None else None
    if local_style and (selected != [style_proposals.MODULE] or not suite or engine is None
                        or not callable(getattr(engine, 'describe', None))
                        or engine.describe().get('runs_on_this_computer') is not True):
        raise ValueError('本機短語改碼需要本機模型、溝通模組與回答長度驗收例子。')
    if preview and not local_style:
        raise ValueError('試跑適用於本機短語改碼。')
    if _reviewed_preview is not None and (not local_style or preview):
        raise ValueError('已核對的試跑只能用於本機短語套用。')
    withheld = validate_suite(holdout) if holdout is not None else None
    if withheld is not None:
        if suite is None:
            raise ValueError('保留驗收需搭配提供給模型的驗收案例。')
        def inputs(case):
            return json.dumps({key:value for key,value in case.items() if key not in ('id','expect')},sort_keys=True,ensure_ascii=False)
        provided = {inputs(case) for case in suite['cases']}
        if any(inputs(case) in provided for case in withheld['cases']):
            raise ValueError('保留案例不可重複本輪提供給模型的輸入。')
    state_dir = root / 'data' / 'evolution'
    state_dir.mkdir(parents=True, exist_ok=True)
    lock = state_dir / 'active.lock'
    try:
        handle = lock.open('x', encoding='utf-8')
    except FileExistsError as exc:
        raise ValueError('已有自我改進鎖定；若前次異常中斷，確認程序停止後再移除 data/evolution/active.lock。') from exc
    report = None
    applied = False
    try:
        with handle:
            handle.write(str(os.getpid()))
        baseline = clean_head(root, tracked_only=preview)
        if _reviewed_preview is not None and baseline != _reviewed_preview['base_commit']:
            raise ValueError('目前基底已改變，請依新版本重新試跑。')
        run_id = time.strftime('%Y%m%d-%H%M%S-') + uuid.uuid4().hex[:8]
        folder = state_dir / run_id
        candidate = folder / 'candidate'
        candidate.mkdir(parents=True)
        limits = execution_limits()
        report = {'id': run_id, 'goal': goal.strip(), 'base_commit': baseline,
                  'selected': selected, 'status': 'preparing', 'checks': [], 'directory': str(folder),
                  'execution_limits': dict(limits),
                  'acceptance': {'status': 'pending' if suite else 'not_provided'},
                  'holdout': {'status': 'pending' if withheld else 'not_provided'}}
        if local_style:
            report.update(proposal_mode='local_style', proposal_engine=engine.describe(), preview=preview)
        if _reviewed_preview is not None:
            report['source_preview'] = {key: _reviewed_preview[key] for key in ('id', 'fingerprint')}

        def save(status):
            report['status'] = status
            temp = folder / 'report.tmp'
            temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            temp.replace(folder / 'report.json')
            if progress:
                progress(status)

        save('preparing')
        # Copy tracked source only; conversations, memories, keys and .git are not copied.
        original = {}
        for name in git(root, 'ls-files', '-z').split('\0'):
            if not name:
                continue
            path = root / name
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError('原始碼包含連結或越界路徑。')
            original[name] = path.read_bytes()
            target = candidate / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(original[name])
        if (_reviewed_preview is not None
                and digest(original[style_proposals.MODULE]) != _reviewed_preview['original_sha256']):
            raise ValueError('目前程式內容與已核對的試跑基底不一致。')
        baseline_observations = None
        withheld_baseline = None
        suite_bytes = json.dumps(suite, ensure_ascii=False, indent=2).encode('utf-8') if suite else None
        suite_path = folder / 'acceptance.json'
        if suite:
            suite_path.write_bytes(suite_bytes)
            report['acceptance_sha256'] = digest(suite_bytes)
        withheld_bytes = json.dumps(withheld,ensure_ascii=False,indent=2).encode('utf-8') if withheld else None
        withheld_path = folder / 'holdout.json'
        if withheld:
            withheld_path.write_bytes(withheld_bytes)
            report['holdout_sha256'] = digest(withheld_bytes)

        def unchanged_suites():
            for path, frozen in ((suite_path,suite_bytes),(withheld_path,withheld_bytes)):
                if frozen is not None and (path.is_symlink() or path.read_bytes() != frozen):
                    raise ValueError('驗收案例被改動，停止本輪。')

        def observe(phase, *, held_out=False):
            unchanged_suites()
            observed_suite = withheld if held_out else suite
            observed_path = withheld_path if held_out else suite_path
            output = folder / (phase + '-observations.json')
            run_checked([sys.executable, 'scripts/observe_acceptance.py', '--suite', str(observed_path),
                         '--output', str(output)], candidate, folder / (phase + '-acceptance.log'), cancel,
                        timeout=limits['acceptance_seconds'])
            unchanged_suites()
            with output.open('rb') as stream:
                raw = stream.read(2_000_001)
            if len(raw) > 2_000_000:
                raise ValueError('驗收觀察過大。')
            result = strict_json(raw.decode('utf-8'))
            grade(observed_suite, result)  # Host validates IDs, structure and types.
            return result

        if suite:
            save('baseline_testing')
            baseline_observations = observe('baseline')
            if withheld:
                save('holdout_baseline_testing')
                withheld_baseline = observe('baseline-holdout',held_out=True)
                report['holdout'] = {'status':'baseline_measured','baseline':grade(withheld,withheld_baseline)}
            for name, content in original.items():
                if (candidate / name).is_symlink() or (candidate / name).read_bytes() != content:
                    raise ValueError('改前測試更動原始碼，停止本輪。')
            report['acceptance'] = {'status': 'baseline_measured', 'baseline': grade(suite, baseline_observations)}
            if all(row['passed'] for row in report['acceptance']['baseline']):
                if preview:
                    unchanged(root, baseline, original, tracked_only=True)
                report['acceptance'] = compare(suite, baseline_observations, baseline_observations)
                if withheld:
                    passed = all(row['passed'] for row in report['holdout']['baseline'])
                    report['holdout']['status'] = 'baseline_passed' if passed else 'baseline_failed'
                    if not passed:
                        save('needs_reproduction')
                        return report
                save('no_change_needed')
                return report
        unchanged_suites()
        source = {name: original[name].decode('utf-8') for name in selected}
        save('rechecking_preview' if _reviewed_preview is not None else 'generating')
        if cancel and cancel.is_set():
            raise EngineError('自我改進已停止，沒有套用變更。')
        if local_style:
            data = style_proposals.proposal_input(source[style_proposals.MODULE], goal.strip(), suite)
            prompt = style_proposals.GUIDE + '\n' + data
            (folder / 'proposal-input.txt').write_text(prompt, encoding='utf8')
        else:
            engine = engine or CodexEngine(folder, timeout=300)
            prompt = ('你正在修改自己的個人 AI 助理程式。完成一個明確的改善，保留公開函式與既有行為。'
                      '只改給定檔案，不執行工具，不存取網路或個人資料，不加入隱藏副作用或外部依賴。'
                      '回傳純 JSON，不要 Markdown：{"files":[{"path":"指定路徑","content":"完整新檔內容"}]}。'
                      '每個檔案最多 100000 UTF-8 bytes。無法達成時回傳空 files，不能假稱完成。\n' +
                      json.dumps({'goal': goal.strip(), 'source': source, 'acceptance': suite}, ensure_ascii=False))
        raw = engine.answer(prompt, cancel)
        (folder / 'proposal.json').write_text(raw, encoding='utf-8')
        if local_style:
            module = source[style_proposals.MODULE]
            try:
                revised = style_proposals.apply_proposal(module, raw, suite)
            except style_proposals.UngroundedCue:
                if _reviewed_preview is not None:
                    raise
                prompt = style_proposals.repair_input(raw, suite, report['acceptance']['baseline'])
                (folder / 'proposal.json').rename(folder / 'ungrounded-proposal.json')
                (folder / 'repair-input.txt').write_text(prompt, encoding='utf8')
                report['retried_ungrounded_cue'] = True
                save('repairing_proposal')
                raw = engine.answer(prompt, cancel)
                (folder / 'proposal.json').write_text(raw, encoding='utf8')
                revised = style_proposals.apply_proposal(module, raw, suite)
            report['style_change'] = strict_json(raw)
            edits = {style_proposals.MODULE: revised.encode('utf8')}
            if (_reviewed_preview is not None
                    and digest(edits[style_proposals.MODULE]) != _reviewed_preview['candidate_sha256']):
                raise ValueError('重建的候選程式與已核對的試跑內容不一致。')
        else:
            edits = parse_proposal(raw, selected)
        edits = {name: content for name, content in edits.items() if content != original[name]}
        if not edits:
            raise ValueError('模型未產生實際差異。')
        report['files'] = {name: digest(content) for name, content in edits.items()}
        for name, content in edits.items():
            (candidate / name).write_bytes(content)
        save('testing')
        for index, command in enumerate([] if preview else CHECKS):
            timeout = limits['full_test_seconds'] if tuple(command) == FULL_TEST_CHECK else limits['check_seconds']
            run_checked([sys.executable, *command], candidate, folder / f'check-{index}.log', cancel, timeout=timeout)
            report['checks'].append({'command': list(command), 'passed': True, 'timeout_seconds': timeout})
            save('testing')
        if suite:
            save('acceptance_testing')
            observations = observe('candidate')
            report['acceptance'] = compare(suite, baseline_observations, observations)
            save('acceptance_testing')
            if report['acceptance']['status'] != 'verified_improvement':
                raise ValueError('本輪驗收未通過：需全部案例符合預期，且至少修好一個原本失敗的案例。原程式未套用。')
        if withheld:
            save('holdout_testing')
            withheld_observations = observe('candidate-holdout',held_out=True)
            comparison = compare(withheld,withheld_baseline,withheld_observations)
            comparison['status'] = 'passed' if comparison['candidate_passed'] == comparison['total'] else 'failed'
            report['holdout'] = comparison
            save('holdout_testing')
            if comparison['status'] != 'passed':
                raise ValueError('保留驗收未通過，原程式未套用；失敗案例不會自動提供給提案模型。')
        unchanged_suites()
        # Checks cannot silently alter source or protected validators.
        for name, old in original.items():
            path = candidate / name
            if path.is_symlink() or path.read_bytes() != edits.get(name, old):
                raise ValueError('驗證過程改動了候選檔案，拒絕套用。')
        if cancel and cancel.is_set():
            raise EngineError('自我改進已停止，沒有套用變更。')
        unchanged(root, baseline, original, tracked_only=preview)
        if preview:
            save('preview_verified')
            return report
        save('applying')
        replaced = []
        try:
            for name, content in edits.items():
                path = root / name
                temp = path.with_name(path.name + '.evolution-tmp')
                with temp.open('xb') as out:
                    out.write(content)
                temp.replace(path)
                replaced.append(name)
        except Exception:
            for name in replaced:
                (root / name).write_bytes(original[name])
            raise
        applied = True
        save('committing')
        command = [sys.executable, str(root / 'scripts/publish.py'), '--message',
                   'Verified self-improvement ' + run_id, '--expected-head', baseline]
        for name in edits:
            command.extend(['--expected-file', name])
            command.extend(['--expected-sha256', name + '=' + digest(edits[name])])
        run_checked(command, root, folder / 'publish.log', timeout=limits['publication_seconds'])
        commit = clean_head(root)
        names = git(root, 'diff-tree', '--no-commit-id', '--name-only', '-r', commit).splitlines()
        if (commit == baseline or git(root, 'rev-parse', commit + '^') != baseline or set(names) != set(edits)
                or any(git(root, 'rev-parse', commit + ':' + name) != git(root, 'hash-object', '--path', name, '--', name)
                       or digest((root / name).read_bytes()) != report['files'][name] for name in names)):
            raise ValueError('本機提交與已驗證的改動不一致。')
        report['commit'] = commit
        save('committed_local')
        return report
    except Exception as exc:
        if report is not None:
            report['error'] = str(exc)
            report['current_commit'] = git(root, 'rev-parse', 'HEAD')
            save('applied_unverified' if applied else 'not_applied')
        raise
    finally:
        lock.unlink(missing_ok=True)


def rollback(run_id, *, root=ROOT):
    """Revert a verified current local or historical published revision."""
    import re
    root = Path(root).resolve()
    if not isinstance(run_id, str) or not re.fullmatch(r'\d{8}-\d{6}-[a-f0-9]{8}', run_id):
        raise ValueError('無效的自我改進紀錄 ID。')
    state_dir = root / 'data/evolution'
    lock = state_dir / 'active.lock'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(str(os.getpid()))
    try:
        folder = state_dir / run_id
        path = folder / 'report.json'
        report = json.loads(path.read_text(encoding='utf-8'))
        commit = report.get('commit')
        if report.get('status') not in {'committed_local', 'published'} or clean_head(root) != commit:
            raise ValueError('只可回復目前最新且已確認提交的自我改進版本。')
        if git(root, 'rev-parse', commit + '^') != report.get('base_commit'):
            raise ValueError('版本父節點與紀錄不符。')
        names = set(git(root, 'diff-tree', '--no-commit-id', '--name-only', '-r', commit).splitlines())
        if not names or names != set(report.get('files', {})) or not names.issubset(EDITABLE):
            raise ValueError('版本變更範圍與自我改進紀錄不符。')
        run_checked(['git', 'revert', '--no-edit', commit], root, folder / 'rollback.log')
        publication_timeout = execution_limits()['publication_seconds']
        reverted = git(root, 'rev-parse', 'HEAD')
        report['rollback'] = {'status': 'reverted_unverified', 'commit': reverted,
                              'publication_timeout_seconds': publication_timeout}
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        run_checked([sys.executable, str(root / 'scripts/publish.py'), '--verify-head', reverted],
                    root, folder / 'rollback-publish.log', timeout=publication_timeout)
        if (clean_head(root) != reverted or git(root, 'rev-parse', reverted + '^') != commit
                or git(root, 'rev-parse', reverted + '^{tree}') != git(root, 'rev-parse', report['base_commit'] + '^{tree}')):
            raise ValueError('本機回復提交與原版本內容不一致。')
        report['rollback']['status'] = 'committed_local'
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        return report['rollback']
    finally:
        lock.unlink(missing_ok=True)
