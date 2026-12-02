"""Answer about saved local learning records without running a model."""
import re
import unicodedata

from .context import BRIEF_MESSAGE_PREFIX


MODE = 'local_web_learning_status'
FIELD = 'web_learning_status'
_QUESTION = re.compile(
    r'(?:請 *(?:查詢|查看|查) *)?(?:(?:目前|現在) *)?(?:本機模型|本機|LoRA) *'
    r'(?:(?:目前|現在) *)?(?:學習進度|微調進度|重載驗收進度|驗收進度|學(?:習)?到(?:哪裡|哪一步))'
    r'(?: *如何)?[。.!?]?', re.IGNORECASE,
)
_AVAILABILITY = re.compile(
    r'(?:請 *(?:查詢|查看|查) *)?(?:(?:本機|目前) *)?'
    r'有(?:哪些|哪一個|沒有)?(?:可採用|已通過驗收)的(?:本機)?(?:微調|LoRA)版本(?:嗎)?[。.!?]?', re.IGNORECASE,
)
_REJECTION = re.compile(
    r'(?:請問 *)?最近(?:一次|一個|的)? *(?:本機 *)?(?:微調|LoRA)(?:批次|版本)? *'
    r'為什麼(?:沒有|沒|未)(?:被)?(?:採用|通過(?:驗收)?)[。.!?]?', re.IGNORECASE,
)
_CORRECTION = re.compile(
    r'(?:請問 *)?(?:回答|回覆|訊息) *#(?P<id>[1-9][0-9]{0,17}) *的更正 *(?:'
    r'學了嗎|學會了嗎|有(?:沒有)?(?:進入|用於)(?:本機)?微調(?:嗎)?|(?:本機)?(?:學習|微調)進度(?:如何)?)'
    r'[。.!?]?', re.IGNORECASE,
)
_ID = re.compile(r'[0-9a-f]{32}')
_SHA = re.compile(r'[0-9a-f]{64}')
_INVALID = '本機學習進度與保存的查閱紀錄不符。'
_STAGES = {'prepared': '尚未開始', 'waiting': '紀錄停在等待閒置', 'baseline': '紀錄停在底座驗收',
           'training': '紀錄停在微調', 'converting': '紀錄停在轉檔', 'checking': '紀錄停在重載驗收',
           'cancelled': '已停止', 'interrupted': '曾中斷', 'failed': '未完成', 'stale': '待重新核對',
           'validated': '保存的驗收結果為通過', 'rejected': '未達採用條件', 'already_correct': '底座已符合未見題',
           'needs_new_holdout': '需更換驗收題'}
_FIT = {'adapter': '已核對此批次的權重更新紀錄與適配器檔案。',
        'checkpoint': '已核對此批次的權重更新紀錄與微調權重檔案。',
        'unverified': '此批次的權重更新紀錄或檔案待核對。',
        'none': '此批次尚無已保存的權重更新紀錄。'}
_GROUPS = {'holdout': ('未見題', 1, 2), 'retention': ('舊技能', 2, 4), 'examples': ('確認更正', 1, 8)}
_REJECTION_PHASES = {'baseline': '底座驗收', 'candidate': '候選重載'}
_REJECTION_REASONS = {'model_calls': '至少一道題記錄的模型呼叫為 0 次，缺少模型作答驗收。',
                      'output_limit': '至少一道題達到輸出上限。',
                      'retention': '舊技能對照未通過。',
                      'example': '確認更正未全數答對。',
                      'holdout': '未見題答覆未符合預期。'}
_SOURCE_STATES = {'current': '目前有效', 'withdrawn': '已撤回', 'revised': '已改版',
                  'unavailable': '來源無法核對', 'needs_review': '來源待重新核對',
                  'superseded': '同一問題已有較新的確認', 'scope_withdrawn': '同一問題的最新確認已撤回',
                  'scope_needs_review': '同一問題的最新確認待核對', 'cross_chat_conflict': '不同對話的同一問題有衝突'}


def _request_text(question):
    if not isinstance(question, str) or len(question) > 100:
        return ''
    return unicodedata.normalize('NFKC', question).strip().removeprefix(BRIEF_MESSAGE_PREFIX).lstrip()


def matches(question):
    request = _request_text(question)
    return bool(_QUESTION.fullmatch(request) or _AVAILABILITY.fullmatch(request) or _REJECTION.fullmatch(request)
                or _CORRECTION.fullmatch(request))


def correction_target(question):
    match = _CORRECTION.fullmatch(_request_text(question))
    return int(match['id']) if match else None


def _answer_exists(db, sid, before, target):
    return db.execute("SELECT 1 FROM messages WHERE session_id=? AND id=? AND id<? AND role='assistant'",
                      (sid, target, before)).fetchone() is not None


def _capture_correction(store, sid, before, target, batch):
    from . import chat_history, learning_queue as queue, qwen27_learning as qwen

    sid = chat_history.session_id(sid)
    with store.connect() as db:
        db.execute('BEGIN')
        chat_history.assert_active(db, sid)
        found = _answer_exists(db, sid, before, target)
        pinned = queue.latest_for_feedback(db, target) if found else None
        entry = None
        if pinned is not None:
            state = qwen.example_source_state(store, db, pinned, qwen.training_scope_check(store, db))
            entry = {**{key: pinned[key] for key in ('id', 'revision', 'fingerprint')}, 'state': state['source_state']}
    batches = qwen.correction_saved_summary(store, pinned, selected=batch) if pinned is not None else []
    return {'answer_found': found, 'entry': entry, 'batches': batches}


def capture(store, question, description, *, sid=None, before=2**63 - 1):
    from .html_chat import ALIAS, model_reference
    from .qwen27_learning import latest_saved_summary, saved_adoption_summary

    reference = model_reference(description)
    selection = None
    if reference is not None:
        option = reference[0]
        batch = description.get('adapter_batch') if option == ALIAS and description.get('confirmed_batch') else None
        selection = {'option': option, 'batch': batch if isinstance(batch, str) and _ID.fullmatch(batch) else None}
    request = _request_text(question)
    if target := correction_target(question):
        correction = _capture_correction(store, sid, before, target, selection['batch'] if selection else None)
        return {'request': question, 'selection': selection, 'correction': correction}
    latest = latest_saved_summary(store, include_rejection=bool(_REJECTION.fullmatch(request)))
    plan = {'request': question, 'selection': selection, 'latest': latest}
    if _AVAILABILITY.fullmatch(request):
        plan['adoption'] = saved_adoption_summary(store, selected=selection['batch'] if selection else None)
    return plan


def _checked_counts(counts, total, *, fields):
    if (not isinstance(counts, dict) or set(counts) != fields
            or type(counts['saved']) is not int or type(counts['matched']) is not int
            or not 0 <= counts['matched'] <= counts['saved'] <= total):
        raise ValueError(_INVALID)


def _group_line(score, totals):
    groups = score['groups']
    if not isinstance(groups, dict) or groups.keys() != _GROUPS.keys():
        raise ValueError(_INVALID)
    parts = []
    for group, (label, _, _) in _GROUPS.items():
        size, counts = totals[group], groups[group]
        _checked_counts(counts, size, fields={'saved', 'matched'})
        left = size - counts['saved']
        text = f'{label} {counts["matched"]}/{size}'
        parts.append(text + (f'（{left} 題尚未驗收）' if left else ''))
    if any(sum(counts[key] for counts in groups.values()) != score[key] for key in ('saved', 'matched')):
        raise ValueError(_INVALID)
    return ' · '.join(parts)


def _adoption_lines(report, selected):
    if (not isinstance(report, dict) or set(report) != {'eligible', 'under_review'}
            or not isinstance(entries := report['eligible'], list)
            or type(pending := report['under_review']) is not int or not 0 <= pending <= 13
            or len(entries) + pending > 13):
        raise ValueError(_INVALID)
    found = set()
    lines = [f'可採用版本 {len(entries)} 個（模型選單的近期批次）。' if entries else
             '模型選單的近期批次目前沒有可採用的微調版本。']
    for entry in entries:
        if (not isinstance(entry, dict) or set(entry) != {'id', 'adapter_sha256', 'holdouts', 'examples'}
                or not isinstance(batch := entry['id'], str) or not _ID.fullmatch(batch) or batch in found
                or not isinstance(digest := entry['adapter_sha256'], str) or not _SHA.fullmatch(digest)
                or type(holdouts := entry['holdouts']) is not int or not 1 <= holdouts <= 2
                or type(examples := entry['examples']) is not int or not 1 <= examples <= 8):
            raise ValueError(_INVALID)
        found.add(batch)
        marker = '（目前聊天選用）' if batch == selected else ''
        lines.append(f'BF16 LoRA {batch[:8]}{marker} · 通過 {holdouts} 道未見題及 {examples} 筆確認更正。')
    if pending:
        lines.append(f'{pending} 個曾通過但目前待重新核對。')
    if selected and selected not in found:
        lines.append('查詢時選用的 LoRA 目前待重新核對。')
    return lines


def _correction_lines(report, target, selected):
    if (not isinstance(report, dict) or set(report) != {'answer_found', 'entry', 'batches'}
            or type(report['answer_found']) is not bool or not isinstance(report['batches'], list)
            or len(report['batches']) > 3):
        raise ValueError(_INVALID)
    entry = report['entry']
    if entry is None:
        if report['batches']:
            raise ValueError(_INVALID)
        return ([f'回答 #{target} 目前沒有已確認的學習更正。'] if report['answer_found'] else
                ['找不到這段對話中的指定回答，請核對回答編號。'])
    from .learning_queue import MAX_REVISIONS

    if (not report['answer_found'] or not isinstance(entry, dict) or set(entry) != {'id', 'revision', 'fingerprint', 'state'}
            or not isinstance(entry['id'], str) or not _ID.fullmatch(entry['id'])
            or not isinstance(entry['fingerprint'], str) or not _SHA.fullmatch(entry['fingerprint'])
            or type(entry['revision']) is not int or not 1 <= entry['revision'] <= MAX_REVISIONS
            or not isinstance(entry['state'], str) or entry['state'] not in _SOURCE_STATES):
        raise ValueError(_INVALID)
    lines = [f'回答 #{target} 的更正第 {entry["revision"]} 版 · {_SOURCE_STATES[entry["state"]]}。']
    jobs = set()
    for row in report['batches']:
        if (not isinstance(row, dict) or set(row) != {'id', 'status', 'fit', 'scores', 'available', 'evidence_sha256'}
                or not isinstance(row['id'], str) or not _ID.fullmatch(row['id']) or row['id'] in jobs
                or not isinstance(row['status'], str) or not re.fullmatch('[a-z_]{1,48}', row['status'])
                or not isinstance(row['fit'], str) or row['fit'] not in _FIT
                or type(row['available']) is not bool or (row['available'] and (row['status'] != 'validated' or row['fit'] != 'adapter'))
                or not isinstance(row['evidence_sha256'], str) or not _SHA.fullmatch(row['evidence_sha256'])
                or not isinstance(row['scores'], dict) or set(row['scores']) != {'baseline', 'candidate'}
                or any(value is not None and type(value) is not bool for value in row['scores'].values())):
            raise ValueError(_INVALID)
        jobs.add(row['id'])
        label = ' · 查詢時選用' if selected == row['id'] else ''
        lines.append(f'批次 {row["id"][:8]}{label} · {_STAGES.get(row["status"], "紀錄狀態待核對")}。')
        lines.append(_FIT[row['fit']])
        if scores := [f'{name}{"答對" if row["scores"][phase] else "未答對"}'
                      for phase, name in (('baseline', '底座'), ('candidate', '獨立重載')) if row['scores'][phase] is not None]:
            lines.append('這筆更正的驗收 · ' + '、'.join(scores) + '。')
        if row['available']:
            lines.append('此批次通過未見題與舊技能等完整驗收，目前可選用。')
    if not jobs:
        lines.append('目前沒有可核對且納入這一版的 BF16 微調批次。')
    if selected and selected not in jobs:
        lines.append('未查得目前選用的 LoRA 納入這一版的證據。')
    return lines


def evaluate(plan):
    from .html_chat import ALIAS, MODEL_OPTIONS

    if not isinstance(plan, dict):
        raise ValueError(_INVALID)
    request = _request_text(plan.get('request'))
    fields = {'request', 'selection', 'latest'}
    adoption = _AVAILABILITY.fullmatch(request) is not None
    explain = _REJECTION.fullmatch(request) is not None
    target = correction_target(plan.get('request'))
    expected_fields = (fields - {'latest'}) | {'correction'} if target else fields | ({'adoption'} if adoption else set())
    if set(plan) != expected_fields or not (target or adoption or explain or _QUESTION.fullmatch(request)):
        raise ValueError(_INVALID)
    selection = plan['selection']
    label = '未能核對'
    batch = None
    if selection is not None:
        if (not isinstance(selection, dict) or set(selection) != {'option', 'batch'}
                or not isinstance(option := selection['option'], str) or option not in MODEL_OPTIONS):
            raise ValueError(_INVALID)
        label = MODEL_OPTIONS[option]['label']
        batch = selection['batch']
        if batch is not None:
            if option != ALIAS or not isinstance(batch, str) or not _ID.fullmatch(batch):
                raise ValueError(_INVALID)
            label += ' · LoRA ' + batch[:8]
    lines = ['查詢時聊天選用 ' + label + '。']
    if target:
        lines.extend(_correction_lines(plan['correction'], target, batch))
        output = '\n'.join(lines)
        return output, {'plan': plan, 'output': output}
    latest = plan['latest']
    if adoption:
        lines.extend(_adoption_lines(plan['adoption'], batch))
    if latest is None:
        lines.append('目前沒有可核對的本機微調批次。')
    else:
        fields = {'id', 'status', 'total', 'scores', 'can_reload', 'evidence_sha256'}
        detailed_fields = fields | {'fit', 'group_totals'}
        allowed_fields = (detailed_fields | {'rejection'},) if explain else (fields, detailed_fields)
        if (not isinstance(latest, dict) or set(latest) not in allowed_fields
                or not isinstance(batch_id := latest['id'], str) or not _ID.fullmatch(batch_id)
                or not isinstance(digest := latest['evidence_sha256'], str) or not _SHA.fullmatch(digest)
                or not isinstance(status := latest['status'], str) or not re.fullmatch(r'[a-z_]{1,48}', status)
                or type(latest['can_reload']) is not bool
                or (latest['can_reload'] and status not in ('cancelled', 'interrupted'))
                or type(total := latest['total']) is not int or not 1 <= total <= 14
                or not isinstance(scores := latest['scores'], dict) or set(scores) != {'baseline', 'candidate'}):
            raise ValueError(_INVALID)
        lines.append(f'最近可核對的 BF16 驗收批次 {batch_id[:8]} · {_STAGES.get(status, "紀錄狀態待核對")}。')
        evidence_lines = []
        totals = None
        if 'fit' in latest:
            totals, fit = latest['group_totals'], latest['fit']
            if (not isinstance(fit, str) or fit not in _FIT or not isinstance(totals, dict)
                    or totals.keys() != _GROUPS.keys()
                    or any(type(totals[key]) is not int or not low <= totals[key] <= high
                           for key, (_, low, high) in _GROUPS.items())
                    or sum(totals.values()) != total):
                raise ValueError(_INVALID)
            evidence_lines.append(_FIT[fit])
        for phase, name in (('baseline', '底座'), ('candidate', '重載')):
            score = scores[phase]
            _checked_counts(score, total, fields={'saved', 'matched', 'groups'} if totals else {'saved', 'matched'})
            evidence_lines.append(f'{name}已保存 {score["saved"]}/{total} 題，{score["matched"]} 題符合預期。')
            if totals:
                evidence_lines.append(name + '分項 · ' + _group_line(score, totals))
        if explain:
            rejection = latest['rejection']
            if rejection is not None:
                if (status != 'rejected' or not isinstance(rejection, dict) or set(rejection) != {'phase', 'reason'}
                        or not isinstance(phase := rejection['phase'], str) or phase not in _REJECTION_PHASES
                        or not isinstance(reason := rejection['reason'], str) or reason not in _REJECTION_REASONS
                        or scores[phase]['saved'] != total
                        or phase == 'baseline' and reason in ('holdout', 'example')):
                    raise ValueError(_INVALID)
                group = {'retention': 'retention', 'example': 'examples', 'holdout': 'holdout'}.get(reason)
                if group and scores[phase]['groups'][group]['matched'] == totals[group]:
                    raise ValueError(_INVALID)
                lines.append(f'{_REJECTION_PHASES[phase]} · {_REJECTION_REASONS[reason]}')
            elif status == 'rejected':
                lines.append('已保存的驗收資料不足以判定停止原因。')
        lines.extend(evidence_lines)
        if latest['can_reload']:
            left = total - scores['candidate']['saved']
            lines.append(f'尚有 {left} 題待重載驗收，可先從「本機模型學習」核對剩餘題目。' if left else
                         '已保存全部重載作答，批次仍待完成驗收判定。')
    output = '\n'.join(lines)
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def validate_origin(db, sid, before, plan, *, historical=True, store=None):
    if (target := correction_target(plan['request'])) is None:
        return
    from . import learning_queue as queue

    report = plan['correction']
    if _answer_exists(db, sid, before, target) != report['answer_found']:
        raise ValueError(_INVALID)
    if entry := report['entry']:
        cursor = db.execute('SELECT * FROM learning_examples WHERE id=? AND revision=?', (entry['id'], entry['revision']))
        row = cursor.fetchone()
        saved = queue.decode(dict(zip((column[0] for column in cursor.description), row, strict=True))) if row is not None else None
        if not saved or saved['fingerprint'] != entry['fingerprint'] or not saved['source'] or saved['source']['message_id'] != target:
            raise ValueError(_INVALID)
    if not historical and report['answer_found']:
        from . import qwen27_learning as qwen

        current = queue.latest_for_feedback(db, target)
        if (current['fingerprint'] if current else None) != (entry['fingerprint'] if entry else None):
            raise ValueError('更正版次已變更，請重新查閱這筆更正的學習進度。')
        if current is not None:
            state = qwen.example_source_state(store, db, current, qwen.training_scope_check(store, db))
            if state['source_state'] != entry['state']:
                raise ValueError('更正的效力已變更，請重新查閱這筆更正的學習進度。')
