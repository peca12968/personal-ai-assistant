"""Read explicitly imported evaluation evidence without running a model."""
import hashlib
import re
import unicodedata

from scripts.evaluation_reports import DRAFT_TRACE_MODE, GOAL_TRACE_MODE, LOCAL_TRACE_MODE, TRACE_MODE, digest, strict_json
from scripts import excerpt_layout_reports, native_web_reports
from scripts.review_understanding import summarize

from .context import BRIEF_MESSAGE_PREFIX
from .documents import MAX_FILE_BYTES, WEB_IMPORT_PREFIX


MODE = 'local_web_ability_review'
FIELD = 'web_ability_review'
VERSION = 1
NATIVE_VERSION = 2
HELDOUT_VERSION = 3
EXCERPT_LAYOUT_VERSION = 4
SOURCE_CHANGED = '評測報告或案例集已變更，請核對此對話中的文件編號。'
_INVALID = '助理能力說明與保存的評測紀錄不符。'
_PROMPT = r'(?:目前|現在) *(?:我的 *)?(?:(?:個人 *)?(?:AI *)?助理|AI) *(?:整體 *)?(?:能力|強度)(?: *如何)?'
_QUESTION = re.compile(rf'(?:用已完成的本機驗收說明 *)?{_PROMPT}[。.!?]?', re.I)
_DOCUMENT = r'\[D([1-9][0-9]{0,11})\]'
_REPORT = re.compile(rf'(?:請 *)?依評測報告 *{_DOCUMENT} *(?:和|及|與) *案例集 *{_DOCUMENT} *說明 *{_PROMPT}[。.!?]?', re.I)
_SCOPES = {LOCAL_TRACE_MODE: '本機模型的助理理解題組', TRACE_MODE: 'Codex 的助理理解題組',
           GOAL_TRACE_MODE: '助理目標執行題組', DRAFT_TRACE_MODE: '助理草稿題組', 'other': '報告所列案例'}
_COUNTS = ('pass', 'fail', 'unbound', 'pending', 'not_collected', 'errors')
_LABEL = re.compile(r'(?:Qwen3\.8-27B BF16(?: · (?:底座|LoRA (?:[a-f0-9]{8}|版本未記錄)))?|'
                    r'Qwen3\.8-27B Q8_0|Qwen3-4B BF16(?: · (?:底座|[a-z0-9_-]{1,64}))?)')
_HELDOUT_NAMES = {'same-name-distinct-record': '同名工作分辨單號', 'quoted-withdrawal-control': '引用撤回語句',
                  'reconfirmed-with-new-source': '以新來源重新確認'}


def references(question):
    if not isinstance(question, str) or len(question) > 140:
        return None
    text = unicodedata.normalize('NFKC', question).strip().removeprefix(BRIEF_MESSAGE_PREFIX).lstrip()
    if _QUESTION.fullmatch(text):
        return ()
    match = _REPORT.fullmatch(text)
    return tuple(map(int, match.groups())) if match else None


def subject(description):
    from .html_chat import model_reference

    reference = model_reference(description)
    if reference is None:
        return None
    revision = description.get('revision')
    selection = description.get('selection_fingerprint')
    return {'label': reference[1],
            'revision': revision if isinstance(revision, str) and re.fullmatch('[a-f0-9]{40}', revision) else None,
            'selection': selection if digest(selection) else None}


def _document(db, sid, document_id):
    return db.execute('''SELECT name, sha256, encoding, size_bytes,
                                CASE WHEN length(CAST(content AS BLOB))<=? THEN content END, source_path
                         FROM documents WHERE session_id=? AND id=?''', (MAX_FILE_BYTES, sid, document_id)).fetchone()


def _source(document_id, row):
    name, sha, encoding, size, content, path = row
    if (encoding != 'utf-8-sig' or not isinstance(content, str) or type(size) is not int or not 0 < size <= MAX_FILE_BYTES
            or not isinstance(path, str) or not path.startswith(WEB_IMPORT_PREFIX)
            or not isinstance(name, str) or not name.lower().endswith('.json')):
        raise ValueError('請在此對話匯入原始 UTF-8 JSON 評測報告和案例集。')
    raw = content.encode('utf-8')
    if len(raw) + 3 == size:
        raw = b'\xef\xbb\xbf' + raw
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(SOURCE_CHANGED)
    return {'id': document_id, 'name': name, 'sha256': sha}, raw


def capture(db, sid, question, selected):
    ids = references(question)
    if ids is None or (ids and ids[0] == ids[1]):
        raise ValueError('請指定兩份不同的文件，分別是評測報告及原案例集。')
    plan = {'version': VERSION, 'request': question, 'selected': selected, 'report': None}
    if not ids:
        return plan
    sources = []
    payloads = []
    for document_id in ids:
        if (row := _document(db, sid, document_id)) is None:
            raise ValueError('請先在此對話匯入指定的評測報告及原案例集。')
        source, raw = _source(document_id, row)
        sources.append(source)
        payloads.append(raw)
    report = strict_json(payloads[0])
    if isinstance(report, dict) and report.get('mode') == excerpt_layout_reports.MODE:
        plan['version'] = EXCERPT_LAYOUT_VERSION
        plan['report'] = {'sources': sources, 'comparison': excerpt_layout_reports.summarize(report, payloads[1])}
        return plan
    if isinstance(report, dict) and report.get('mode') in (native_web_reports.MODE, native_web_reports.HELDOUT_MODE):
        plan['version'] = HELDOUT_VERSION if report['mode'] == native_web_reports.HELDOUT_MODE else NATIVE_VERSION
        plan['report'] = {'sources': sources, 'native': native_web_reports.summarize(report, payloads[1])}
        return plan
    summary = summarize(report, suite_bytes=payloads[1])
    scope = report.get('mode') if report.get('mode') in _SCOPES else 'other'
    measured = None
    if scope == LOCAL_TRACE_MODE:
        subjects = [subject(row['context']['engine_selection']) for row in report['results']]
        if subjects and all(item == subjects[0] for item in subjects):
            measured = subjects[0]
    bound = set(summary['bound_review_ids'])
    passed = sum(row['id'] in bound and row['reviews'][-1]['result'] == 'pass' for row in report['results'])
    plan['report'] = {'sources': sources, 'scope': scope, 'measured': measured, 'total': len(report['case_ids']),
                      'pass': passed, 'fail': len(bound) - passed, 'unbound': len(summary['unbound_review_ids']),
                      'pending': summary['reviews']['pending'], 'not_collected': summary['not_collected'],
                      'errors': summary['collection_errors']}
    return plan


def _valid_subject(value):
    return value is None or (isinstance(value, dict) and set(value) == {'label', 'revision', 'selection'}
            and isinstance(value['label'], str) and _LABEL.fullmatch(value['label'])
            and (value['revision'] is None or isinstance(value['revision'], str) and re.fullmatch('[a-f0-9]{40}', value['revision']))
            and (value['selection'] is None or digest(value['selection'])))


def _check_sources(sources, ids):
    if len(ids) != 2 or ids[0] == ids[1] or not isinstance(sources, list) or len(sources) != 2:
        raise ValueError(_INVALID)
    for source, document_id in zip(sources, ids, strict=True):
        if (not isinstance(source, dict) or set(source) != {'id', 'name', 'sha256'}
                or type(source['id']) is not int or source['id'] != document_id or not digest(source['sha256'])
                or not isinstance(source['name'], str) or len(source['name']) > 255 or not source['name'].lower().endswith('.json')):
            raise ValueError(_INVALID)


def _heldout_cases(native):
    expected_ids = None
    for cohort in native['cohorts']:
        rows = cohort['cases']
        if not isinstance(rows, list) or len(rows) != native['total']:
            raise ValueError(_INVALID)
        ids = []
        for row in rows:
            if (not isinstance(row, dict) or set(row) != {'id', 'layout', 'pass'} or not isinstance(row['id'], str)
                    or not re.fullmatch('[a-z0-9-]{1,64}', row['id']) or row['layout'] not in ('daily', 'compact')
                    or type(row['pass']) is not bool):
                raise ValueError(_INVALID)
            ids.append(row['id'])
        if len(set(ids)) != len(ids) or (expected_ids is not None and ids != expected_ids):
            raise ValueError(_INVALID)
        if sum(row['pass'] for row in rows) != cohort['pass']:
            raise ValueError(_INVALID)
        expected_ids = ids
    before, after = [cohort['cases'] for cohort in native['cohorts']]
    labels = {True: '通過', False: '未通過'}
    layout = {'daily': '一般提示', 'compact': '精簡提示'}
    return [f'{_HELDOUT_NAMES.get(first["id"], first["id"])}，{labels[first["pass"]]}（{layout[first["layout"]]}）'
            f' → {labels[second["pass"]]}（{layout[second["layout"]]}）。'
            for first, second in zip(before, after, strict=True)]


def _native_lines(report, ids, selected, *, heldout=False):
    if not isinstance(report, dict) or set(report) != {'sources', 'native'}:
        raise ValueError(_INVALID)
    _check_sources(report['sources'], ids)
    native = report['native']
    if (not isinstance(native, dict) or set(native) != {'revision', 'total', 'cohorts'}
            or not native_web_reports.revision(native['revision']) or type(native['total']) is not int
            or not 0 < native['total'] <= 64 or not isinstance(native['cohorts'], list) or len(native['cohorts']) != 2):
        raise ValueError(_INVALID)
    lines = [f'已核對評測報告 [D{ids[0]}]、原案例集 [D{ids[1]}] 與兩組逐題的原生請求、回覆和交付。']
    scope = '保留的未見口語交接題' if heldout else '口語交接題'
    case_description = scope if heldout else '口語交接題目'
    lines.append(f'歷史評測使用 Qwen3.8-27B Q8_0，GGUF 版次 {native["revision"]}。'
                 f'兩組使用相同的{case_description}與生成設定。')
    labels = ('較早候選', '修訂候選') if heldout else ('基線', '候選')
    fields = {'head', 'engine_sha256', 'pass', 'input', 'output'}
    if heldout:
        fields.add('cases')
    for label, cohort in zip(labels, native['cohorts'], strict=True):
        if (not isinstance(cohort, dict) or set(cohort) != fields
                or not native_web_reports.revision(cohort['head']) or not digest(cohort['engine_sha256'])
                or any(type(cohort[key]) is not int for key in ('pass', 'input', 'output'))
                or not 0 <= cohort['pass'] <= native['total'] or min(cohort['input'], cohort['output']) < native['total']):
            raise ValueError(_INVALID)
        lines.append(f'{label} {cohort["pass"]}/{native["total"]} 題通過，輸入 {cohort["input"]:,} tokens，'
                     f'回覆 {cohort["output"]:,} tokens。引擎來源 SHA-256 {cohort["engine_sha256"][:12]}。')
    if heldout:
        lines.extend(_heldout_cases(native))
    if selected and selected['label'] == 'Qwen3.8-27B Q8_0' and selected['revision'] == native['revision']:
        lines.append(f'目前選用的 GGUF 版次相符。成績適用於當時的兩版助理與這組{scope}。')
    else:
        lines.append(f'成績適用於報告所列的 Q8_0 權重、{scope}與當時的兩版助理。')
    return lines


def _excerpt_layout_lines(report, ids):
    if not isinstance(report, dict) or set(report) != {'sources', 'comparison'}:
        raise ValueError(_INVALID)
    _check_sources(report['sources'], ids)
    comparison = report['comparison']
    if (not isinstance(comparison, dict) or set(comparison) != {'model', 'revision', 'baseline', 'layout_source_sha256', 'cases'}
            or not isinstance(comparison['model'], str) or comparison['model'] not in excerpt_layout_reports.MODELS
            or not native_web_reports.revision(comparison['revision'])
            or not isinstance(comparison['baseline'], str) or not re.fullmatch('[a-f0-9]{8}', comparison['baseline'])
            or not digest(comparison['layout_source_sha256']) or not isinstance(comparison['cases'], list)
            or len(comparison['cases']) != len(excerpt_layout_reports.CASES)):
        raise ValueError(_INVALID)
    model = excerpt_layout_reports.MODELS[comparison['model']]
    lines = [f'已核對評測報告 [D{ids[0]}] 與原案例集 [D{ids[1]}]。',
             f'評測使用 {model} 底座，權重版本 {comparison["revision"]}。',
             f'對照組停用同名摘錄共用，參照提交 {comparison["baseline"]}。',
             f'提示版面程式 SHA-256 {comparison["layout_source_sha256"]}。']
    for row, (case, title) in zip(comparison['cases'], excerpt_layout_reports.CASES.items(), strict=True):
        if (not isinstance(row, dict) or set(row) != {'case', 'question', 'documents', 'passed', *excerpt_layout_reports.ARMS}
                or row['case'] != case or not isinstance(row['question'], str) or not 0 < len(row['question']) <= 1000
                or type(row['passed']) is not bool or not isinstance(row['documents'], list)
                or len(row['documents']) != 2 or any(not digest(item) for item in row['documents'])):
            raise ValueError(_INVALID)
        lines.extend(('', f'{title} · {"通過" if row["passed"] else "未通過"}', f'原問　{row["question"]}',
                      f'原版文件 SHA-256 {row["documents"][0]}\n新版文件 SHA-256 {row["documents"][1]}'))
        for arm, title in zip(excerpt_layout_reports.ARMS, ('對照組', '共用摘錄組'), strict=True):
            attempt = row[arm]
            if (not isinstance(attempt, dict) or set(attempt) != {'answer', 'input_tokens', 'output_tokens', 'elapsed_ms', 'exact'}
                    or not isinstance(attempt['answer'], str) or not 0 < len(attempt['answer']) <= 8000
                    or type(attempt['exact']) is not bool
                    or any(type(attempt[key]) is not int or not 0 < attempt[key] <= 10**7
                           for key in ('input_tokens', 'output_tokens', 'elapsed_ms'))):
                raise ValueError(_INVALID)
            grade = 'JSON 與引用正確' if attempt['exact'] else 'JSON 或引用有誤'
            lines.append(f'{title} · 輸入 {attempt["input_tokens"]:,} · 回覆 {attempt["output_tokens"]:,} tokens'
                         f' · {attempt["elapsed_ms"] / 1000:.1f} 秒 · {grade}\n{attempt["answer"]}')
        before, after = (row[arm]['input_tokens'] for arm in excerpt_layout_reports.ARMS)
        lines.append(f'共用組輸入相對對照組變動 {(after - before) / before:+.1%}。')
    lines.extend(('', '這次查詢重算檔案裡的三題結果。所列耗時與用量來自匯入的評測紀錄。'))
    return lines


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) != {'version', 'request', 'selected', 'report'}
            or type(plan['version']) is not int
            or plan['version'] not in (VERSION, NATIVE_VERSION, HELDOUT_VERSION, EXCERPT_LAYOUT_VERSION)
            or not _valid_subject(plan['selected'])
            or (ids := references(plan['request'])) is None):
        raise ValueError(_INVALID)
    selected, report = plan['selected'], plan['report']
    lines = [f'查詢時聊天選用 {selected["label"]}。' if selected else '查詢時的聊天選用版本無法核對。']
    if plan['version'] == EXCERPT_LAYOUT_VERSION:
        lines.extend(_excerpt_layout_lines(report, ids))
        return '\n'.join(lines), {'plan': plan}
    if plan['version'] in (NATIVE_VERSION, HELDOUT_VERSION):
        lines.extend(_native_lines(report, ids, selected, heldout=plan['version'] == HELDOUT_VERSION))
        return '\n'.join(lines), {'plan': plan}
    if not ids:
        if report is not None:
            raise ValueError(_INVALID)
        lines.append('這則查詢沒有指定評測報告，還無法用實測結果評估目前助理的能力。'
                     '可匯入本機 JSON 評測報告與原案例集，並送出「依評測報告 [D1] 和案例集 [D2] 說明目前助理強度。」，'
                     '文件編號請依此對話的文件清單填寫。評測結果適用於各自的題組。')
        return '\n'.join(lines), {'plan': plan}
    if (not isinstance(report, dict) or set(report) != {'sources', 'scope', 'measured', 'total', *_COUNTS}
            or not isinstance(report['scope'], str) or report['scope'] not in _SCOPES
            or not _valid_subject(report['measured']) or (report['measured'] is not None and report['scope'] != LOCAL_TRACE_MODE)
            or type(report['total']) is not int or report['total'] < 1
            or any(type(report[key]) is not int or report[key] < 0 for key in _COUNTS)
            or sum(report[key] for key in _COUNTS[:-1]) != report['total']
            or report['errors'] > report['total'] - report['not_collected']):
        raise ValueError(_INVALID)
    _check_sources(report['sources'], ids)
    lines.append(f'已核對評測報告 [D{ids[0]}] 和原案例集 [D{ids[1]}]。範圍為{_SCOPES[report["scope"]]}。')
    measured = report['measured']
    if measured:
        lines.append(f'報告所記錄的模型為 {measured["label"]}。')
    if measured and measured['selection'] is not None and measured == selected:
        lines.append('報告記錄的模型選擇指紋與目前選用相符。此結果適用於當時的題組與助理流程。')
    else:
        lines.append('這份報告無法作為目前選用模型的量測結果。')
    lines.append(f'共選取 {report["total"]} 題。已核對評讀與作答指紋的題目中，通過 {report["pass"]} 題、未通過 {report["fail"]} 題。'
                 f'另有 {report["unbound"]} 題的評讀未綁定作答、{report["pending"]} 題尚待評讀、'
                 f'{report["not_collected"]} 題尚未收集，已收集題目中 {report["errors"]} 題記錄錯誤。')
    lines.append('這些是檔案所記的評讀結果。檔案核對可查一致性，無法獨立證實執行或評讀者身分。')
    return '\n'.join(lines), {'plan': plan}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict) or set(receipt) != {'plan'}:
        raise ValueError(_INVALID)
    answer, expected = evaluate(receipt['plan'])
    if answer != delivered or expected['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def validate_origin(db, sid, _user_id, plan, *, historical=True):
    report = plan['report']
    if report is None:
        return
    missing = False
    for source in report['sources']:
        row = _document(db, sid, source['id'])
        if row is None:
            missing = True
        elif _source(source['id'], row)[0] != source:
            raise ValueError(SOURCE_CHANGED)
    # Detaching a document removes the full copy. Preserve the earlier answer and its receipt.
    if missing:
        if not historical:
            raise ValueError(SOURCE_CHANGED)
    elif historical and capture(db, sid, plan['request'], plan['selected']) != plan:
        raise ValueError(_INVALID)
