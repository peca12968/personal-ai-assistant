"""Compare the verified first parent and commit of an earlier GitHub file lookup."""
import re
import time
import unicodedata

from . import document_diff, github_change, github_source, local_answer_receipts, web_tool_continue, web_tool_task


MODE = 'public_github_change_diff'
FIELD = 'github_public_change_diff'
_REQUEST = re.compile(
    r'(?:(?:那|這)筆 *GitHub *提交(?:到底)?改了什麼|'
    r'(?:請 *)?(?:比較|列出) *GitHub *變更 *#(?P<id>[1-9][0-9]{0,18}))'
    r'(?: *, *第 *(?P<page>[1-9][0-9]{0,2}) *頁)?[。?!]?', re.I,
)
_INVALID = 'GitHub 差異與當時保存的變更來源不符。'
_NORMAL_MODES = ('100644', '100755')
_MAX_BYTES = 256 * 1024


def request(question):
    if not isinstance(question, str) or len(question) > 160:
        return None
    match = _REQUEST.fullmatch(unicodedata.normalize('NFKC', question).strip())
    if match is None:
        return None
    answer_id = int(match['id']) if match['id'] else None
    if answer_id is not None and answer_id >= 2**63:
        return None
    return answer_id, int(match['page'] or 1)


def resolve(db, sid, question, *, before):
    answer_id, _ = request(question)
    row = db.execute('''SELECT m.id,m.role,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND (? IS NULL OR m.id<?) AND (? IS NULL OR m.id=?) ORDER BY m.id DESC LIMIT 1''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, before, before, answer_id, answer_id)).fetchone()
    if row is None or row[1] != 'assistant' or row[2] is None:
        return None
    context = local_answer_receipts.load_context(row[2])
    if not isinstance(context, dict):
        return None
    if context.get('response_mode') == github_change.MODE:
        receipt = local_answer_receipts.checked_row(db, row[0], context, github_change.MODE, github_change.FIELD,
                                                   github_change.validate)
        original = receipt['plan']
    elif context.get('response_mode') == web_tool_continue.MODE:
        original = web_tool_continue.saved_result(db, row[0], context)['plan']['evidence']
    else:
        original = web_tool_task.saved_lookup(db, row[0], context, github_change.request)
    if original is None:
        return None
    checked = original['observations']
    if not checked or checked[-1]['entry'] == checked[-1]['parent_entry']:
        return None
    match = checked[-1]
    _, selection = github_change.request(original['request'])
    return {'answer_id': row[0], 'path': selection['path'],
            'old_commit': match['parent'], 'new_commit': original['listing']['commits'][len(checked) - 1]['commit'],
            'entries': [match['parent_entry'], match['entry']]}


def capture(question, origin, cancel):
    texts = []
    if origin is not None:
        deadline = time.monotonic() + 12
        verified = {}
        for entry in origin['entries']:
            text = None
            if entry is not None and entry[0] in _NORMAL_MODES:
                blob = entry[1]
                if blob not in verified:
                    verified[blob] = github_source.read_blob(blob, cancel, deadline, max_size=_MAX_BYTES)
                text = verified[blob]
            texts.append(text)
    return {'request': question, 'origin': origin, 'texts': texts}


def _validated_lines(text, entry):
    if not isinstance(text, str):
        raise ValueError(_INVALID)
    if len(text) > document_diff.MAX_CHARS:
        raise ValueError('GitHub 逐行比較每份最多 200,000 字。')
    try:
        raw = text.encode('utf-8')
    except UnicodeEncodeError:
        raise ValueError(_INVALID) from None
    if len(raw) > _MAX_BYTES or '\0' in text or github_source.blob_digest(raw) != entry[1]:
        raise ValueError(_INVALID)
    lines = github_source.file_lines(text)
    if len(lines) > document_diff.MAX_LINES:
        raise ValueError('GitHub 逐行比較每份最多 2,000 行。')
    return lines


def evaluate(plan, cancel=None):
    parsed = (request(plan['request']) if isinstance(plan, dict)
              and set(plan) == {'request', 'origin', 'texts'} else None)
    if parsed is None:
        raise ValueError(_INVALID)
    origin, texts = plan['origin'], plan['texts']
    if origin is None:
        if texts != []:
            raise ValueError(_INVALID)
        output = ('指定的回答沒有可核對的 GitHub 檔案變更。' if parsed[0] else
                  '上一則回答沒有可接續的 GitHub 檔案變更。請輸入比較 GitHub 變更並指定回答編號。')
    else:
        output = _compare(origin, texts, parsed, cancel)
    return output, {'plan': plan, 'output': output}


def _compare(origin, texts, parsed, cancel):
    answer_id, page = parsed
    if (not isinstance(origin, dict) or set(origin) != {'answer_id', 'path', 'old_commit', 'new_commit', 'entries'}
            or type(origin['answer_id']) is not int or not 1 <= origin['answer_id'] < 2**63
            or (answer_id is not None and answer_id != origin['answer_id'])
            or not isinstance(texts, list) or len(texts) != 2
            or not isinstance(entries := origin['entries'], list) or len(entries) != 2
            or not all(github_change.valid_identity(entry) for entry in entries) or entries[0] == entries[1]):
        raise ValueError(_INVALID)
    path, old, new = origin['path'], origin['old_commit'], origin['new_commit']
    if (not isinstance(path, str) or not github_change.valid_sha(new)
            or old is None and entries[0] is not None
            or old is not None and (not github_change.valid_sha(old) or old == new)):
        raise ValueError(_INVALID)
    rows = []
    for entry, text in zip(entries, texts, strict=True):
        if entry is not None and entry[0] in _NORMAL_MODES:
            rows.append(_validated_lines(text, entry))
        elif text is None:
            rows.append([])
        else:
            raise ValueError(_INVALID)
    report = [f'GitHub 檔案差異 · {path} · 來源回答 #{origin["answer_id"]}',
              '舊版 · 第一父版本', old or '初始提交，沒有父版本', '新版 · 變更提交', new]
    if any(entry is not None and entry[0] not in _NORMAL_MODES for entry in entries):
        return '\n'.join([*report, '此路徑含非一般檔案。請在 GitHub 查看這筆變更。'])
    if entries[0] is None:
        report.append('路徑變更 · 新增')
    elif entries[1] is None:
        report.append('路徑變更 · 刪除')
    elif entries[0][0] != entries[1][0]:
        report.append(f'檔案模式 · {entries[0][0]} → {entries[1][0]}')
    document_diff.check_cancel(cancel)
    changes = document_diff.changed_blocks(*rows)
    document_diff.check_cancel(cancel)
    if not changes:
        return '\n'.join([*report, '兩側無逐行內容差異。'])
    offset = (page - 1) * document_diff.PAGE_SIZE
    report.append(f'共 {len(changes)} 個變更區塊 · 第 {page} 頁')
    if offset >= len(changes):
        return '\n'.join([*report, '這一頁沒有變更區塊。'])
    for number, (kind, start, end, new_start, new_end) in enumerate(
        changes[offset:offset + document_diff.PAGE_SIZE], offset + 1
    ):
        report.append(f'\n區塊 {number} · {document_diff.CHANGE_LABELS[kind]}')
        for label, lines, lo, hi in (('舊版', rows[0], start, end), ('新版', rows[1], new_start, new_end)):
            if lo < hi:
                span = str(hi) if hi == lo + 1 else f'{lo + 1}–{hi}'
                report.append(f'{label}第 {span} 行')
                excerpt, complete = document_diff.exact_excerpt(lines, lo, hi, standalone_cr=False)
                report.extend(excerpt)
                if not complete:
                    report.append('這個區塊還有原文未顯示，可用提交編號與行號查閱。')
    if offset + document_diff.PAGE_SIZE < len(changes):
        report.append(f'\n下一頁請輸入「比較 GitHub 變更 #{origin["answer_id"]}，第 {page + 1} 頁。」')
    return '\n'.join(report)


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def validate_origin(db, sid, user_message_id, plan):
    if resolve(db, sid, plan['request'], before=user_message_id) != plan['origin']:
        raise ValueError(_INVALID)


def saved_commits(db, mid, context):
    try:
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate,
                                                   validate_origin=validate_origin)
    except ValueError:
        return None
    origin = receipt['plan']['origin']
    return [commit for commit in (origin['old_commit'], origin['new_commit']) if commit] if origin else None
