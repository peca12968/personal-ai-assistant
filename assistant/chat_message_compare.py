"""Compare two explicitly identified messages without invoking a model."""
import re
import unicodedata

from . import document_diff, historical_handoff_compare, historical_handoff_selection, local_answer_receipts, previous_reply


MODE = 'local_chat_message_comparison'
FIELD = 'chat_message_comparison'
SCHEMA = 'chat_message_comparison_v1'
PAGED_SCHEMA = 'chat_message_comparison_v2'
HISTORICAL_SCHEMAS = historical_handoff_compare.SCHEMAS
_PAIR = r'訊息[ \t]*#(?P<old>[1-9][0-9]{0,18})[ \t]*[和與及、][ \t]*(?:訊息[ \t]*)?#(?P<new>[1-9][0-9]{0,18})'
_PAGE = r'(?:[ \t]*,[ \t]*第[ \t]*(?P<page>[1-9][0-9]{0,2})[ \t]*頁)?[。.!]?'
_DIRECT = re.compile(rf'(?:請[ \t]*)?比較[ \t]*{_PAIR}[ \t]*的逐行差異{_PAGE}')
_COMPOSER = re.compile(rf'(?:請[ \t]*)?只(?:根據|依據|用|參考)[ \t]*{_PAIR}[ \t]*,[ \t]*'
                       rf'(?:請[ \t]*)?(?:(?:列出|比較)[ \t]*逐行差異|逐行比較){_PAGE}')
_NEXT = re.compile(r'(?:(?P<named>接續訊息比較[ \t]*#(?P<id>[1-9][0-9]{0,18}))[ \t]*,[ \t]*)?'
                   r'(?:請[ \t]*)?(?:看|查看)?[ \t]*下一頁(?P<topic>訊息差異)?[。.!]?')
_SOURCE_ERROR = '訊息比較與當時保存的來源不符。'


def parse(question):
    if not isinstance(question, str) or len(question) > 200:
        return None
    normalized = unicodedata.normalize('NFKC', question).strip()
    match = _DIRECT.fullmatch(normalized) or _COMPOSER.fullmatch(normalized)
    if match is None:
        return None
    return int(match['old']), int(match['new']), int(match['page'] or 1)


def _next_match(question):
    if not isinstance(question, str) or len(question) > 200:
        return None
    match = _NEXT.fullmatch(unicodedata.normalize('NFKC', question).strip())
    if match is not None and (match['topic'] or match['named']) and (
        match['id'] is None or int(match['id']) < 2**63
    ):
        return match
    return None


def matches(question, *, store=None, sid=None, before=2**63 - 1):
    return (parse(question) is not None or _next_match(question) is not None
            or historical_handoff_compare.request(question) is not None
            or historical_handoff_selection.matches(question, store=store, sid=sid, before=before))


def _sources(db, sid, before, selected):
    return [previous_reply.capture_by_id(db, sid, before, mid) for mid in selected[:2]]


def capture(db, sid, user_message_id, question):
    if historical_handoff_compare.request(question) is not None:
        return historical_handoff_compare.capture(db, sid, user_message_id, question, _read_previous,
                                                   previous_reply.MAX_SOURCE_BYTES)
    if historical_handoff_selection.request(question) is not None:
        return historical_handoff_selection.capture(db, sid, user_message_id, question)
    plan = {'schema': PAGED_SCHEMA, 'request': question, 'sources': [], 'resume': None}
    if selected := parse(question):
        plan['sources'] = _sources(db, sid, user_message_id, selected)
        return plan
    match = _next_match(question)
    answer_id = int(match['id']) if match['id'] else None
    previous = _read_previous(db, sid, user_message_id, answer_id)
    if previous is not None:
        origin, prior = previous
        if selected := _selection(prior):
            alignment = _alignment(selected, prior['sources'])
            if not isinstance(alignment, str):
                old, new, page = selected
                last = page * document_diff.PAGE_SIZE >= len(alignment[1])
                next_page = page if (prior.get('resume') or {}).get('status') == 'end' else min(page + 1, 999)
                plan.update(sources=prior['sources'], resume={'answer_id': origin, 'selection': [old, new, next_page],
                                                             'status': 'end' if last else 'next'})
                return plan
    plan['resume'] = {'answer_id': None, 'selection': None, 'status': 'missing'}
    return plan


def _selection(plan):
    return plan['resume']['selection'] if plan.get('resume') else parse(plan['request'])


def _read_previous(db, sid, before, answer_id):
    row = db.execute('''SELECT m.id,m.role,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id<? AND (? IS NULL OR m.id=?) ORDER BY m.id DESC LIMIT 1''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, before, answer_id, answer_id)).fetchone()
    if row is None or row[1] != 'assistant' or row[2] is None:
        return None
    context = local_answer_receipts.load_context(row[2])
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        return None
    receipt = local_answer_receipts.checked_row(db, row[0], context, MODE, FIELD, validate,
                                                validate_origin=_validate_sources)
    return row[0], receipt['plan']


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        from .engine import EngineError
        raise EngineError('已停止訊息比較。', 'cancelled')


def _alignment(selected, sources, cancel=None):
    old, new, _ = selected
    if old == new:
        return '請選擇兩則不同的訊息。'
    for mid, source in zip((old, new), sources, strict=True):
        if source is None:
            return f'在目前對話找不到訊息 #{mid}。請重新選取。'
    texts = [source['content'] for source in sources]
    if any(text is None or len(text) > document_diff.MAX_CHARS for text in texts):
        return '逐行比較的每則訊息最多 256 KiB、200,000 字及 2,000 行。'
    rows = [previous_reply.message_lines(text) for text in texts]
    if max(map(len, rows)) > document_diff.MAX_LINES:
        return '逐行比較的每則訊息最多 256 KiB、200,000 字及 2,000 行。'
    check_cancel(cancel)
    changes = document_diff.changed_blocks(*rows)
    check_cancel(cancel)
    return rows, changes


def output(plan, cancel=None):
    if plan['schema'] in historical_handoff_selection.SCHEMAS:
        check_cancel(cancel)
        return plan['answer']
    if plan['schema'] in HISTORICAL_SCHEMAS:
        check_cancel(cancel)
        return historical_handoff_compare.output(plan)
    resume = plan.get('resume')
    selected = _selection(plan)
    if selected is None:
        if _next_match(plan['request'])['id']:
            return '指定的訊息比較無法在目前對話接續。請核對比較回答編號。'
        return '上一則回答沒有可接續的訊息比較。請先比較兩則訊息。'
    old, new, page = selected
    alignment = _alignment(selected, plan['sources'], cancel)
    if isinstance(alignment, str):
        if resume is not None:
            raise ValueError(_SOURCE_ERROR)
        return alignment
    rows, changes = alignment
    offset = (page - 1) * document_diff.PAGE_SIZE
    if resume and resume['status'] == 'end':
        if offset < len(changes):
            raise ValueError(_SOURCE_ERROR)
        return '已到這次訊息比較的最後一頁。'
    if resume and offset >= len(changes):
        raise ValueError(_SOURCE_ERROR)
    headings = [f'舊訊息 #{old}', f'新訊息 #{new}']
    if resume:
        headings.insert(0, f'沿用比較回答 #{resume["answer_id"]} 的訊息。')
    if not changes:
        return '\n'.join([*headings, '兩則訊息逐字相同，包含換行。'])
    headings.append(f'{len(changes)} 個變更區塊。')
    window = changes[offset:offset + document_diff.PAGE_SIZE]
    if not window:
        return '\n'.join([*headings, f'第 {page} 頁沒有變更區塊。'])
    headings.append(f'第 {page} 頁')
    for number, (kind, start, end, new_start, new_end) in enumerate(window, offset + 1):
        headings.append(f'\n區塊 {number} · {document_diff.CHANGE_LABELS[kind]}')
        spans = ((old, '舊', rows[0], start, end), (new, '新', rows[1], new_start, new_end))
        for mid, title, lines, lo, hi in spans:
            if lo < hi:
                span = str(hi) if hi == lo + 1 else f'{lo + 1}–{hi}'
                headings.append(f'{title}訊息 #{mid} 第 {span} 行')
                excerpt, complete = document_diff.exact_excerpt(lines, lo, hi)
                headings.extend(excerpt)
                if not complete:
                    headings.append('這個區塊還有原文未顯示，可用訊息編號及行號逐字重貼。')
    if offset + len(window) < len(changes):
        if plan['schema'] == SCHEMA:
            headings.append(f'\n下一頁請輸入「比較訊息 #{old} 和 #{new} 的逐行差異，第 {page + 1} 頁。」')
        else:
            headings.append(f'\n第 {page + 1} 頁請輸入「下一頁訊息差異。」')
    return '\n'.join(headings)


def validate(receipt, delivered, question):
    if isinstance(receipt, dict) and receipt.keys() == {'plan'} and isinstance(plan := receipt['plan'], dict):
        if plan.get('schema') in HISTORICAL_SCHEMAS:
            historical_handoff_compare.validate(plan, delivered, question)
            return receipt
        if plan.get('schema') in historical_handoff_selection.SCHEMAS:
            historical_handoff_selection.validate(plan, delivered, question)
            return receipt
    fields = {SCHEMA: {'schema', 'request', 'sources'}, PAGED_SCHEMA: {'schema', 'request', 'sources', 'resume'}}
    if (not isinstance(receipt, dict) or set(receipt) != {'plan'} or not isinstance(plan := receipt['plan'], dict)
            or not isinstance(schema := plan.get('schema'), str) or fields.get(schema) != plan.keys()
            or plan['request'] != question or not isinstance(sources := plan['sources'], list)):
        raise ValueError(_SOURCE_ERROR)
    resume = plan.get('resume')
    if resume is None:
        if parse(question) is None:
            raise ValueError(_SOURCE_ERROR)
    else:
        _validate_resume(resume, sources, question)
    selected = _selection(plan)
    if len(sources) != (2 if selected else 0):
        raise ValueError(_SOURCE_ERROR)
    for mid, source in zip(selected[:2] if selected else (), sources, strict=True):
        if source is not None and (not isinstance(source, dict) or set(source) != {'message_id', 'content'}
                or type(source['message_id']) is not int or source['message_id'] != mid
                or (source['content'] is not None and (not isinstance(source['content'], str)
                    or len(source['content'].encode('utf-8')) > previous_reply.MAX_SOURCE_BYTES))):
            raise ValueError(_SOURCE_ERROR)
    if output(plan) != delivered:
        raise ValueError('訊息比較的保存結果不符。')
    return receipt


def _validate_resume(resume, sources, question):
    match = _next_match(question)
    if (not match or not isinstance(resume, dict) or set(resume) != {'answer_id', 'selection', 'status'}
            or resume['status'] not in ('missing', 'next', 'end')):
        raise ValueError(_SOURCE_ERROR)
    anchor, selected = resume['answer_id'], resume['selection']
    if resume['status'] == 'missing':
        if anchor is not None or selected is not None or sources:
            raise ValueError(_SOURCE_ERROR)
        return
    if (type(anchor) is not int or not 1 <= anchor < 2**63 or (match['id'] and int(match['id']) != anchor)
            or not isinstance(selected, list) or len(selected) != 3
            or any(type(mid) is not int or not 1 <= mid < 2**63 for mid in selected[:2])
            or type(selected[2]) is not int or not 1 <= selected[2] <= 999):
        raise ValueError(_SOURCE_ERROR)


def _validate_sources(db, sid, user_message_id, plan):
    if plan['schema'] in HISTORICAL_SCHEMAS:
        historical_handoff_compare.validate_sources(db, sid, user_message_id, plan, previous_reply.MAX_SOURCE_BYTES)
        return
    if (selected := _selection(plan)) is not None and _sources(db, sid, user_message_id, selected) != plan['sources']:
        raise ValueError(_SOURCE_ERROR)


def validate_origin(db, sid, user_message_id, plan):
    if plan['schema'] == SCHEMA:
        _validate_sources(db, sid, user_message_id, plan)
    elif capture(db, sid, user_message_id, plan['request']) != plan:
        if plan['schema'] in historical_handoff_selection.SCHEMAS:
            raise ValueError(historical_handoff_selection.ERROR)
        if plan['schema'] in HISTORICAL_SCHEMAS:
            raise ValueError(historical_handoff_compare.SOURCE_ERROR)
        raise ValueError(_SOURCE_ERROR)
