"""Compare pinned imported versions and correct one side of a saved comparison."""
import re
import unicodedata

from . import document_diff, document_line_copy, local_answer_receipts


MODE = 'local_document_comparison'
FIELD = 'document_comparison'
SCHEMA = 'document_chat_comparison_v1'
PAGED_SCHEMA = 'document_chat_comparison_v2'
REVISED_SCHEMA = 'document_chat_comparison_revision_v1'
_REQUEST = re.compile(r'(?:請\s*)?比較\s*D([1-9][0-9]{0,11})\s*(?:和|與|跟)\s*D([1-9][0-9]{0,11})\s*'
                      r'的逐行差異(?:\s*[,，]\s*第\s*([1-9][0-9]{0,2})\s*頁)?[。.!！]?', re.I)
RANGED_SCHEMA = 'document_chat_comparison_ranges_v1'
_REFERENCE = r'\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}(?:-L[1-9][0-9]{0,11})?\]'
_RANGE_REQUEST = re.compile(rf'(?:請\s*)?比較[ \t]*(?P<old>{_REFERENCE})[ \t]*(?:和|與|跟)[ \t]*'
                            rf'(?P<new>{_REFERENCE})[ \t]*的逐行差異'
                            r'(?:[ \t]*[,，][ \t]*第[ \t]*(?P<page>[1-9][0-9]{0,2})[ \t]*頁)?[。.!！]?', re.I)
_NEXT_REQUEST = re.compile(r'(?:接續比較[ \t]*#(?P<answer_id>[1-9][0-9]{0,18})[ \t]*[,，][ \t]*)?'
                           r'(?:請\s*)?(?:看|查看)?\s*下一頁(?:的)?文件差異[。.!！]?')
_REVISION_REQUEST = re.compile(
    r'(?:請[ \t]*)?(?:更正|修正)(?:文件)?比較[ \t]*#(?P<answer_id>[1-9][0-9]{0,18})[ \t]*[,，:：][ \t]*'
    r'(?:只[ \t]*)?(?:(?:把|將)[ \t]*)?(?P<side>舊版|新版)[ \t]*(?:改用|改為|改成|換成|換用)'
    rf'[ \t]*(?:D(?P<document_id>[1-9][0-9]{{0,11}})|(?P<range>{_REFERENCE}))[。.!！]?', re.I)
_SIDES = ('old_document_id', 'new_document_id')
_SIDE_NAMES = dict(zip(_SIDES, ('舊版', '新版'), strict=True))
_TYPES = {'insert': '新增', 'delete': '刪除', 'replace': '替換'}


def parse(question):
    if not isinstance(question, str):
        return None
    match = _REQUEST.fullmatch(unicodedata.normalize('NFKC', question.strip()))
    if match is None:
        return None
    return {'old_document_id': int(match[1]), 'new_document_id': int(match[2]),
            'offset': (int(match[3] or 1) - 1) * document_diff.PAGE_SIZE}


def _range(reference):
    item, = document_line_copy.parse('逐字讀取 ' + reference)
    return item.pop('document_id'), item


def parse_ranges(question):
    if not isinstance(question, str):
        return None
    match = _RANGE_REQUEST.fullmatch(unicodedata.normalize('NFKC', question.strip()))
    if not match:
        return None
    old, old_range = _range(match['old'])
    new, new_range = _range(match['new'])
    return ({'old_document_id': old, 'new_document_id': new,
             'offset': (int(match['page'] or 1) - 1) * document_diff.PAGE_SIZE},
            {'old': old_range, 'new': new_range})


def _next_match(question):
    if isinstance(question, str) and (match := _NEXT_REQUEST.fullmatch(unicodedata.normalize('NFKC', question.strip()))):
        if match['answer_id'] is None or int(match['answer_id']) < 2**63:
            return match
    return None


def parse_revision(question):
    if not isinstance(question, str):
        return None
    match = _REVISION_REQUEST.fullmatch(unicodedata.normalize('NFKC', question.strip()))
    if match and int(match['answer_id']) < 2**63:
        side = 'old_document_id' if match['side'] == '舊版' else 'new_document_id'
        revision = {'answer_id': int(match['answer_id']), 'side': side}
        if reference := match['range']:
            revision['document_id'], revision['range'] = _range(reference)
        else:
            revision['document_id'] = int(match['document_id'])
        return revision
    return None


def matches(question):
    return (parse(question) is not None or parse_ranges(question) is not None
            or _next_match(question) is not None or parse_revision(question) is not None)


def accepts(engine, question):
    from .engine import IIS_CHAT_INTERFACE
    from scripts.learning.runtime import web_lookup_allowed

    return getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and web_lookup_allowed() and matches(question)


def source_catalog(sources):
    catalog = [{'document_id': row['id'], 'name': row['name'], 'sha256': row['sha256'],
                'total_lines': len(row['content'].splitlines())} for row in sources]
    return {'catalog': catalog, 'excerpts': []}


def plan_for(question, args, sources, *, resume=None, revision=None, ranges=None):
    plan = {'schema': PAGED_SCHEMA, 'request': question, 'args': args, 'sources': sources,
            'documents': source_catalog(sources), 'resume': resume}
    if revision is not None:
        plan.update(schema=REVISED_SCHEMA, revision=revision)
    if ranges:
        plan.update(schema=RANGED_SCHEMA, ranges=ranges, revision=revision)
    return plan


def _load_source(db, sid, document_id):
    row = db.execute('''SELECT id,name,sha256,encoding,CASE WHEN length(content)<=? THEN content END AS content
                        FROM documents WHERE session_id=? AND id=?''',
                     (document_diff.MAX_CHARS, sid, document_id)).fetchone()
    if row is None:
        return None
    if row['content'] is None:
        raise ValueError('文件比較每份最多 200,000 字。請匯入範圍較小的副本。')
    return dict(row)


def capture(db, sid, question, *, before):
    if match := _next_match(question):
        return capture_next(db, sid, question, before, answer_id=int(match['answer_id']) if match['answer_id'] else None)
    if revision := parse_revision(question):
        base = _read_saved_comparison(db, sid, before, revision['answer_id'])
        replacement = None
        if _revisable(base):
            prior = base[1]
            side, document_id = revision['side'], revision['document_id']
            retained = next(key for key in _SIDES if key != side)
            if document_id != prior['args'][retained]:
                if 'range' in revision and document_id == prior['args'][side]:
                    replacement = next(row for row in prior['sources'] if row['id'] == document_id)
                else:
                    replacement = _load_source(db, sid, document_id)
        return _revision_plan(question, revision, base, replacement)
    scoped = parse_ranges(question)
    args, ranges = scoped if scoped else (parse(question), None)
    document_diff.validate(args)
    sources = []
    for side in _SIDES:
        if source := _load_source(db, sid, args[side]):
            sources.append(source)
    return plan_for(question, args, sources, ranges=ranges)


def _revisable(base):
    return base is not None and len(base[1]['sources']) == 2


def _revision_plan(question, revision, base, replacement):
    if not _revisable(base):
        return plan_for(question, None, [], revision={**revision, 'status': 'missing_comparison'})
    _, original, _ = base
    side = revision['side']
    document_id = revision['document_id']
    retained_side = next(key for key in _SIDES if key != side)
    retained_id = original['args'][retained_side]
    if document_id == retained_id:
        return plan_for(question, None, [], revision={**revision, 'status': 'same_document'})
    retained = next(source for source in original['sources'] if source['id'] == retained_id)
    args = {**original['args'], side: document_id, 'offset': 0}
    ranges = dict(original.get('ranges', {}))
    key = 'old' if side == _SIDES[0] else 'new'
    if span := revision.get('range'):
        ranges[key] = span
    else:
        ranges.pop(key, None)
    if replacement is None:
        return plan_for(question, args, [retained], ranges=ranges, revision={**revision, 'status': 'missing_document'})
    snapshots = {retained_side: retained, side: replacement}
    if 'range' in revision and document_id == original['args'][side]:
        pinned = next(source for source in original['sources'] if source['id'] == document_id)
        if replacement != pinned:
            raise ValueError('同一文件的改圈範圍須沿用原比較的副本。')
    return plan_for(question, args, [snapshots[key] for key in _SIDES],
                    ranges=ranges, revision={**revision, 'status': 'ready'})


def capture_next(db, sid, question, before, *, answer_id=None):
    missing = plan_for(question, None, [], resume={'answer_id': None, 'status': 'missing'})
    saved = _read_saved_comparison(db, sid, before, answer_id)
    if saved is None:
        return missing
    answer_id, original, result = saved
    if result is None and (original.get('resume') or {}).get('status') != 'end':
        return missing
    if result is None or result['next_offset'] is None:
        return plan_for(question, None, [], resume={'answer_id': answer_id, 'status': 'end'})
    return plan_for(question, {**original['args'], 'offset': result['next_offset']}, original['sources'],
                    resume={'answer_id': answer_id, 'status': 'next'}, ranges=original.get('ranges'))


def saved_sources(db, sid, before, answer_id):
    saved = _read_saved_comparison(db, sid, before, answer_id)
    return saved[1]['sources'] if saved is not None and saved[2] is not None else []


def _read_saved_comparison(db, sid, before, answer_id):
    low, high = (0, before - 1) if answer_id is None else (answer_id, min(answer_id, before - 1))
    row = db.execute('''SELECT m.id,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END AS payload
                         FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
                         WHERE m.session_id=? AND m.role='assistant' AND m.id BETWEEN ? AND ?
                         ORDER BY m.id DESC LIMIT 1''', (local_answer_receipts.MAX_JSON_BYTES, sid, low, high)).fetchone()
    if row is None or row[1] is None:
        return None
    answer_id, payload = row
    previous = local_answer_receipts.load_context(payload)
    if not isinstance(previous, dict) or previous.get('response_mode') != MODE:
        return None

    def verify(receipt, delivered, prior_question):
        receipt, result = _validate(receipt, delivered, prior_question)
        return {**receipt, 'result': result}

    checked = local_answer_receipts.checked_row(db, answer_id, previous, MODE, FIELD, verify, 'literal')
    return answer_id, checked['plan'], checked['result']


def output(plan, cancel=None):
    return render(plan, comparison_result(plan, cancel))


def _unavailable_ranges(plan):
    if not plan.get('ranges') or len(plan['sources']) != 2:
        return []
    counts = dict(zip(('old', 'new'), (len(row['content'].splitlines()) for row in plan['sources']), strict=True))
    return [side for side, span in plan['ranges'].items()
            if not 1 <= span['start_line'] <= span['end_line'] <= counts[side]]


def comparison_result(plan, cancel=None):
    if len(plan['sources']) == 2 and not _unavailable_ranges(plan):
        return document_diff.compare(plan['sources'], plan['args'], cancel, ranges=plan.get('ranges'))
    return None


def _range_label(args, ranges, side):
    did = args[side + '_document_id']
    if span := ranges.get(side):
        return f'D{did} 第 {span["start_line"]} 至 {span["end_line"]} 行'
    return f'D{did} 全文'


def render(plan, result):
    args, sources = plan['args'], plan['sources']
    resume = plan.get('resume')
    revision = plan.get('revision')
    if revision and revision['status'] == 'missing_comparison':
        return '在同一對話找不到這則可更正的文件比較。請核對比較回答編號。'
    if revision and revision['status'] == 'same_document':
        return f'更正後兩側會是同一份 D{revision["document_id"]}。請選另一份文件。'
    if resume and resume['status'] == 'missing':
        if (match := _next_match(plan['request'])) and match['answer_id']:
            return '指定的比較回答無法在目前對話接續。請核對原回答編號。'
        return '上一則回答沒有可接續的文件比較。請先指定要比較的兩份文件。'
    if resume and resume['status'] == 'end':
        return '已到這次文件比較的最後一頁。'
    if result is None:
        if missing := _unavailable_ranges(plan):
            requested = '、'.join(_range_label(args, plan['ranges'], side) for side in missing)
            retained = '、'.join(_range_label(args, plan['ranges'], side) for side in ('old', 'new') if side not in missing)
            prompt = f'指定的 {requested} 無法查讀。請核對起訖行號，或提供含有該段的文件。'
            return prompt + (f' 已保留另一側 {retained}。' if retained else '')
        present = {source['id'] for source in sources}
        absent = '、'.join(f'D{args[side]}' for side in _SIDES if args[side] not in present)
        return f'在目前對話找不到 {absent}。請從文件清單核對要比較的兩份副本。'
    older, newer = result['old_source'], result['new_source']
    lines = [f'舊 D{older["document_id"]} {older["name"]} · {older["sha256"][:12]}',
             f'新 D{newer["document_id"]} {newer["name"]} · {newer["sha256"][:12]}',
             f'{result["total_changes"]} 個變更區塊，涉及舊檔 {result["changed_line_counts"]["old"]} 行、新檔 {result["changed_line_counts"]["new"]} 行。']
    if resume:
        lines.insert(0, f'沿用比較回答 #{resume["answer_id"]} 的文件版本。')
    if revision:
        lines.insert(0, f'比較回答 #{revision["answer_id"]} 的{_SIDE_NAMES[revision["side"]]}已改用 '
                        f'D{revision["document_id"]}。從第 1 頁重新比對。')
    if ranges := plan.get('ranges'):
        lines.insert(-1, '比較範圍 · 舊 ' + _range_label(args, ranges, 'old') + ' · 新 ' +
                     _range_label(args, ranges, 'new'))
    if result['line_text_equal']:
        wording = ('解碼後文字相同。' if result['decoded_text_equal'] else '各行文字相同，換行符號或結尾換行有差異。')
        lines.append(wording)
    if result['byte_hash_equal'] is None and not ranges:
        lines.append('比較範圍為匯入的抽取文字。')
    page = args['offset'] // document_diff.PAGE_SIZE + 1
    if result['changes']:
        lines.append(f'第 {page} 頁')
        excerpts = {(row['comparison_change_id'], row['comparison_side']): row['text'] for row in result['excerpts']}
        for change in result['changes']:
            index = change['change_id']
            lines.append(f'\n區塊 {index} · {_TYPES[change["type"]]}')
            for side, label in (('old', '舊'), ('new', '新')):
                if span := change[side + '_range']:
                    lines.append(f'{label} D{args[side + "_document_id"]} 第 {span["start_line"]} 至 {span["end_line"]} 行')
                    if text := excerpts.get((index, side)):
                        lines.append(text)
                    if change[side + '_text_status'] != 'provided':
                        lines.append('此區塊還有原文未顯示，可用文件行號逐字查閱。')
        if result['next_offset'] is not None:
            if plan['schema'] == SCHEMA:
                lines.append(f'\n查看下一頁時輸入「比較 D{older["document_id"]} 和 D{newer["document_id"]} 的逐行差異，第 {page + 1} 頁。」')
            else:
                lines.append(f'\n第 {page + 1} 頁：輸入「下一頁文件差異。」接續此比較。')
    elif args['offset']:
        lines.append(f'第 {page} 頁沒有變更區塊。')
    return '\n'.join(lines)


def validate(receipt, delivered, question):
    return _validate(receipt, delivered, question)[0]


def _validate(receipt, delivered, question):
    error = '文件比較的原始副本、指定順序或保存結果不符。'
    if not isinstance(receipt, dict) or set(receipt) != {'plan'} or not isinstance(plan := receipt['plan'], dict):
        raise ValueError(error)
    versions = {SCHEMA: set(), PAGED_SCHEMA: {'resume'}, REVISED_SCHEMA: {'resume', 'revision'},
                RANGED_SCHEMA: {'resume', 'revision', 'ranges'}}
    if (not isinstance(schema := plan.get('schema'), str) or schema not in versions
            or set(plan) != {'schema', 'request', 'args', 'sources', 'documents'} | versions[schema]
            or plan['request'] != question
            or not isinstance(sources := plan['sources'], list) or len(sources) > 2):
        raise ValueError(error)
    args, resume = plan['args'], plan.get('resume')
    ranges = plan.get('ranges', {})
    if schema == RANGED_SCHEMA and (not isinstance(ranges, dict) or not ranges or set(ranges) - {'old', 'new'}
            or any(not isinstance(span, dict) or set(span) != {'start_line', 'end_line'}
                   or any(type(value) is not int or not 0 < value < 10**12 for value in span.values())
                   for span in ranges.values())):
        raise ValueError(error)
    if (revision := plan.get('revision')) is not None:
        requested = parse_revision(question)
        if (schema not in (REVISED_SCHEMA, RANGED_SCHEMA) or resume is not None or requested is None or not isinstance(revision, dict)
                or set(revision) != set(requested) | {'status'}
                or any(type(revision[key]) is not type(value) or revision[key] != value
                       for key, value in requested.items())):
            raise ValueError(error)
        status = revision['status']
        if status in ('missing_comparison', 'same_document'):
            if args is not None or sources or plan['documents'] != source_catalog(sources) or delivered != render(plan, None):
                raise ValueError(error)
            return receipt, None
        if status not in ('missing_document', 'ready'):
            raise ValueError(error)
        document_diff.validate(args)
        if (args[revision['side']] != revision['document_id'] or args['offset'] != 0
                or len(sources) != (2 if status == 'ready' else 1)):
            raise ValueError(error)
    elif resume is None:
        scoped = parse_ranges(question) if schema == RANGED_SCHEMA else None
        expected = scoped if scoped else (parse(question), {})
        if args is None or (args, ranges) != expected or (schema == REVISED_SCHEMA):
            raise ValueError(error)
    else:
        if (not (match := _next_match(question)) or not isinstance(resume, dict) or set(resume) != {'answer_id', 'status'}
                or resume['status'] not in ('missing', 'end', 'next')):
            raise ValueError(error)
        answer_id = resume['answer_id']
        valid_id = answer_id is None if resume['status'] == 'missing' else type(answer_id) is int and answer_id > 0
        if not valid_id or (match['answer_id'] and answer_id is not None and int(match['answer_id']) != answer_id):
            raise ValueError(error)
        if resume['status'] != 'next':
            if args is not None or sources or plan['documents'] != source_catalog(sources) or delivered != render(plan, None):
                raise ValueError(error)
            return receipt, None
        if len(sources) != 2:
            raise ValueError(error)
    document_diff.validate(args)
    for row in sources:
        if (not isinstance(row, dict) or set(row) != {'id', 'name', 'sha256', 'encoding', 'content'}
                or type(row['id']) is not int or any(not isinstance(row[key], str) for key in ('name', 'sha256', 'encoding', 'content'))
                or not re.fullmatch('[0-9a-f]{64}', row['sha256']) or len(row['content']) > document_diff.MAX_CHARS):
            raise ValueError(error)
    ids = [row['id'] for row in sources]
    if revision and revision['status'] == 'missing_document' and revision['document_id'] in ids:
        raise ValueError(error)
    if ids != [args[side] for side in _SIDES if args[side] in ids] or plan['documents'] != source_catalog(sources):
        raise ValueError(error)
    result = comparison_result(plan)
    if delivered != render(plan, result):
        raise ValueError(error)
    return receipt, result


def validate_origin(db, sid, user_message_id, plan):
    if plan.get('revision') is not None:
        revision = parse_revision(plan['request'])
        if revision is None:
            raise ValueError('文件比較的更正指示與保存紀錄不符。')
        base = _read_saved_comparison(db, sid, user_message_id, revision['answer_id'])
        # Historical replay uses the stored replacement snapshot. Submission and
        # completion both check that snapshot against the current import.
        replacement = next((row for row in plan['sources'] if row['id'] == revision['document_id']), None)
        if _revision_plan(plan['request'], revision, base, replacement) != plan:
            raise ValueError('文件比較的更正來源與保存紀錄不符。')
    if plan.get('resume') is not None and capture(db, sid, plan['request'], before=user_message_id) != plan:
        raise ValueError('文件比較的接續來源與保存紀錄不符。')
