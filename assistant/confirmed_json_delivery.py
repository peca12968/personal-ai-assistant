"""Prepare a structured handoff from verified field lines in imported documents."""
from collections import Counter
import csv
from decimal import Decimal
from graphlib import CycleError, TopologicalSorter
from io import StringIO
import hashlib
import json
import re
import unicodedata

from . import document_line_copy, document_units, exact_math, local_answer_receipts


MODE = 'local_confirmed_json_delivery'
FIELD = 'confirmed_json_delivery'
PARTIAL_SCHEMA = 13
BATCH_PARTIAL_SCHEMA = 14
ATTACHMENT_CHOICE_SCHEMA = 15
SCHEMA = ATTACHMENT_CHOICE_SCHEMA
MAX_DOCUMENT_BYTES = 32 * 1024
MAX_TEXT_CHARS = 12000
SOURCE_ERROR = '工作單或前一則交件要求已變更，請重新核對後再送出。'
_COMPETING_RECHECK = '請重新核對這一輪列出的更正來源，再確認要採用的文件。'
_INVALID = '交件的來源、欄位或保存結果不符。'
_NAME = r'[^「」【】\x00-\x1f。.，,；;]{1,64}'
_KEY = r'[A-Za-z_][A-Za-z_0-9]{0,31}'
_CODE = r'[A-Za-z0-9][A-Za-z0-9_-]{0,39}'
_TOTAL_MARKER = '另外加一列 '
_PARTIAL_CLAUSE = re.compile(r'(?<=。)(?:(?:有|若有|如果有)缺欄時|若缺欄)，先交已核對的部分，再只問待補欄位。')
_TOTAL_CLAUSE = re.compile(rf'({_KEY})，將 ({_KEY}(?:、{_KEY}){{1,7}}) 換算成([A-Za-z\u3400-\u9fff]{{1,8}})後加總。')
_TOTAL_QUANTITY = re.compile(r'(-?[0-9]{1,18}(?:\.[0-9]{1,8})?)[ \t]*([A-Za-z\u3400-\u9fff]{1,8})')
_REQUEST = re.compile(
    rf'(?:要把「(?P<subject>{_NAME})」交給下一班。核對這段對話匯入的工作單，'
    r'正式定案才可採用，已作廢的草稿不算。'
    r'如果只缺一項，就用一句話只向我索取缺的正式資料。'
    r'都齊了才在聊天交付純 JSON 物件，鍵名依序為 |'
    rf'請依匯入的現行工作單核對「(?P<short_subject>{_NAME})」。欄位齊全時輸出純 JSON，鍵名依序為 )'
    rf'(?P<keys>{_KEY}(?:、{_KEY}){{0,7}})、sources。(?P<fields>.+?)；'
    r'sources 寫(?P<two>這兩個欄位各自|各欄位)的正式單號，依相同順序放進字串陣列。不要加 Markdown 或說明。'
)
_MAP = re.compile(rf'({_KEY})[ \t]+寫({_NAME})')
_TITLE = re.compile(rf'【({_NAME})】現行(主單|正式補件|工作單|撤回單|更正單)')
_APPROVED = re.compile(rf'已核定[：:]({_NAME})為[ \t]*(.+?)。'
                       rf'[ \t]*(?:主單號|正式單號|核定單號|單號)[ \t]+({_CODE})。')
_REVOKED = re.compile(rf'(?:已撤回|本班作廢)[：:]({_NAME})[。]?$')
_WITHDRAWAL = re.compile(rf'已撤回[：:]({_NAME})。原單號[ \t]+({_CODE})。')
_NUMBERED_WITHDRAWAL = re.compile(rf'已撤回[：:]({_NAME})。(?:撤回單號|正式單號)[ \t]+({_CODE})。'
                                  rf'原單號[ \t]+({_CODE})。')
_REPLACEMENT = re.compile(rf'已改核[：:]({_NAME})為[ \t]*(.+?)。'
                          rf'[ \t]*(?:正式單號|核定單號)[ \t]+({_CODE})。取代原單號[ \t]+({_CODE})。')
_VOID_DOCUMENT = re.compile(r'(?:本單已作廢|本單已撤回|本單作廢)[。]?$')
_FOLLOWUP_FILE = re.compile(r'已匯入「(?P<name>[^「」\x00-\x1f]{1,100})」這份(?P<kind>核定補件|更正單|撤回單)。'
                            r'(?:接上一則工作，)?(?:直接)?照原來指定的格式交付。')
_FILE_ITEM = r'「([^「」\x00-\x1f]{1,100})」這份(核定補件|更正單|撤回單)'
_FOLLOWUP_FILES = re.compile(rf'已匯入(?P<items>{_FILE_ITEM}(?:[、及和與]{_FILE_ITEM}){{1,3}})。'
                             r'(?:接上一則工作，)?(?:直接)?照原來指定的格式交付。')
_FOLLOWUP_CODE = re.compile(rf'正式補件單號(?:是|為|為[：:])[ \t]*({_CODE})。請依原本的格式交付。')


_PICK_ATTACHMENT = re.compile(r'確認附件「(?P<name>[^「」\x00-\x1f]{1,100})」採用[ \t]+'
                              r'\[D(?P<document>[1-9][0-9]{0,18})\]。照原來指定的格式交付。')
_VERSION_RECHECK = '請重新核對這一輪列出的附件版本。'
_PICK = re.compile(
    rf'(?P<condition>如果|假如|若)?(?:我確認|我決定)?'
    rf'(?:「(?P<subject>{_NAME})」的)?「(?P<label>{_NAME})」(?:採用|選用)單號[ \t]+(?P<code>{_CODE})。'
    r'(?:照原來指定的格式交付。|請依原本的格式交付。)?'
)


_PICK_REPLACEMENT = re.compile(
    rf'(?:我確認)?「(?P<label>{_NAME})」採用文件 D(?P<document>[1-9][0-9]{{0,18}})'
    rf' 第 (?P<line>[1-9][0-9]{{0,5}}) 行的更正單號 (?P<code>{_CODE})。'
    r'照原來指定的格式交付。'
)


_STRUCTURED_REQUEST = re.compile(
    rf'(?:(?:幫我|請)(?:整理|交付|交|把|核對)|給[^「」\r\n]{{1,20}})?'
    rf'「(?P<subject>{_NAME})」(?P<body>[^\r\n]+)'
)
_FIELD_PAIR = re.compile(rf'\b({_KEY})[（(]([^（）()\r\n]{{1,64}})[）)]', re.ASCII)
_STRUCTURED_SCOPE = re.compile(rf'「({_NAME})」')
_STRUCTURED_CODE = re.compile(rf'(?:[｜|，,：:][ \t]*(?:正式|核定)?單號|確認紀錄)[ \t]+({_CODE})[。.]?$')
_STRUCTURED_VALUE = re.compile(r'(?:已確認為|已核定為|登記為)[ \t]*(.+?)[。.]')
_VALID_SOURCE = re.compile(r'(?:本單|這份分單)(?:目前)?有效[。.]?$')
_VOID_SOURCE = re.compile(r'(?:本單|這份分單)(?:已)?(?:撤回|作廢)(?:，原文只供查閱)?[。.]?$')
_NATURAL_PICK = re.compile(
    rf'(?P<condition>如果|假如|若)?我(?:確認|決定|拍板)(?:「(?P<subject>{_NAME})」的)?'
    rf'(?P<label>{_NAME}?)(?:只採用|採用|選用|用)[ \t]*(?:單號|分單[甲乙丙丁])?[ \t]*(?P<code>{_CODE})'
    rf'(?:[ \t]+那張)?(?:(?:；分單[甲乙丙丁][ \t]+|，)(?P<excluded>{_CODE})[ \t]+(?:這一欄不採用|不用在這欄))?。'
    r'(?:照剛才指定的格式交件。|格式照原要求。|照原來指定的格式交付。|'
    r'(?:接著)?照剛才的格式交件。|用上面的格式交件。)?'
)
_CSV_SOURCE_SCOPE = re.compile(
    rf'(?:請|幫我|麻煩)?(?:從|依|用|根據)(?:本|這段)對話(?:中)?(?:的)?(?:附件|匯入文件|匯入的文件|工作單)'
    rf'(?:核對|查閱|整理)「(?P<subject>{_NAME})」(?:目前)?(?:生效|有效|現行)的資料[，,][ \t]*'
    r'(?:整理成|匯出成|交付|製成)[ \t]*(?:可下載的?[ \t]*)?CSV', re.I | re.ASCII)
_CSV_HEADER = re.compile(r'(?:第一行(?:照|用|是)|表頭(?:用|照|固定為|為))[ \t]*field[ \t]*,[ \t]*value[ \t]*,[ \t]*source')
_CSV_LAYOUT = re.compile(rf'{_CSV_HEADER.pattern}(?:[，,][ \t]*(.+))?')
_CSV_ROWS = re.compile(r'(?:資料(?:列)?依序(?:是|為)|(?:資料)?列的順序(?:是|為)|依序輸出)[ \t]*(.+)')
_CSV_CODES = re.compile(r'source(?:[ \t]*欄)?[ \t]*(?:填|寫|使用)[ \t]*(?:採用的|有效的|原始)?正式單號')
_CSV_EXCLUSIONS = re.compile(r'(?:(?:作廢、撤回和別件都請排除)|(?:只採用現行定案，排除作廢、撤回及其他對象))')
_CSV_PARTIAL = re.compile(r'(?:(?:仍)?有缺欄或衝突時[，,]?先交已核對的部分[，,]只問我要確認的那一欄|'
                          r'(?:有缺欄時|若缺欄)[，,]先交已核對的部分[，,]再只問待補欄位)')
_CSV_CONTEXT = frozenset({'這份要留給下一班', '準備交班', '這份要交班', '這是交接用的'})
_NAME_PATTERN = re.compile(_NAME)
_SPOKEN_TOTAL = re.compile(
    rf'(?:另加|加)合計列[ \t]+({_KEY})[，,][ \t]*(?:先把|把|將)[ \t]+'
    rf'({_KEY}(?:[ \t]*[、和與及][ \t]*{_KEY}){{1,7}})[ \t]+'
    r'(?:統一)?換算成[ \t]*([A-Za-z\u3400-\u9fff]{1,8})[ \t]*(?:再相加|後加總)')
_SPOKEN_CSV_FILE = re.compile(
    rf'(?:我)?已匯入「(?P<name>[^「」\x00-\x1f]{{1,100}})」[，,](?:請)?(?:重新)?核對(?P<label>{_NAME})[，,]'
    r'(?:完成|交付)(?:前面|剛才)要交接的(?:可下載的?[ \t]*)?CSV'
    r'[，,](?:沿用|維持)原先欄位順序和有效單號。')
_SPOKEN_CSV_PICK = re.compile(
    rf'(?:剛才|前面)(?:有爭議|待確認)的(?P<label>{_NAME})[，,](?:以|採用)單號[ \t]+(?P<code>{_CODE})(?:[ \t]+那張定案為準)?。'
    r'(?:請)?交付完整的(?:可下載的?[ \t]*)?CSV[，,](?:沿用|維持)前面的欄位順序。')


def _valid_structured_fields(fields):
    return (1 <= len(fields) <= 8 and len({key for key, _ in fields}) == len(fields)
            and len({label for _, label in fields}) == len(fields)
            and all(key not in {'field', 'value', 'source', 'sources'} and _NAME_PATTERN.fullmatch(label)
                    for key, label in fields))


def _spoken_csv_request(question):
    clauses = [clause.strip() for clause in question.removesuffix('。').split('。')]
    if clauses and clauses[0] in _CSV_CONTEXT:
        clauses.pop(0)
    parts = {}
    totals = []
    for clause in clauses:
        if calculation := _SPOKEN_TOTAL.fullmatch(clause):
            key, listed, unit = calculation.groups()
            totals.append((key, re.split(r'[ \t]*[、和與及][ \t]*', listed), unit))
            continue
        if clause.startswith(_TOTAL_MARKER):
            calculation = _TOTAL_CLAUSE.fullmatch(clause[len(_TOTAL_MARKER):] + '。')
            if calculation is None:
                return None
            key, listed, unit = calculation.groups()
            totals.append((key, listed.split('、'), unit))
            continue
        if scope := _CSV_SOURCE_SCOPE.fullmatch(clause):
            additions = {'subject': scope['subject']}
        elif _CSV_CODES.fullmatch(clause):
            additions = {'sources': True}
        elif _CSV_EXCLUSIONS.fullmatch(clause):
            additions = {'exclusions': True}
        elif _CSV_PARTIAL.fullmatch(clause):
            additions = {'partial': True}
        else:
            if layout := _CSV_LAYOUT.fullmatch(clause):
                additions = {'header': True}
                mapping = layout[1]
            else:
                additions = {}
                mapping = clause
            if mapping is not None:
                order = _CSV_ROWS.fullmatch(mapping)
                if order is None:
                    return None
                matches = [_FIELD_PAIR.fullmatch(item.strip()) for item in re.split(r'(?<=[）)])、', order[1])]
                if any(match is None for match in matches):
                    return None
                fields = [[match[1], match[2].strip()] for match in matches]
                if not _valid_structured_fields(fields):
                    return None
                additions['fields'] = fields
        if parts.keys() & additions.keys():
            return None
        parts.update(additions)
    if {'subject', 'sources', 'header', 'fields'} <= parts.keys() and parts['subject'].strip():
        result = {'subject': parts['subject'], 'format': 'csv', 'fields': parts['fields']}
        if parts.get('partial'):
            result['partial'] = True
        return _bind_totals(result, totals) if totals else result
    return None


def _structured_request(question):
    match = _STRUCTURED_REQUEST.fullmatch(question)
    if match is None:
        return None
    body = match['body']
    if ('「' in body or '」' in body or '『' in body or '』' in body or
            re.search(r'範例|示例|引用|轉述|不要(?:給|輸出|回覆|產生)[ \t]*(?:CSV|JSON)|'
                      r'上傳|寄送|寫入檔|刪除|執行程式|另存|另外|順便|同時也|比較歷史|這樣(?:寫|填)對嗎|應該怎麼寫', body, re.I) or
            not re.search(r'(?:匯入|現行|有效|適用)[^。；]{0,24}(?:文件|紀錄|分單)', body) or
            not re.search(r'\bsource(?:[ \t]+欄)?[ \t]*(?:填|寫|要)[^，。；]{0,30}單號', body, re.ASCII)):
        return None
    formats = {kind.lower() for kind in re.findall(r'\b(?:CSV|JSON)\b', body, re.I | re.ASCII)}
    if len(formats) != 1:
        return None
    kind, = formats
    if kind == 'csv' and not re.search(r'(?:欄名|表頭)[^，。；]{0,12}field[ \t]*,[ \t]*value[ \t]*,[ \t]*source\b', body):
        return None
    if kind == 'json' and not re.search(r'只含[ \t]+value[ \t]*(?:和|與|、)[ \t]*source\b', body):
        return None
    fields = _FIELD_PAIR.findall(body)
    if not fields and kind == 'csv':
        ordered = re.search(rf'逐欄找({_NAME}?)與({_NAME}?)，[^。；]*?資料列按[ \t]+({_KEY})、({_KEY})[ \t]+查原值', body)
        if ordered:
            fields = [(ordered[3], ordered[1]), (ordered[4], ordered[2])]
    fields = [[key, label.strip()] for key, label in fields]
    if not _valid_structured_fields(fields):
        return None
    return {'subject': match['subject'], 'format': kind, 'fields': fields}


def _totals_request(question):
    original, *clauses = question.split(_TOTAL_MARKER)
    task = _structured_request(original)
    if task is None or task['format'] != 'csv':
        return None
    totals = []
    for clause in clauses:
        if (match := _TOTAL_CLAUSE.fullmatch(clause)) is None:
            return None
        key, listed, unit = match.groups()
        totals.append((key, listed.split('、'), unit))
    return _bind_totals(task, totals)


def _bind_totals(task, requested):
    if not 1 <= len(requested) <= 4:
        return None
    source_keys = {key for key, _ in task['fields']}
    keys = source_keys | {'field', 'value', 'source', 'sources'}
    totals = []
    for key, operands, unit in requested:
        if (key in keys or len(set(operands)) != len(operands) or not set(operands) <= source_keys
                or unit not in document_units.SCALES):
            return None
        totals.append({'key': key, 'fields': operands, 'unit': unit})
        keys.add(key)
    return {**task, 'totals': totals}


def _total_observation(field, target):
    match = _TOTAL_QUANTITY.fullmatch(unicodedata.normalize('NFKC', field['value']).strip())
    if match is None or match[2] not in document_units.SCALES:
        return None
    measure, scale = document_units.SCALES[match[2]]
    if measure != target[0]:
        return None
    value = exact_math.parse(match[1]) * scale / target[1]
    return {'field': field['key'], 'reference': field['reference'], 'code': field['code'],
            'number': str(exact_math.bounded(value))}


def _document_totals(calculations, fields):
    current = {field['key']: field for field in fields}
    totals = []
    for calculation in calculations:
        target = document_units.SCALES[calculation['unit']]
        observed, invalid = [], []
        for key in calculation['fields']:
            source = current[key]
            if source['state'] != 'found':
                continue
            if operand := _total_observation(source, target):
                observed.append(operand)
            else:
                invalid.append(key)
        total = {**calculation, 'state': 'waiting', 'operands': observed, 'invalid': invalid}
        if len(observed) == len(calculation['fields']):
            result = exact_math.calculate({'operation': 'sum', 'values': [row['number'] for row in observed]})
            literal = result['exact'] if result['rounded'] else format(Decimal(result['decimal']), 'f')
            total.update(state='found', exact=result['exact'], value=f'{literal} {calculation["unit"]}',
                         source='、'.join(row['code'] for row in observed))
        totals.append(total)
    return totals


def request(question):
    if not isinstance(question, str) or not 1 <= len(question) <= 1200:
        return None
    if task := _spoken_csv_request(question):
        return task
    clauses = list(_PARTIAL_CLAUSE.finditer(question))
    if len(clauses) == 1 and '都齊了才' not in question:
        clause, = clauses
        remaining = question[clause.end():]
        if not remaining or remaining.startswith(_TOTAL_MARKER):
            body = question[:clause.start()] + remaining
            if task := _parse_request(body):
                return {**task, 'partial': True}
    return _parse_request(question)


def _parse_request(question):
    if _TOTAL_MARKER in question:
        return _totals_request(question)
    match = _REQUEST.fullmatch(question)
    if match is None:
        return _structured_request(question)
    if not (subject := match['subject'] or match['short_subject']):
        return None
    keys = match['keys'].split('、')
    choices = [_MAP.fullmatch(item.strip()) for item in re.split(r'[，,]', match['fields'])]
    if (len(set(keys)) != len(keys) or 'sources' in keys or len(choices) != len(keys)
            or any(choice is None or choice[1] != key or not choice[2].strip()
                   for key, choice in zip(keys, choices, strict=True))
            or len({choice[2].strip() for choice in choices}) != len(keys)
            or (match['two'] == '這兩個欄位各自' and len(keys) != 2)):
        return None
    return {'subject': subject, 'fields': [[choice[1], choice[2].strip()] for choice in choices]}


def followup(question):
    return bool(_batch_files(question)) or any(
        pattern.fullmatch(question) for pattern in (
            _FOLLOWUP_FILE, _FOLLOWUP_CODE, _PICK, _NATURAL_PICK, _PICK_REPLACEMENT, _PICK_ATTACHMENT,
            _SPOKEN_CSV_FILE, _SPOKEN_CSV_PICK))


def _batch_files(question):
    match = _FOLLOWUP_FILES.fullmatch(question)
    if match is None:
        return ()
    files = re.findall(_FILE_ITEM, match['items'])
    return files if len({name for name, _ in files}) == len(files) else ()


def _attachment_request(question):
    if file := _single_attachment(question):
        return [file]
    return _batch_files(question)


def _single_attachment(question):
    if file := _FOLLOWUP_FILE.fullmatch(question):
        return file.group('name', 'kind')
    if file := _SPOKEN_CSV_FILE.fullmatch(question):
        return file['name'], '核定補件'
    return None


def _source_pick(question):
    pick = _PICK.fullmatch(question) or _NATURAL_PICK.fullmatch(question) or _SPOKEN_CSV_PICK.fullmatch(question)
    return pick.groupdict() if pick else None


def anchor(db, sid, before=2**63 - 1):
    rows = db.execute('''SELECT m.id,m.role,m.content,c.payload FROM messages m
        LEFT JOIN answer_contexts c ON c.message_id=m.id WHERE m.session_id=? AND m.id<?
        ORDER BY m.id DESC LIMIT 2''', (sid, before)).fetchall()
    if len(rows) != 2 or rows[0][1] != 'assistant' or rows[1][1] != 'user':
        return None
    answer, user = rows
    if request(user[2]) is not None and _spoken_csv_request(user[2]) is None:
        return answer[0], user[0], user[2]
    if answer[3] is None:
        return None
    context = local_answer_receipts.load_context(answer[3])
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        return None
    prior = local_answer_receipts.checked_row(db, answer[0], context, MODE, FIELD, validate, 'literal')['plan']
    root = db.execute("SELECT content FROM messages WHERE id=? AND session_id=? AND role='user' AND id<=?",
                      (prior['root'], sid, user[0])).fetchone()
    return (answer[0], prior['root'], root[0]) if root and root[0] == prior['root_request'] else None


def _documents(db, sid, task, included_ids=None):
    structured = 'format' in task
    subject = task['subject']
    documents = []
    total = 0
    if included_ids is not None and not included_ids:
        return documents
    id_filter = '' if included_ids is None else ' AND id IN (' + ','.join('?' for _ in included_ids) + ')'
    for mid, name, digest, prefix, content in db.execute('''SELECT id,name,sha256,substr(content,1,100),
        CASE WHEN length(CAST(content AS BLOB))<=? THEN content END FROM documents
        WHERE session_id=?''' + id_filter + ' ORDER BY id', (MAX_DOCUMENT_BYTES, sid, *(included_ids or ()))):
        first = prefix.splitlines()[0].strip() if prefix.splitlines() else ''
        title = _TITLE.fullmatch(first)
        scoped = title or (structured and _STRUCTURED_SCOPE.match(first))
        if not scoped or scoped[1] != subject:
            continue
        if content is None or total + len(content) > MAX_TEXT_CHARS or (structured and len(documents) >= 8):
            raise ValueError('適用的工作單超出可完整核對的範圍。請保留相關原文後再查閱。')
        total += len(content)
        documents.append({'id': mid, 'name': name, 'sha256': digest, 'text': content})
    return documents


def _current_offers(offers, changes):
    excluded = {change['prior_code'] for change in changes}
    withdrawal_codes = {}
    for change in changes:
        if change['action'] == 'withdraw' and (code := change.get('code')) is not None:
            if withdrawal_codes.setdefault(code, change['prior_code']) != change['prior_code']:
                return {}, True
    if withdrawal_codes.keys() & {code for _, code in offers}:
        return {}, True
    graph = TopologicalSorter()
    for change in changes:
        if change['action'] == 'replace':
            graph.add(change['code'], change['prior_code'])
    try:
        graph.prepare()
    except CycleError:
        return {}, True
    return {(value, code): source for (value, code), source in offers.items() if code not in excluded}, False


def _prior_code_issues(offers, changes):
    # Each offer key represents one distinct value for its field and code.
    values_by_code = Counter(code for _, code in offers)
    return [{'code': code, 'state': 'ambiguous' if values_by_code[code] else 'missing'}
            for code in sorted({change['prior_code'] for change in changes})
            if values_by_code[code] != 1]


def _replacement_code_issues(changes):
    predecessors = {}
    for change in changes:
        if change['action'] == 'replace':
            predecessors.setdefault(change['code'], set()).add(change['prior_code'])
    return [{'code': code, 'prior_codes': sorted(prior_codes)}
            for code, prior_codes in sorted(predecessors.items()) if len(prior_codes) > 1]


def _replacement_groups(sources, task):
    labels = {label for _, label in task['fields']}
    candidates = {}
    for source in sources:
        top, *lines = source['text'].splitlines() or ['']
        heading = _TITLE.fullmatch(top.strip())
        if not heading or heading[1] != task['subject'] or any(_VOID_DOCUMENT.fullmatch(line.strip()) for line in lines):
            continue
        for number, line in enumerate(lines, 2):
            if not (match := _REPLACEMENT.fullmatch(line.strip())):
                continue
            label, value, code, prior = match[1].strip(), match[2].strip(), match[3], match[4]
            if label in labels and 1 <= len(value) <= 160:
                candidates.setdefault((label, code), []).append({
                    'reference': [source['id'], number], 'name': source['name'], 'sha256': source['sha256'],
                    'prior': prior, 'value': value,
                })
    return {(label, code): {'label': label, 'code': code, 'candidates': rows,
                            'fingerprint': hashlib.sha256(json.dumps(rows, ensure_ascii=False,
                                                                     separators=(',', ':')).encode('utf8')).hexdigest()}
            for (label, code), rows in sorted(candidates.items())}


def _choice_key(row):
    return row['label'], row['code']


def _replacement_options(plan):
    if plan is None or (plan.get('attachment') and plan['attachment']['state'] != 'found'):
        return []
    if plan['schema'] >= 9:
        return plan['replacement_options']
    if plan['schema'] != 8 or not any(field['state'] == 'replacement_unverified' for field in plan['fields']):
        return []
    groups = _replacement_groups(plan['source_docs'], request(plan['root_request']))
    return [groups[(field['label'], issue['code'])]
            for field in plan['fields'] for issue in field.get('replacement_issues', [])]


def _replacement_state(parent):
    return {'choices': parent.get('replacement_choices', []) if parent else [],
            'offered': [{key: group[key] for key in ('label', 'code', 'fingerprint')}
                        for group in _replacement_options(parent)]}


def _valid_replacement_state(state):
    if not isinstance(state, dict) or set(state) != {'choices', 'offered'}:
        return False
    for name, rows in state.items():
        if not isinstance(rows, list) or len(rows) > MAX_TEXT_CHARS // 16:
            return False
        keys = {'label', 'code', 'fingerprint', 'reference'} if name == 'choices' else {'label', 'code', 'fingerprint'}
        for row in rows:
            if (not isinstance(row, dict) or set(row) != keys
                    or not all(isinstance(row[key], str) for key in ('label', 'code', 'fingerprint'))
                    or not re.fullmatch('[0-9a-f]{64}', row['fingerprint'])):
                return False
            if name == 'choices':
                ref = row['reference']
                if not isinstance(ref, list) or len(ref) != 2 or any(type(part) is not int or part <= 0 for part in ref):
                    return False
        if len({_choice_key(row) for row in rows}) != len(rows):
            return False
    return True


def _check_replacement_choices(pick, groups, state):
    choices = {_choice_key(row): row for row in state['choices']}
    offered = {_choice_key(row): row['fingerprint'] for row in state['offered']}
    mistake = None
    if pick:
        key = pick['label'], pick['code']
        ref = [int(pick['document']), int(pick['line'])]
        group = groups.get(key)
        if (group and group['fingerprint'] == offered.get(key)
                and any(row['reference'] == ref for row in group['candidates'])):
            choices[key] = {'label': key[0], 'code': key[1], 'reference': ref, 'fingerprint': group['fingerprint']}
        else:
            mistake = '請重新核對這一輪列出的欄位、更正單號與文件行，再選擇來源。'
    valid, stale = {}, set()
    for key, choice in choices.items():
        group = groups.get(key)
        if group and group['fingerprint'] == choice['fingerprint']:
            selected = next((row for row in group['candidates'] if row['reference'] == choice['reference']), None)
            if selected:
                valid[key] = selected
                continue
        stale.add(key)
    return choices, valid, stale, mistake


def _competing_replacements(candidates, groups, label):
    if not 2 <= len(candidates) <= 8 or len({code for _, code in candidates}) != len(candidates):
        return None
    options, signatures = [], []
    for (value, code), reference in candidates.items():
        group = groups.get((label, code))
        if group is None:
            return None
        source = next((row for row in group['candidates'] if row['reference'] == reference and row['value'] == value), None)
        if source is None:
            return None
        options.append({'code': code, **source})
        signatures.append(group['fingerprint'])
    if len({row['prior'] for row in options}) != 1:
        return None
    fingerprint = hashlib.sha256(''.join(signatures).encode('ascii')).hexdigest()
    return {'prior': options[0]['prior'], 'options': options, 'fingerprint': fingerprint}


def _competing_state(plan):
    if plan is None or _attachment_issues(plan):
        return {}
    return {field['label']: {'fingerprint': field['competing']['fingerprint'], 'offered': field['state'] == 'conflict'}
            for field in plan['fields'] if 'competing' in field}


def _valid_competing_state(state):
    return isinstance(state, dict) and len(state) <= 8 and all(
        isinstance(label, str) and isinstance(value, dict) and set(value) == {'fingerprint', 'offered'}
        and type(value['offered']) is bool and isinstance(value['fingerprint'], str)
        and re.fullmatch('[0-9a-f]{64}', value['fingerprint']) is not None for label, value in state.items())


def _parent_plan(db, parent):
    if parent is None:
        return None
    row = db.execute('SELECT payload FROM answer_contexts WHERE message_id=?', (parent,)).fetchone()
    context = local_answer_receipts.load_context(row[0]) if row else None
    if not isinstance(context, dict) or context.get('response_mode') != MODE:
        return None
    return local_answer_receipts.checked_row(db, parent, context, MODE, FIELD, validate, 'literal')['plan']


def _structured_offers(source, lines, offers, unverified):
    header = lines[0].strip()
    status = [line.strip() for line in lines[1:]]
    code = _STRUCTURED_CODE.search(header)
    current = any(_VALID_SOURCE.fullmatch(line) for line in status)
    void = any(_VOID_SOURCE.fullmatch(line) for line in status)
    if void and not current:
        return
    current = current or (code is not None and code[0].startswith('確認紀錄'))
    for number, line in enumerate(status, 2):
        for label, alternatives in offers.items():
            if not line.startswith(label):
                continue
            tail = line[len(label):].lstrip()
            if not tail.startswith(('已確認為', '已核定為', '登記為', '：', ':')):
                continue
            value = _STRUCTURED_VALUE.fullmatch(tail)
            if value and 1 <= len(value[1].strip()) <= 160 and code and current and not void:
                alternatives.setdefault((value[1].strip(), code[1]), [source['id'], number])
            else:
                unverified.add(label)


def _plan(question, root, original, task, sources, parent, *, schema=3, inherited_choices=(), file_matches=None,
          replacement_state=None, batch=None, competing_state=None):
    single = _single_attachment(question)
    files = _attachment_request(question) if schema >= 11 else ()
    partial_batch = schema >= BATCH_PARTIAL_SCHEMA
    versioned = schema >= ATTACHMENT_CHOICE_SCHEMA
    version_pick = _PICK_ATTACHMENT.fullmatch(question)
    if version_pick and (not versioned or batch is None):
        raise ValueError(_INVALID)
    if schema >= 11 and (len(files) >= 2 or batch is not None):
        batch = _batch_bindings(files, batch, parent, task, sources, partial=partial_batch,
                                versioned=versioned, pick=version_pick)
    elif batch is not None:
        raise ValueError(_INVALID)
    active_sources = _active_documents(sources, batch, partial=partial_batch, versioned=versioned)
    pending_labels = _batch_pending_fields(sources, batch, task) if partial_batch and batch else set()
    exact_pick = _PICK_REPLACEMENT.fullmatch(question) if schema >= 9 else None
    competing_pick = None
    if schema >= 12:
        if not _valid_competing_state(competing_state):
            raise ValueError(_INVALID)
        if exact_pick and competing_state.get(exact_pick['label'], {}).get('offered'):
            competing_pick, exact_pick = exact_pick, None
    if schema >= 9:
        groups = _replacement_groups(active_sources, task)
        replacement_state = replacement_state if replacement_state is not None else _replacement_state(None)
        replacement_choices, adopted_versions, stale_versions, replacement_issue = _check_replacement_choices(
            exact_pick, groups, replacement_state)
    else:
        groups, replacement_choices, adopted_versions, stale_versions, replacement_issue = {}, {}, {}, set(), None
    offers = {label: {} for _, label in task['fields']}
    revoked, unverified = set(), set()
    catalog, excerpts = [], []
    supplement_codes = set()
    changes = {label: [] for _, label in task['fields']}
    for source in active_sources:
        lines = source['text'].splitlines()
        first = lines[0].strip() if lines else ''
        heading = _TITLE.fullmatch(first)
        scoped = heading or (schema >= 4 and 'format' in task and _STRUCTURED_SCOPE.match(first))
        if (not scoped or scoped[1] != task['subject']
                or schema == 1 and heading[2] in ('撤回單', '更正單')):
            raise ValueError(_INVALID)
        metadata = {'document_id': source['id'], 'name': source['name'], 'sha256': source['sha256'],
                    'total_lines': len(lines)}
        snapshot = document_line_copy.document_snapshot(
            {'document_id': source['id'], 'start_line': 1, 'end_line': len(lines)}, metadata, source['text'])
        catalog.append(metadata)
        excerpts.extend(snapshot['excerpts'])
        if heading is None:
            _structured_offers(source, lines, offers, unverified)
            continue
        if any(_VOID_DOCUMENT.fullmatch(line.strip()) for line in lines[1:]):
            continue
        for number, line in enumerate(lines[1:], 2):
            cleaned = line.strip()
            if cancelled := _REVOKED.fullmatch(cleaned):
                revoked.add(cancelled[1].strip())
            if schema >= 2:
                if (withdrawn := _WITHDRAWAL.fullmatch(cleaned)) and (label := withdrawn[1].strip()) in offers:
                    changes[label].append({'label': label, 'action': 'withdraw', 'prior_code': withdrawn[2],
                                           'reference': [source['id'], number]})
                if (schema >= 5 and heading[2] == '撤回單' and (numbered := _NUMBERED_WITHDRAWAL.fullmatch(cleaned))
                        and (label := numbered[1].strip()) in offers):
                    changes[label].append({'label': label, 'action': 'withdraw', 'prior_code': numbered[3],
                                           'code': numbered[2], 'reference': [source['id'], number]})
                if (replaced := _REPLACEMENT.fullmatch(cleaned)) and (label := replaced[1].strip()) in offers:
                    value, code, old = replaced[2].strip(), replaced[3], replaced[4]
                    if value and len(value) <= 160:
                        reference = [source['id'], number]
                        selected = adopted_versions.get((label, code))
                        if selected and selected['reference'] != reference:
                            continue
                        offers[label].setdefault((value, code), reference)
                        changes[label].append({'label': label, 'action': 'replace', 'prior_code': old,
                                               'code': code, 'reference': reference})
                        supplement_codes.add(code)
            if match := _APPROVED.fullmatch(cleaned):
                label, value, code = match[1].strip(), match[2].strip(), match[3]
                if label in offers and value and len(value) <= 160:
                    offers[label].setdefault((value, code), [source['id'], number])
                    if heading[2] == '正式補件':
                        supplement_codes.add(code)
    for (label, code), selected in adopted_versions.items():
        offers[label][(selected['value'], code)] = selected['reference']
    replacement_pick = exact_pick if replacement_issue is None else None
    pick = _source_pick(question) if schema >= 3 else None
    issue = _COMPETING_RECHECK if competing_pick else replacement_issue
    if pick and (pick.get('condition') or pick.get('subject') not in (None, task['subject'])
                 or pick['label'] not in offers or pick.get('excluded') == pick['code']):
        issue = '請明確確認本次工作要採用的欄位與有效單號。'
        pick = None
    inherited = {choice['label']: choice for choice in inherited_choices}
    fields, choices, pending_replacements = [], [], set()
    for key, label in task['fields']:
        candidates = offers[label] if label not in revoked else {}
        saved = inherited.get(label)
        if label in pending_labels:
            fields.append({'key': key, 'label': label, 'state': 'attachment_unverified'})
            if saved is not None:
                choices.append(saved)
            continue
        if saved and replacement_pick and (label, saved['code']) == (replacement_pick['label'], replacement_pick['code']):
            saved = None
        inconsistent = False
        if schema >= 9 and label not in revoked:
            outdated = sorted(code for scope, code in stale_versions if scope == label)
            if outdated:
                fields.append({'key': key, 'label': label, 'state': 'replacement_choice_changed',
                               'replacement_codes': outdated})
                pending_replacements.update((label, code) for code in outdated)
                if saved is not None:
                    choices.append(saved)
                continue
        if schema >= 8 and label not in revoked and (replacement_issues := _replacement_code_issues(changes[label])):
            pending_replacements.update((label, item['code']) for item in replacement_issues)
            fields.append({'key': key, 'label': label, 'state': 'replacement_unverified',
                           'replacement_issues': replacement_issues})
            if saved is not None:
                choices.append(saved)
            continue
        if schema >= 2 and label not in revoked:
            candidates, inconsistent = _current_offers(candidates, changes[label])
            if (schema >= 7 and not inconsistent and changes[label]
                    and (prior_issues := _prior_code_issues(offers[label], changes[label]))):
                fields.append({'key': key, 'label': label, 'state': 'prior_unverified', 'prior_issues': prior_issues})
                if saved is not None:
                    choices.append(saved)
                continue
        field = {'key': key, 'label': label, 'state': 'conflict' if candidates or inconsistent else 'missing'}
        if label in unverified:
            field.update(state='unverified')
            if saved and candidates.get((saved['value'], saved['code'])) != saved['reference']:
                saved = {**saved, 'invalidated': True}
            if saved:
                choices.append(saved)
            fields.append(field)
            continue
        competing = _competing_replacements(candidates, groups, label) if schema >= 12 else None
        preceding = competing_state.get(label) if schema >= 12 else None
        same_options = bool(competing and preceding and competing['fingerprint'] == preceding['fingerprint'])
        if competing:
            field['competing'] = competing
        if saved and (competing or preceding) and not same_options:
            saved = {**saved, 'invalidated': True}
        if saved and candidates.get((saved['value'], saved['code'])) != saved['reference']:
            saved = {**saved, 'invalidated': True}
        if competing_pick and competing_pick['label'] == label and same_options:
            coordinates = [int(competing_pick['document']), int(competing_pick['line'])]
            code = competing_pick['code']
            if option := next((row for row in competing['options'] if row['code'] == code and row['reference'] == coordinates), None):
                saved = {'label': label, 'value': option['value'], 'code': code, 'reference': coordinates, 'invalidated': False}
                issue = None
        elif pick and pick['label'] == label and (competing or preceding) and not same_options:
            issue = _COMPETING_RECHECK
        elif pick and pick['label'] == label:
            matching = [(value, ref) for (value, code), ref in candidates.items() if code == pick['code']]
            if len(matching) == 1:
                value, ref = matching[0]
                saved = {'label': label, 'value': value, 'code': pick['code'], 'reference': ref, 'invalidated': False}
            else:
                issue = f'請核對「{label}」的有效單號與正式版本。'
        if saved is not None:
            choices.append(saved)
        if saved and not saved['invalidated']:
            field.update(state='found', value=saved['value'], code=saved['code'], reference=saved['reference'])
        elif len(candidates) == 1 and saved is None:
            (value, code), reference = next(iter(candidates.items()))
            field.update(state='found', value=value, code=code, reference=reference)
        elif schema >= 3 and candidates:
            field['options'] = [{'value': value, 'code': code, 'reference': reference}
                                for (value, code), reference in candidates.items()]
        if schema >= 5 and field['state'] == 'missing' and label not in revoked:
            known_codes = {code for _, code in offers[label]}
            withdrawals = {change.get('code') for change in changes[label]
                           if change['action'] == 'withdraw' and change['prior_code'] in known_codes}
            if len(withdrawals) == 1 and None not in withdrawals:
                field['withdrawal_code'], = withdrawals
        fields.append(field)
    if schema >= 2:
        supplement_codes.intersection_update(field['code'] for field in fields if field['state'] == 'found')
    code = _FOLLOWUP_CODE.fullmatch(question)
    code_pending = code[1] if code and code[1] not in supplement_codes else None
    plan = {'schema': schema, 'request': question, 'root': root, 'root_request': original, 'parent': parent,
            'fields': fields, 'unverified_code': code_pending, 'source_docs': sources,
            'documents': {'catalog': catalog, 'excerpts': excerpts}}
    if schema >= 2:
        plan['changes'] = [change for entries in changes.values() for change in entries]
    if schema >= 3:
        plan.update(inherited_choices=list(inherited_choices), choices=choices, selection_issue=issue)
    if schema >= 4 and 'format' in task:
        plan['format'] = task['format']
    if schema >= 10 and 'totals' in task:
        plan['totals'] = _document_totals(task['totals'], fields)
    if schema >= 9:
        plan.update(replacement_state=replacement_state,
                    replacement_choices=[replacement_choices[key] for key in sorted(replacement_choices)],
                    replacement_options=[groups[key] for key in sorted(pending_replacements & groups.keys())])
    if schema >= 12:
        plan['competing_state'] = competing_state
    if schema >= PARTIAL_SCHEMA and task.get('partial') is True:
        plan['partial'] = True
    if schema == 6 or (schema >= 7 and single and batch is None):
        if single is None or parent is None:
            raise ValueError(_INVALID)
        plan['attachment'] = _attachment_binding(single, task, sources, file_matches)
        if (spoken := _SPOKEN_CSV_FILE.fullmatch(question)) and plan['attachment']['state'] == 'found':
            document = next(source for source in sources if source['id'] == file_matches[0][0])
            title = _TITLE.fullmatch(document['text'].splitlines()[0].strip())
            if not title or title[2] != '正式補件' or _attachment_fields(document, task) != [spoken['label']]:
                plan['attachment']['state'] = 'irrelevant'
        if plan['attachment']['state'] != 'found':
            plan['choices'] = list(inherited_choices)
    if batch is not None:
        plan['attachment_batch'] = batch
        if not partial_batch and _attachment_issues(plan):
            plan['choices'] = list(inherited_choices)
    return plan


def _attachment_matches(db, sid, name, limit=2):
    return [list(row) for row in db.execute('''SELECT id,sha256 FROM documents
        WHERE session_id=? AND name=? ORDER BY id LIMIT ?''', (sid, name, limit))]


def _attachment_binding(file, task, sources, matches, *, limit=2):
    if (not isinstance(matches, list) or len(matches) > limit
            or any(not isinstance(row, list) or len(row) != 2 or type(row[0]) is not int or row[0] <= 0
                   or not isinstance(row[1], str) or not re.fullmatch('[0-9a-f]{64}', row[1]) for row in matches)
            or [row[0] for row in matches] != sorted({row[0] for row in matches})):
        raise ValueError(_INVALID)
    name, kind = file
    source_docs = [source for source in sources if source['name'] == name]
    if len(matches) < 2 and any([source['id'], source['sha256']] not in matches for source in source_docs):
        raise ValueError(_INVALID)
    binding = {'name': name, 'kind': kind, 'matches': matches, 'state': 'missing'}
    if not matches:
        return binding
    if len(matches) >= 2:
        return {**binding, 'state': 'ambiguous'}
    if not source_docs:
        return {**binding, 'state': 'subject'}
    source, = source_docs
    lines = source['text'].splitlines()
    title = _TITLE.fullmatch(lines[0].strip())
    if kind in ('更正單', '撤回單') and (title is None or title[2] != kind):
        return {**binding, 'state': 'kind'}
    contents = [line.strip() for line in lines[1:]]
    if any((_VOID_DOCUMENT if title else _VOID_SOURCE).fullmatch(line) for line in contents):
        return {**binding, 'state': 'void'}
    # Verify the named attachment by itself before considering other documents for this work.
    own = _plan('', 1, '', task, [source], None, schema=5)
    withdrawal = any(change['action'] == 'withdraw' for change in own['changes'])
    labels = {label for _, label in task['fields']}
    withdrawal |= any((item := _REVOKED.fullmatch(line)) is not None and item[1].strip() in labels for line in contents)
    correction = any(change['action'] == 'replace' for change in own['changes'])
    scoped_fields = any(field['state'] in ('found', 'unverified') or field.get('options') for field in own['fields'])
    if kind == '撤回單':
        relevant = withdrawal
    elif kind == '更正單':
        relevant = correction
    else:
        relevant = scoped_fields or correction or withdrawal
    return {**binding, 'state': 'found' if relevant else 'irrelevant'}


def _batch_bindings(files, batch, parent, task, sources, *, partial=False, versioned=False, pick=None):
    if not isinstance(batch, dict) or parent is None:
        raise ValueError(_INVALID)
    required = {'base', 'attachments', 'retry'}
    allowed_keys = required | ({'version_state', 'version_notice'} if versioned else set())
    if not required <= batch.keys() <= allowed_keys:
        raise ValueError(_INVALID)
    base, entries, retry = batch['base'], batch['attachments'], batch['retry']
    min_files = 1 if partial else 2
    if retry is not None:
        if ((not partial and not files) or not isinstance(retry, list) or not min_files <= len(retry) <= 4
                or any(not isinstance(file, list) or len(file) != 2 or any(not isinstance(part, str) for part in file)
                       or re.fullmatch(_FILE_ITEM, f'「{file[0]}」這份{file[1]}') is None for file in retry)
                or len({name for name, _ in retry}) != len(retry)
                or any(list(file) not in retry for file in files)):
            raise ValueError(_INVALID)
        files = retry
    if (not isinstance(base, list) or len(base) > 8
            or any(type(mid) is not int or mid <= 0 for mid in base) or sorted(set(base)) != base
            or not isinstance(entries, list) or len(entries) != len(files)
            or any(not isinstance(entry, dict) or 'matches' not in entry for entry in entries)):
        raise ValueError(_INVALID)
    limit = 9 if versioned else 3 if partial else 2
    bindings = [_attachment_binding(file, task, sources, entry['matches'], limit=limit)
                for file, entry in zip(files, entries, strict=True)]
    allowed = set(base) | {mid for binding in bindings for mid, _ in binding['matches']}
    if any(source['id'] not in allowed for source in sources):
        raise ValueError(_INVALID)
    result = {'base': base, 'attachments': bindings, 'retry': retry}
    if versioned:
        state = batch.get('version_state')
        result.update(version_state=state, version_notice=_bind_attachment_versions(state, bindings, sources, task, pick))
    return result


def _version_state(previous, pick):
    bindings = (previous or {}).get('attachment_batch', {}).get('attachments', [])
    pins = {item['name']: item['selected_version'] for item in bindings if 'selected_version' in item}
    offer = None
    if pick:
        pending = next((item for item in bindings if item['name'] == pick['name']
                        and item['state'] in ('ambiguous', 'version_changed')), None)
        if pending is None:
            raise ValueError('這份附件目前沒有待確認的版本，請從最新的交件回答選擇。')
        offer = pending['matches']
    return {'pins': pins, 'offer': offer}


def _attachment_fields(source, task):
    evidence = _plan('', 1, '', task, [source], None, schema=5)
    labels = {field['label'] for field in evidence['fields'] if field['state'] != 'missing'}
    labels.update(change['label'] for change in evidence['changes'])
    labels.update(entry[1].strip() for line in source['text'].splitlines()[1:]
                  if (entry := _REVOKED.fullmatch(line.strip())) is not None)
    return sorted(labels & {label for _, label in task['fields']})


def _eligible_versions(binding, sources, task):
    file = binding['name'], binding['kind']
    return [match for match in binding['matches'] if match[0] in sources
            and _attachment_binding(file, task, [sources[match[0]]], [match])['state'] == 'found']


def _bind_attachment_versions(state, bindings, sources, task, pick):
    if (not isinstance(state, dict) or set(state) != {'pins', 'offer'} or not isinstance(state['pins'], dict)
            or not state['pins'].keys() <= {binding['name'] for binding in bindings}
            or (pick is None) != (state['offer'] is None)
            or (pick and (not isinstance(state['offer'], list)
                          or pick['name'] not in {binding['name'] for binding in bindings}))):
        raise ValueError(_INVALID)
    labels = {label for _, label in task['fields']}
    by_id = {source['id']: source for source in sources}
    notice = None
    for binding in bindings:
        name, kind = binding['name'], binding['kind']
        selected = state['pins'].get(name)
        if selected is not None and (
            not isinstance(selected, dict) or set(selected) != {'kind', 'match', 'fields'} or selected['kind'] != kind
            or not isinstance(selected['match'], list) or len(selected['match']) != 2
            or type(selected['match'][0]) is not int or selected['match'][0] <= 0
            or not isinstance(selected['match'][1], str) or not re.fullmatch('[0-9a-f]{64}', selected['match'][1])
            or not isinstance(selected['fields'], list) or not set(selected['fields']) <= labels
            or selected['fields'] != sorted(set(selected['fields']))
        ):
            raise ValueError(_INVALID)
        choosing = pick and pick['name'] == name
        if binding['state'] != 'ambiguous' and selected is None and not choosing:
            continue
        valid = _eligible_versions(binding, by_id, task)
        if choosing:
            supplied = next((match for match in valid if str(match[0]) == pick['document']), None)
            if supplied and supplied in state['offer'] and state['offer'] == binding['matches']:
                selected = {'kind': kind, 'match': supplied, 'fields': _attachment_fields(by_id[supplied[0]], task)}
            else:
                notice = _VERSION_RECHECK
                if selected is None:
                    binding['state'] = 'ambiguous' if len(binding['matches']) >= 2 else 'version_changed'
        if selected is not None:
            binding['selected_version'] = selected
            binding['state'] = 'found' if selected['match'] in valid else 'version_changed'
        if binding['state'] in ('ambiguous', 'version_changed'):
            binding['versions'] = valid
    return notice


def _active_documents(sources, batch, *, partial=False, versioned=False):
    if batch is None:
        return sources
    complete = all(binding['state'] == 'found' for binding in batch['attachments'])
    if complete and not versioned:
        return sources
    if partial or complete:
        allowed = set(batch['base'])
        for binding in batch['attachments']:
            matches = {mid for mid, _ in binding['matches']}
            if versioned:
                allowed.difference_update(matches)
            if binding['state'] == 'found':
                selected = binding.get('selected_version')
                allowed.update({selected['match'][0]} if selected else matches)
            else:
                allowed.difference_update(matches)
        return [source for source in sources if source['id'] in allowed]
    return [source for source in sources if source['id'] in batch['base']]


def _batch_pending_fields(sources, batch, task):
    """Withhold the fields a disputed attachment could affect, including their derived totals."""
    labels = {label for _, label in task['fields']}
    by_id = {source['id']: source for source in sources}
    pending = set()
    for attachment in batch['attachments']:
        state, kind = attachment['state'], attachment['kind']
        if state == 'found' or (state == 'missing' and kind == '核定補件'):
            continue
        matches = attachment['matches']
        if state == 'version_changed' and (selected := attachment.get('selected_version')):
            pending.update(selected['fields'])
            for mid, _ in attachment['versions']:
                pending.update(_attachment_fields(by_id[mid], task))
            continue
        # A third match means the catalogue may have more versions than we read.
        if state != 'ambiguous' or len(matches) != 2 or any(mid not in by_id for mid, _ in matches):
            return labels
        for mid, _ in matches:
            pending.update(_attachment_fields(by_id[mid], task))
    return labels & pending


def _parent_document_ids(plan):
    if plan is None:
        return []
    versioned = plan['schema'] >= ATTACHMENT_CHOICE_SCHEMA
    return [source['id'] for source in _active_documents(plan['source_docs'], plan.get('attachment_batch'),
                                                         versioned=versioned)]


def _retry_files(plan, files, *, schema):
    if plan is None or not (batch := plan.get('attachment_batch')):
        return None
    pending = {(item['name'], item['kind']) for item in batch['attachments'] if item['state'] != 'found'}
    pins = [item for item in batch['attachments'] if 'selected_version' in item]
    if schema >= BATCH_PARTIAL_SCHEMA and (pending or pins):
        declared = {item['name']: item['kind'] for item in (batch['attachments'] if pending else pins)}
        for name, kind in files:
            if declared.setdefault(name, kind) != kind:
                raise ValueError(f'「{name}」已列為另一種正式附件，請核對文件類型。')
        if len(declared) > 4:
            raise ValueError('這次交件尚有待補附件，請先核對原本列出的檔案。')
        return [[name, kind] for name, kind in declared.items()]
    if files and set(files) <= pending and len(batch['attachments']) >= 2:
        return [[item['name'], item['kind']] for item in batch['attachments']]
    return None


def _attachment_issues(plan):
    attachments = plan.get('attachment_batch', {}).get('attachments', [])
    if single := plan.get('attachment'):
        attachments = [single]
    return [attachment for attachment in attachments if attachment['state'] != 'found']


def _verify_spoken_followup(question, previous, current):
    file = _SPOKEN_CSV_FILE.fullmatch(question)
    pick = _SPOKEN_CSV_PICK.fullmatch(question)
    if not (followup := file or pick):
        return
    if not previous or previous.get('format') != 'csv' or previous.get('attachment_batch'):
        raise ValueError(SOURCE_ERROR)
    old = next((row for row in previous['fields'] if row['label'] == followup['label']), None)
    if old is None or old['state'] == 'found':
        raise ValueError('請回覆最新交件中仍待確認的欄位。')
    new = next(row for row in current['fields'] if row['label'] == followup['label'])
    if pick:
        offered = [option for option in old.get('options', ()) if option['code'] == pick['code']]
        if (old['state'] != 'conflict' or len(offered) != 1 or new['state'] != 'found'
                or any(new[key] != offered[0][key] for key in ('code', 'value', 'reference'))):
            raise ValueError('這個單號或來源已變更，請重新核對上一輪的候選文件。')
    elif current['attachment']['state'] == 'found' and new['state'] == 'found':
        if new['reference'][0] != current['attachment']['matches'][0][0]:
            raise ValueError('指定的補件無法核定這一欄。請核對這份補件的正式單號。')


def capture(db, sid, question, uid, expected_parent=None):
    task = request(question)
    if task is not None:
        root, original, parent = uid, question, None
    else:
        previous = anchor(db, sid, uid) if followup(question) else None
        if previous is None or (expected_parent is not None and previous[0] != expected_parent):
            raise ValueError(SOURCE_ERROR)
        parent, root, original = previous
        task = request(original)
    previous_plan = _parent_plan(db, parent)
    matches = batch = included = None
    files = _attachment_request(question)
    in_batch = len(files) >= 2 or bool(previous_plan and previous_plan.get('attachment_batch') is not None)
    schema = SCHEMA if task.get('partial') or in_batch else min(SCHEMA, PARTIAL_SCHEMA - 1)
    pick = _PICK_ATTACHMENT.fullmatch(question)
    versioned = schema >= ATTACHMENT_CHOICE_SCHEMA
    if pick and (not in_batch or not versioned):
        raise ValueError('請先核對需要選版的附件，再指定這一份文件。')
    if in_batch:
        base = _parent_document_ids(previous_plan)
        retry = _retry_files(previous_plan, files, schema=schema)
        limit = 9 if versioned else 3 if schema >= BATCH_PARTIAL_SCHEMA else 2
        entries = [{'matches': _attachment_matches(db, sid, name, limit)} for name, _ in retry or files]
        batch = {'base': base, 'attachments': entries, 'retry': retry}
        if versioned:
            batch['version_state'] = _version_state(previous_plan, pick)
        included = set(base) | {mid for entry in entries for mid, _ in entry['matches'][:8]}
    elif files:
        matches = _attachment_matches(db, sid, files[0][0])
    plan = _plan(question, root, original, task, _documents(db, sid, task, included), parent, schema=schema,
                 inherited_choices=previous_plan.get('choices', []) if previous_plan else [],
                 file_matches=matches, replacement_state=_replacement_state(previous_plan), batch=batch,
                 competing_state=_competing_state(previous_plan))
    _verify_spoken_followup(question, previous_plan, plan)
    return plan


def _attachment_question(attachment, subject, *, preserve_name=False):
    filename = attachment['name']
    if 'versions' in attachment:
        versions = '、'.join(f'[D{mid}]' for mid, _ in attachment['versions'])
        problem = (f'這段對話有多份「{filename}」。' if attachment['state'] == 'ambiguous' else
                   f'「{filename}」原先選定的附件已無法核對。')
        return problem + (f'請確認要採用的文件版本 {versions}。' if versions else '請提供屬於這項工作的有效版本。')
    if preserve_name and attachment['state'] == 'ambiguous':
        return f'這段對話有多份「{filename}」。請確認保留要採用的版本，再用原檔名接續。'
    return {
        'missing': f'這段對話找不到「{filename}」。請先匯入這份檔案。',
        'ambiguous': f'這段對話有多份「{filename}」。請用不同檔名匯入要採用的版本，再以新檔名接續。',
        'subject': f'「{filename}」無法核對為「{subject}」的現行工作單。請提供這個對象的正式檔案。',
        'kind': f'「{filename}」的正式文件類型與「{attachment["kind"]}」不符。請核對要採用的檔案。',
        'void': f'「{filename}」已作廢或撤回。請提供「{subject}」的有效檔案。',
        'irrelevant': f'「{filename}」沒有這次交件所需的有效欄位資料。請核對要採用的檔案。',
    }[attachment['state']]


def _pending_question(plan):
    if problems := _attachment_issues(plan):
        subject = request(plan['root_request'])['subject']
        preserve_name = plan['schema'] >= BATCH_PARTIAL_SCHEMA and 'attachment_batch' in plan
        notice = plan.get('attachment_batch', {}).get('version_notice')
        questions = [_attachment_question(attachment, subject, preserve_name=preserve_name) for attachment in problems]
        return '\n'.join(filter(None, (notice, *questions)))
    missing_fields = [field for field in plan['fields'] if field['state'] == 'missing']
    missing = ['「' + field['label'] + '」' for field in missing_fields]
    conflicts = [field for field in plan['fields'] if field['state'] == 'conflict']
    conflicting = ['「' + field['label'] + '」' for field in conflicts]
    options = []
    for field in conflicts:
        if group := field.get('competing'):
            summaries = '、'.join(f'{row["value"]}（{row["code"]} · {row["name"]} · D{row["reference"][0]} 第 {row["reference"][1]} 行）'
                                 for row in group['options'])
            options.append(f'「{field["label"]}」有多份更正指向原單 {group["prior"]}：{summaries}。')
        elif candidates := field.get('options'):
            summaries = '、'.join(f'{item["value"]}（{item["code"]}）' for item in candidates[:8])
            if len(candidates) > 8:
                summaries += '等'
            options.append(f'「{field["label"]}」有 {summaries}。')
    detail = ''.join(options)
    issue = plan.get('selection_issue') or ''
    totals = plan.get('totals', [])
    if totals:
        invalid = dict.fromkeys((key, total['unit']) for total in totals for key in total['invalid'])
        labels = {field['key']: field['label'] for field in plan['fields']}
        for key, unit in invalid:
            issue += f'請提供「{labels[key]}」的正式數值及可換算為「{unit}」的單位。'
    for field in plan['fields']:
        if field['state'] == 'replacement_choice_changed':
            codes = '、'.join(field['replacement_codes'])
            issue += f'「{field["label"]}」已選的更正單號 {codes} 來源有變更，請重新核對這一欄。'
        if field['state'] == 'replacement_unverified':
            for collision in field['replacement_issues']:
                codes = collision['prior_codes']
                listed = '、'.join(codes[:8]) + ('等' if len(codes) > 8 else '')
                issue += (f'「{field["label"]}」的更正單號 {collision["code"]} 指向不同原單號（{listed}）。'
                          '請核對這一欄的正式更正。')
    for field in plan['fields']:
        if field['state'] != 'prior_unverified':
            continue
        label = field['label']
        for reason in ('missing', 'ambiguous'):
            codes = [item['code'] for item in field['prior_issues'] if item['state'] == reason]
            if not codes:
                continue
            listed = '、'.join(codes[:8]) + ('等' if len(codes) > 8 else '')
            if reason == 'missing':
                issue += f'請提供「{label}」原單號 {listed} 的有效文件，或核對變更單記載的原單號。'
            else:
                issue += f'「{label}」原單號 {listed} 對應多個核定值，請確認有效原件或正確原單號。'
    uncertain = [f'「{field["label"]}」' for field in plan['fields'] if field['state'] == 'unverified']
    if uncertain:
        issue += '請核對' + '、'.join(uncertain) + '的原值、單號及現行效力。'
    if missing:
        if len(missing) == 1 and not (issue or conflicts) and (code := missing_fields[0].get('withdrawal_code')):
            return f'{missing[0]}已由撤回單號 {code} 撤回，請提供該欄的核定值與正式單號。'
        note = '，並核對' + '、'.join(conflicting) + '要採用的正式版本' if conflicting else ''
        return issue + '請提供包含' + '、'.join(missing) + '原值與正式單號的核定補件' + note + '。' + detail
    if conflicting:
        return issue + '請核對' + '、'.join(conflicting) + '要採用的正式版本與單號。' + detail
    if issue:
        return issue
    if plan['unverified_code'] is not None:
        return '請提供單號 ' + plan['unverified_code'] + ' 的完整核定補件。'
    return None


def _render(format_name, fields, totals):
    if format_name == 'csv':
        stream = StringIO(newline='')
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('field', 'value', 'source'))
        writer.writerows((field['key'], field['value'], field['code']) for field in fields)
        writer.writerows((total['key'], total['value'], total['source']) for total in totals)
        return stream.getvalue().rstrip('\n')
    if format_name == 'json':
        values = {field['key']: {'value': field['value'], 'source': field['code']} for field in fields}
        return json.dumps(values, ensure_ascii=False, separators=(',', ':'))
    values = {field['key']: field['value'] for field in fields}
    values['sources'] = [field['code'] for field in fields]
    return json.dumps(values, ensure_ascii=False, separators=(',', ':'))


def verified_rows(plan):
    partial_batch = plan['schema'] >= BATCH_PARTIAL_SCHEMA and 'attachment_batch' in plan and plan.get('partial')
    if (not partial_batch and _attachment_issues(plan)) or plan['unverified_code'] is not None:
        return None
    excluded = None
    if plan.get('selection_issue'):
        question = plan['request']
        replacement = _PICK_REPLACEMENT.fullmatch(question)
        target = replacement.groupdict() if replacement else _source_pick(question)
        if target is None:
            return None
        subject = request(plan['root_request'])['subject']
        if target.get('condition') or target.get('subject') not in (None, subject):
            return None
        excluded = next((field['key'] for field in plan['fields'] if field['label'] == target['label']), None)
        if excluded is None:
            return None
    fields = [field for field in plan['fields'] if field['state'] == 'found' and field['key'] != excluded]
    totals = [total for total in plan.get('totals', ()) if total['state'] == 'found' and excluded not in total['fields']]
    return fields, totals


def _partial_output(plan):
    if plan.get('partial') is True and (rows := verified_rows(plan)) is not None:
        fields, totals = rows
        if not fields and not totals:
            return None
        return _render(plan.get('format'), fields, totals)
    return None


def output(plan):
    if question := _pending_question(plan):
        if content := _partial_output(plan):
            format_name = plan.get('format', 'json').upper()
            return f'已核對部分（{format_name}）\n{content}\n\n{question}'
        return question
    return _render(plan.get('format'), plan['fields'], plan.get('totals', ()))


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict) or set(receipt) != {'plan'} or not isinstance(receipt['plan'], dict):
        raise ValueError(_INVALID)
    plan = receipt['plan']
    try:
        task = request(plan['root_request'])
        sources = plan['source_docs']
        inherited = plan.get('inherited_choices', [])
        if (not isinstance(inherited, list) or len(inherited) > 8 or
                any(not isinstance(item, dict) or set(item) != {'label', 'value', 'code', 'reference', 'invalidated'}
                    or not all(isinstance(item[key], str) for key in ('label', 'value', 'code'))
                    or type(item['invalidated']) is not bool
                    or not isinstance(item['reference'], list) or len(item['reference']) != 2
                    or any(type(number) is not int or number <= 0 for number in item['reference'])
                    for item in inherited)):
            raise ValueError(_INVALID)
        attachment = plan.get('attachment', {})
        replacement_state = plan.get('replacement_state')
        if (task is None or plan['request'] != question or type(plan['root']) is not int or plan['root'] <= 0
                or type(plan.get('schema')) is not int or not 1 <= plan['schema'] <= SCHEMA
                or (plan['schema'] >= PARTIAL_SCHEMA and task.get('partial') is not True
                    and (plan['schema'] < ATTACHMENT_CHOICE_SCHEMA or 'attachment_batch' not in plan))
                or ('totals' in task and plan['schema'] < 10)
                or (_batch_files(question) and plan['schema'] < 11)
                or (plan['schema'] >= 9 and not _valid_replacement_state(replacement_state))
                or not isinstance(attachment, dict)
                or (plan['schema'] < 5 and (plan['schema'] == 4) != ('format' in task))
                or not isinstance(sources, list) or len(sources) > 8
                or any(not isinstance(source, dict) or set(source) != {'id', 'name', 'sha256', 'text'}
                       or type(source['id']) is not int or source['id'] <= 0 or not isinstance(source['name'], str)
                       or not isinstance(source['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', source['sha256'])
                       or not isinstance(source['text'], str) for source in sources)
                or sum(len(source['text']) for source in sources) > MAX_TEXT_CHARS
                or sorted({source['id'] for source in sources}) != [source['id'] for source in sources]
                or _plan(question, plan['root'], plan['root_request'], task, sources, plan['parent'],
                         schema=plan['schema'], inherited_choices=inherited, file_matches=attachment.get('matches'),
                         replacement_state=replacement_state, batch=plan.get('attachment_batch'),
                         competing_state=plan.get('competing_state')) != plan
                or delivered != output(plan)):
            raise ValueError(_INVALID)
    except (KeyError, TypeError):
        raise ValueError(_INVALID) from None
    return receipt


def saved_replacement_buttons(db, mid):
    plan = _parent_plan(db, mid)
    if plan is not None and plan.get('attachment_batch') and _attachment_issues(plan):
        return []
    if not plan:
        return []
    buttons = []
    groups = [(group['label'], [(group['code'], row) for row in group['candidates'][:8]])
              for group in _replacement_options(plan)]
    groups.extend((field['label'], [(row['code'], row) for row in field['competing']['options']])
                  for field in plan['fields'] if field['state'] == 'conflict' and 'competing' in field)
    for label, options in groups[:8]:
        for code, row in options:
            document, line = row['reference']
            text = f'我確認「{label}」採用文件 D{document} 第 {line} 行的更正單號 {code}。照原來指定的格式交付。'
            button = {'request': text, 'label': label, 'name': row['name'], 'prior': row['prior'],
                      'reference': f'D{document}:{line}'}
            if 'code' in row:
                button.update(code=code, value=row['value'])
            buttons.append(button)
    return buttons


def saved_attachment_buttons(db, mid):
    plan = _parent_plan(db, mid)
    if plan is None or 'attachment_batch' not in plan:
        return []
    buttons = []
    sources = {source['id']: source for source in plan['source_docs']}
    for attachment in _attachment_issues(plan):
        name = attachment['name']
        versions = attachment.get('versions')
        if versions is None and attachment['state'] == 'ambiguous':
            versions = _eligible_versions(attachment, sources, request(plan['root_request']))
        for document, _ in versions or ():
            lines = sources[document]['text'].splitlines()
            preview = next((line.strip() for line in lines[1:] if line.strip()), lines[0])
            buttons.append({'name': name, 'document': str(document), 'preview': preview[:180],
                            'request': f'確認附件「{name}」採用 [D{document}]。照原來指定的格式交付。'})
    return buttons


def saved_file_format(db, mid, context):
    receipt = context.get(FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if not isinstance(plan, dict):
        return None
    attachment = plan.get('attachment')
    fields, totals = plan.get('fields'), plan.get('totals', [])
    if (not isinstance(fields, list) or not fields or not isinstance(totals, list)
            or any(not isinstance(row, dict) or row.get('state') != 'found' for row in (*fields, *totals))
            or plan.get('selection_issue') or plan.get('unverified_code') is not None
            or (attachment is not None and (not isinstance(attachment, dict) or attachment.get('state') != 'found'))):
        return None
    try:
        local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate, 'literal', validate_origin)
    except ValueError:
        return None
    if _attachment_issues(plan):
        return None
    if plan['schema'] < 8:
        changes = plan.get('changes', [])
        if any(_replacement_code_issues([change for change in changes if change['label'] == field['label']])
               for field in fields):
            return None
    return plan.get('format', 'json')


def saved_partial_file(db, mid, context):
    receipt = context.get(FIELD)
    plan = receipt.get('plan') if isinstance(receipt, dict) else None
    if not isinstance(plan, dict) or plan.get('partial') is not True:
        return None
    try:
        local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate, 'literal', validate_origin)
    except ValueError:
        return None
    if _pending_question(plan) and (content := _partial_output(plan)):
        return {'format': plan.get('format', 'json'), 'content': content}
    return None


def validate_origin(db, sid, uid, plan):
    if plan['parent'] is None:
        if plan['root'] != uid or plan['root_request'] != plan['request']:
            raise ValueError(_INVALID)
    elif not followup(plan['request']) or anchor(db, sid, uid) != (plan['parent'], plan['root'], plan['root_request']):
        raise ValueError(_INVALID)
    parent = _parent_plan(db, plan['parent']) if plan['schema'] >= 3 else None
    _verify_spoken_followup(plan['request'], parent, plan)
    if plan['schema'] >= 12 and plan['competing_state'] != _competing_state(parent):
        raise ValueError(_INVALID)
    if plan['schema'] >= 3:
        if (plan['inherited_choices'] != (parent.get('choices', []) if parent else [])
                or plan['schema'] >= 9 and plan['replacement_state'] != _replacement_state(parent)):
            raise ValueError(_INVALID)
    batch = plan.get('attachment_batch')
    if plan['schema'] >= 11:
        files = _attachment_request(plan['request'])
        expected = len(files) >= 2 or bool(parent and parent.get('attachment_batch') is not None)
        if (batch is not None) != expected or (batch is not None and (
            batch['base'] != _parent_document_ids(parent) or batch['retry'] != _retry_files(parent, files, schema=plan['schema'])
        )):
            raise ValueError(_INVALID)
        if batch is not None and plan['schema'] >= ATTACHMENT_CHOICE_SCHEMA:
            if batch['version_state'] != _version_state(parent, _PICK_ATTACHMENT.fullmatch(plan['request'])):
                raise ValueError(_INVALID)
    attachments = batch['attachments'] if batch else []
    if single := plan.get('attachment'):
        attachments = [single]
    for attachment in attachments:
        for mid, digest in attachment['matches']:
            row = db.execute('SELECT session_id,name,sha256 FROM documents WHERE id=?', (mid,)).fetchone()
            if row is not None and tuple(row) != (sid, attachment['name'], digest):
                raise ValueError(_INVALID)
    for snapshot in plan['source_docs']:
        row = db.execute('SELECT session_id,name,sha256,content FROM documents WHERE id=?',
                         (snapshot['id'],)).fetchone()
        if row is not None and tuple(row) != (sid, snapshot['name'], snapshot['sha256'], snapshot['text']):
            raise ValueError(_INVALID)
