"""Bind short answers to named missing fields in a saved combined handoff."""
import re

from . import scoped_named_topics
from .context import _instruction_text
from .goal_guidance_sources import standalone_clauses
from .local_answer_receipts import load_context


FIELD = 'scoped_handoff_reply'
METHOD = 'scoped_handoff_question_v1'
SOURCE_METHOD = 'scoped_handoff_source_question_v1'
TABLE_GAP_METHOD = 'scoped_handoff_table_gap_question_v1'
CODE_METHOD = 'scoped_handoff_code_question_v1'
CODE_FINAL_METHOD = 'scoped_handoff_code_final_v1'
FINAL_METHOD = 'scoped_handoff_confirmed_fields_v1'
QUESTION_METHODS = (METHOD, SOURCE_METHOD, TABLE_GAP_METHOD)
DELIVERY_METHODS = (*QUESTION_METHODS, CODE_METHOD, CODE_FINAL_METHOD, FINAL_METHOD)
GUIDANCE = (
    '\nscoped_handoff_reply保存上一則已向使用者提出的單欄問題。承接其中原請求與已核對的各工作來源。'
    '本輪短答只補到指定的工作與欄位。其他工作及其他欄位沿用原有的有效資料。'
    '若有 previous，依各筆 target 套用已補的 reply。資料齊全後直接按原請求的順序和格式交付。'
    '仍有缺欄時，只查問尚缺的一欄。'
)
_MAX_REPLY = 64
_MAX_NAMED_REPLY = 160
_COUNT = r'(?:[0-9０-９]{1,9}|[〇零一二兩三四五六七八九十百千萬]{1,12})'
_QUANTITY = r'(?:份數|件數|數量)'
_LOCATION = r'(?:地點|(?:交接|取件|取貨|交付|存放|收件)(?:位置|地點))'
_CODE = r'(?:(?:核准|授權)(?:編號|代號))'
_REPLY_FIELD = rf'(?:{_QUANTITY}|{_LOCATION}|{_CODE}|封條)'
_NAMED_REPLY = re.compile(
    r'(?:補答[：:]\s*)?「(?P<title>[^「」\r\n]{2,48})」\s*的\s*'
    rf'(?P<field>「{_REPLY_FIELD}」|{_REPLY_FIELD})\s*(?P<rest>[^\r\n]*)')
_REPLY_ASSERTION = re.compile(r'(?:確認|確定|正式定)(?:為|在|是)\s*(?P<value>「[^「」\r\n]+」|[^「」\r\n]+)')
_SHORT_CODE = re.compile(r'[A-Za-z]{1,8}-[0-9]{1,12}')
_CODE_MENTION = re.compile(rf'(?<![A-Za-z0-9-]){_SHORT_CODE.pattern}(?![A-Za-z0-9-])')
_ASK = r'(?:請(?:補上|提供|確認|問)(?:一下)?[ \t]*)?'
_QUERY_END = r'(?:(?:是|要填)(?:多少|什麼)|(?:在)?哪(?:裡|兒)|是幾(?:份|件)|為何)?[。？?]'
_PLACE = re.compile(r'[\u3400-\u9fff]{1,30}(?:[ \t]+[A-Za-z0-9][A-Za-z0-9_-]{0,23})?')
_PLACE_MARK = re.compile(r'場|室|區|門|架|櫃|箱|樓|層|窗|台|廳|側|桌|站|房|所|倉|口')
_PLACE_END = re.compile(r'[場室區門架櫃箱樓層窗台廳側桌站房所倉口旁邊前後左右]$')
_NONFINAL = re.compile(r'不|沒|待|或|暫|先|可能|大概|假設|如果|請|需要|等等|改成|照舊')
_ASK_MISSING = re.compile(r'缺[^。！？?!\r\n]{0,28}只問')
_NEGATED_ASK = re.compile(r'(?:不必|不用|不要|別|無需|毋須|不只|不僅)[^。！？?!\r\n]{0,28}(?:只問|逐欄(?:追問|詢問|補問))')
_SEQUENTIAL = re.compile(r'逐欄(?:追問|詢問|補問)|(?:每|一)次只問(?:一|一個|一項|一個缺)欄|先只問(?:一|下一)欄')
_FIELD_ORDER = re.compile(r'(?:先|首先)(?:問|追問|確認)[^。！？?!\r\n]{1,70}(?:再|接著|然後|才)(?:問|追問|確認)')
_MAX_FIELDS = 6
_COLUMNS = re.compile(r'「([^「」\r\n]{1,180})」')
_PIPE = re.compile(r'[｜|]')
_MISSING = {'?', '？', '缺', '缺少', '待確認', '未確認', '待定'}
_NUMERIC_OUTPUT = re.compile(r'(?:^|[。；;，,、])\s*(?:請\s*)?(份數|件數|數量)(?:都|一律)?(?:用|以|使用)'
                             r'(?:阿拉伯)?數字(?:表示)?\s*(?=$|[。！；;，,、])')
_QUANTITY_STYLE_OVERRIDE = re.compile(r'(?:份數|件數|數量)[^。；;，,、]{0,24}(?:國字|中文數字|附單位|加單位|原樣|照抄)')
_STRICT_ROWS = re.compile(r'(?:^|[。；;，,、])\s*(?:欄位)?(?:齊全後[，,]?)?\s*(?:只|僅)(?:回覆?|交付?|輸出|列出)'
                          r'\s*([二兩三四2-4])\s*行')
_FIELD_NAMES = rf'(?:{_QUANTITY}|{_LOCATION})'
_FIELD_JOIN = re.compile(r'\s*(?:以及|及|與|和|、)\s*')
_OPEN_GAP = re.compile(rf'(?P<fields>{_FIELD_NAMES}(?:{_FIELD_JOIN.pattern}{_FIELD_NAMES})*)\s*'
                       r'(?:仍|尚|還)?(?:未(?:確認|定案|定)|沒有確認|沒確認|待(?:確認|核定|定案)|(?P<unshared>未通知))')
_NONCURRENT_NOTE = re.compile(r'假設|假如|如果|舉例|例如|範例|提案|草稿|引述|轉述|曾經|當時|之前')
_POSSIBLE_PLACE = re.compile(_LOCATION + r'|交到|放在|設在|存放|點交|[場室區門架櫃樓層窗廳側桌站房倉口]')
_CARRY = re.compile(r'沿用(?:原資料|原定資料|已確認資料)|照原定|照舊|(?:原|原有|原定)資料(?:照舊|不變)|'
                    r'[二兩三四2-4](?:件|份|項|張)(?:一起|一併)交(?:件|付)?|(?:若|如果|只要)?有缺欄(?:時)?')
_FORMAT_CLAUSE = re.compile(r'(?:欄位)?(?:齊全|補齊)後(?:只|僅)(?:回覆?|交付?|輸出|列出)'
                            r'\s*[二兩三四2-4]\s*行[：:]?\s*「[^「」\r\n]{1,180}」')
_ALL_COMMAS = re.compile(r'\s*')
_ONLY_MISSING_CODE = re.compile(r'(?:先)?只問(?:還)?缺(?:少)?的(?:那|這)?一(?:欄|項)')
_EARLY_DELIVERY = re.compile(r'先(?:說|列|回覆|提供|交付|交出|回答|呈現)|先把[^。！？]{0,32}(?:交|列出|回答)')
_PENDING_CODE = re.compile(rf'(?:目前|現在)?(?P<field>{_CODE})\s*(?:仍|尚|還)?(?:未(?:確認|提供|定案)|沒有確認|沒確認|待確認)')
_BEFORE_CODE_QUESTION = re.compile(r'[ \t]*請(?:補上|提供|確認|問)')
_REVISED_DELIVERY = re.compile(r'^\s*(?:\*\*)?(?:修正|更正)後的(?:交付|交接|交件)說明[：:](?:\*\*)?\s*$', re.M)
_MULTIPLE_OUTPUTS = re.compile(r'並列|保留原答|原答照錄|原始說法|草稿和定稿|比對前後|比較(?:前後|修正前)')


def _target(text, topics, *, local_table=False):
    if not isinstance(text, str) or len(text) > 180:
        return None
    for topic in topics:
        title = topic['title']
        name = '(?:「' + re.escape(title) + '」|' + re.escape(title) + ')'
        labels = _QUANTITY + '|' + _LOCATION + '|' + _CODE + ('|封條' if local_table else '')
        field = r'(?:「(?P<field>' + labels + r')」|(?P<bare>' + labels + r'))'
        if match := re.fullmatch(_ASK + name + r'(?:的)?' + field + _QUERY_END, text.strip()):
            return title, match['field'] or match['bare']
    return None


def _value(question, field):
    text = question.strip().removesuffix('。').removesuffix('.').rstrip()
    if not text or len(text) > _MAX_REPLY:
        return None
    if re.fullmatch(_QUANTITY, field):
        unit = {'份數': '份', '件數': '件', '數量': '[份件]'}.get(field)
        return text if re.fullmatch(_COUNT + r'[ \t]*' + unit, text) else None
    if re.fullmatch(_CODE, field) or field == '封條':
        return text if _SHORT_CODE.fullmatch(text) else None
    if (re.fullmatch(_LOCATION, field) and _PLACE.fullmatch(text) and _PLACE_MARK.search(text)
            and not _NONFINAL.search(text)):
        return text
    return None


def _target_value(question, title, field):
    text = question.strip().removesuffix('。').removesuffix('.').rstrip()
    if not (named := _NAMED_REPLY.fullmatch(text)):
        return _value(question, field)
    if named['title'] != title or named['field'].removeprefix('「').removesuffix('」') != field:
        return None
    if confirmed := _REPLY_ASSERTION.fullmatch(named['rest']):
        value = _value(confirmed['value'].removeprefix('「').removesuffix('」'), field)
        if value and (not re.fullmatch(_LOCATION, field) or _PLACE_END.search(value.split()[0])):
            return value
    return None


def _layout(context):
    request = context.get('current_request', '')
    scope = context.get(scoped_named_topics.FIELD)
    if not isinstance(scope, dict) or not isinstance(request, str) or context.get('image_inputs'):
        return None
    visible = _instruction_text(request, mask_unclosed=True)
    sequential = bool(_SEQUENTIAL.search(visible))
    if (not (_ASK_MISSING.search(visible) or sequential) or _NEGATED_ASK.search(visible) or _FIELD_ORDER.search(visible)
            or scoped_named_topics.source_texts(request, scope) is None):
        return None
    templates = [[name.strip() for name in _PIPE.split(text)]
                 for text in _COLUMNS.findall(request) if _PIPE.search(text)]
    if len(templates) != 1:
        return None
    fields = templates[0]
    topics = [row['title'] for row in scope['topics']]
    if (len(topics) < 2 or not 2 <= len(fields) <= 8 or not all(fields) or len(set(fields)) != len(fields)
            or fields[0] not in ('完整名稱', '工作名稱', '名稱')):
        return None
    return topics, fields[1:], sequential and all(topic['status'] == 'found' for topic in scope['topics'])


def opening_guidance(context):
    if (layout := _layout(context)) and layout[2]:
        return ('\n先依各個工作自己的來源逐欄核對。若至少一欄缺資料，所有缺欄都輸出為內部清單。'
                '每欄一行「缺欄｜實際工作名稱｜實際欄名」，列出首欄及後續缺欄。'
                '用清單格式回報，程式會轉成使用者要求的逐欄追問。全部齊全時依使用者原格式回覆。')
    return ''


def scoped_guidance(context):
    if context.get(scoped_named_topics.FIELD, {}).get('version') == 2:
        return scoped_named_topics.REVISION_GUIDANCE
    guidance = opening_guidance(context)
    return scoped_named_topics.SOURCE_GUIDANCE + guidance if guidance else scoped_named_topics.GUIDANCE


def reply_guidance(context):
    snapshot = context.get(FIELD, {})
    if not re.fullmatch(_CODE, snapshot.get('target', {}).get('field', '')):
        return GUIDANCE
    return (GUIDANCE + '\n以原請求的自然語句完成交接。逐件說目前可交或暫緩的內容，包含未補答的工作與已定交件地點。'
            '本輪編號只補同一件的指定欄位。實際公開、寄送或外部查驗仍須有各自的來源。'
            '已上架、已核定等先前完成的前提，照原資料列為已完成。本次交付屬於另一個動作。'
            '只有原規則要求先交另一件時，才把本次兩份的交付排先後。'
            '要求核對或檢驗編號時，收到編號後仍需做原規則要求的查驗，完成後才可交付。')


def _missing_fields(context, raw, *, table_gap=False):
    if not isinstance(raw, str) or not 1 <= len(raw) <= 4096 or (layout := _layout(context)) is None:
        return None
    topics, fields, sequential = layout
    rows = [[value.strip() for value in _PIPE.split(line)] for line in raw.strip().splitlines()]
    if sequential and all(len(row) == 3 and row[0] == '缺欄' for row in rows):
        if table_gap:
            return None
        reported = {(title, field) for _, title, field in rows}
        if len(reported) != len(rows) or any(title not in topics or field not in fields for title, field in reported):
            return None
    else:
        if (len(rows) != len(topics) or {row[0] for row in rows} != set(topics)
                or any(len(row) != len(fields) + 1 or not all(row) for row in rows)):
            return None
        if table_gap and not (sequential and any('缺欄' in row[1:] for row in rows)):
            return None
        missing = _MISSING | {'缺欄'} if table_gap else _MISSING
        reported = {(row[0], field) for row in rows for field, value in zip(fields, row[1:]) if value in missing}
    if (not 1 <= len(reported) <= (_MAX_FIELDS if sequential else 1)
            or any(not re.fullmatch(_QUANTITY + '|' + _LOCATION, field) for _, field in reported)):
        return None
    return [{'title': title, 'field': field} for title in topics for field in fields if (title, field) in reported]


def _ask(target):
    return f'請補上「{target["title"]}」的「{target["field"]}」。'


def clarify_from_output(context, raw):
    """Honor an explicit ask-first instruction using the requested work and column order."""
    missing = _missing_fields(context, raw)
    return _ask(missing[0]) if missing else None


def _pending_code_target(context, raw):
    request = context.get('current_request')
    scope = context.get(scoped_named_topics.FIELD)
    if (context.get('image_inputs') or not isinstance(raw, str) or not 1 <= len(raw) <= 4096
            or not isinstance(request, str) or scoped_named_topics.source_texts(request, scope) is None
            or len(scope['topics']) < 2 or _layout(context) is not None):
        return None
    clauses = standalone_clauses(raw, comma_before=_BEFORE_CODE_QUESTION)
    if not clauses or any(inquiry or re.search(r'請|(?:可否|能否)(?:補|提供|確認)', text)
                          for _, text, inquiry in clauses[:-1]):
        return None
    target = _target(raw[clauses[-1][0]:].strip(), scope['topics'])
    if target is None or not re.fullmatch(_CODE, target[1]):
        return None
    title, field = target
    for topic in scope['topics']:
        if topic['title'] != title or topic['status'] != 'found' or not topic['sources']:
            continue
        latest = topic['sources'][-1]['content']
        if _NONCURRENT_NOTE.search(_instruction_text(latest, mask_unclosed=True)):
            return None
        parts = standalone_clauses(latest, comma_before=_ALL_COMMAS)
        if parts and not parts[-1][2] and (status := _PENDING_CODE.fullmatch(parts[-1][1])) and status['field'] == field:
            return target
    return None


def _code_question(context, raw):
    request = context.get('current_request')
    if not isinstance(request, str):
        return None
    visible = _instruction_text(request, mask_unclosed=True)
    if (not _ONLY_MISSING_CODE.search(visible) or _NEGATED_ASK.search(visible) or _EARLY_DELIVERY.search(visible)
            or (target := _pending_code_target(context, raw)) is None):
        return None
    question = _ask({'title': target[0], 'field': target[1]})
    return question if question != raw else None


def _code_final_section(context, raw):
    """Use an explicit model-corrected final section when it still covers both works."""
    snapshot = context.get(FIELD)
    question = context.get('current_request')
    if (context.get('image_inputs') or not isinstance(raw, str) or not 1 <= len(raw) <= 4096
            or source_texts(question, snapshot) is None or snapshot['version'] != 1
            or not re.fullmatch(_CODE, snapshot['target']['field'])):
        return None
    request = _instruction_text(snapshot['parent']['request'], mask_unclosed=True)
    if _MULTIPLE_OUTPUTS.search(request):
        return None
    revisions = list(_REVISED_DELIVERY.finditer(raw))
    if len(revisions) != 1:
        return None
    marker = revisions[0]
    initial = raw[:marker.start()].strip()
    final = raw[marker.end():].strip()
    if not initial or not final or snapshot['reply'] not in set(_CODE_MENTION.findall(final)):
        return None
    for topic in snapshot['scope']['topics']:
        title = re.escape(topic['title'])
        if not re.search(rf'「{title}」|\*\*{title}\*\*|^\s*(?:[-*]\s+)?{title}\s*[：:]', final, re.M):
            return None
    if not set(_CODE_MENTION.findall(initial)) <= set(_CODE_MENTION.findall(final)):
        return None
    return final


def _source_adjusted_fields(context, raw, *, table_gap=False):
    """Add explicitly unresolved fields from the latest scoped user notes."""
    if (reported := _missing_fields(context, raw, table_gap=table_gap)) is None:
        return None
    titles, fields, sequential = _layout(context)
    if not sequential:
        return None
    request = context['current_request']
    if not _explicit_sequence_request(request, titles):
        return None
    targets = {(item['title'], item['field']) for item in reported}
    scope = context[scoped_named_topics.FIELD]
    for topic in scope['topics']:
        if not topic['sources']:
            continue
        latest = topic['sources'][-1]['content']
        if _NONCURRENT_NOTE.search(_instruction_text(latest, mask_unclosed=True)):
            continue
        for start, clause, question in reversed(standalone_clauses(latest, comma_before=_ALL_COMMAS)):
            if question or not (gap := _OPEN_GAP.fullmatch(clause)):
                break
            candidates = set(_FIELD_JOIN.split(gap['fields'])) & set(fields)
            if gap['unshared']:
                earlier = [row['content'] for row in topic['sources'][:-1]] + [latest[:start]]
                if any(_POSSIBLE_PLACE.search(text.replace(f'「{topic["title"]}」', '')) for text in earlier):
                    continue
                candidates = {field for field in candidates if re.fullmatch(_LOCATION, field)}
            targets.update((topic['title'], field) for field in candidates)
    if not len(reported) < len(targets) <= _MAX_FIELDS:
        return None
    return [{'title': title, 'field': field} for title in titles for field in fields if (title, field) in targets]


def _explicit_sequence_request(request, titles):
    returns = {f'{verb}「{title}」' for verb in ('回到', '返回', '切回') for title in titles}
    return all(not question and (clause in returns or _CARRY.fullmatch(clause) or _SEQUENTIAL.fullmatch(clause)
                                 or _FORMAT_CLAUSE.fullmatch(clause) or _NUMERIC_OUTPUT.fullmatch(clause))
               for _, clause, question in standalone_clauses(request, comma_before=_ALL_COMMAS))


def _table_gap_fields(context, raw):
    return _source_adjusted_fields(context, raw, table_gap=True) or _missing_fields(context, raw, table_gap=True)


def capture(db, sid, question, uid, *, depth=0):
    if depth >= _MAX_FIELDS:
        return None
    if not 1 <= len(question.strip()) <= _MAX_NAMED_REPLY or any(mark in question for mark in ('?', '？', '\n', '\r')):
        return None
    rows = db.execute('''SELECT m.id,m.content,c.payload,r.user_message_id,u.content
        FROM messages m JOIN answer_contexts c ON m.id=c.message_id
        JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id AND r.status='succeeded'
        JOIN messages u ON u.id=r.user_message_id AND u.session_id=m.session_id AND u.role='user'
        WHERE m.id=(SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1)
        AND m.role='assistant' LIMIT 2''', (sid, uid)).fetchall()
    if len(rows) != 1:
        return None
    mid, asked, raw, question_id, request = rows[0]
    context = load_context(raw)
    if not isinstance(context, dict) or context.get('current_request') != request or not 0 < question_id < mid < uid:
        return None
    parent = {'answer_id': mid, 'user_id': question_id, 'request': request, 'question': asked}
    if context.get('answer_origin') == 'local_tool':
        from . import scoped_handoff_table

        prior = context.get(FIELD)
        if prior is None and context.get(scoped_handoff_table.FIELD) is True:
            scope = context.get(scoped_named_topics.FIELD)
            table = scoped_handoff_table.plan(request, scope)
            if not table or not table[3] or asked != _ask(table[3][0]):
                return None
            scoped_named_topics.validate_saved(db, mid, context)
            scoped_handoff_table.validate_saved(db, mid, context)
            opening = {**parent, scoped_handoff_table.FIELD: True}
            return _sequence_reply(question, parent, opening, scope, table[3], [])
        if (source_texts(request, prior) is None or next_question(context) != asked
                or capture(db, sid, request, question_id, depth=depth + 1) != prior):
            return None
        previous = [*prior['previous'], {'answer_id': mid, 'user_id': question_id,
                                         'target': prior['target'], 'reply': prior['reply']}]
        return _sequence_reply(question, parent, prior['opening'], prior['scope'], prior['pending'], previous)
    if context.get('answer_origin') != 'model':
        return None
    scope = context.get(scoped_named_topics.FIELD)
    if scoped_named_topics.source_texts(request, scope) is None or len(scope['topics']) < 2:
        return None
    target = _target(asked, scope['topics']) or _pending_code_target(context, asked)
    if target is None or (value := _target_value(question, *target)) is None:
        return None
    scoped_named_topics.validate_saved(db, mid, context)
    title, field = target
    if _SEQUENTIAL.search(_instruction_text(request, mask_unclosed=True)):
        from .response_delivery import read_db

        delivery = read_db(db, mid)
        if delivery and delivery['method'] in QUESTION_METHODS:
            method, raw_answer = delivery['method'], delivery['raw_answer']
            opening = parent
            if method == TABLE_GAP_METHOD:
                pending = _table_gap_fields(context, raw_answer)
                opening = {**parent, 'table_gap': True}
            elif method == SOURCE_METHOD:
                pending = _source_adjusted_fields(context, raw_answer)
            else:
                pending = _missing_fields(context, raw_answer)
            if pending and len(pending) > 1:
                return _sequence_reply(question, parent, opening, scope, pending, [])
    return {'version': 1, 'parent': parent,
            'target': {'title': title, 'field': field}, 'scope': scope, 'reply': value}


def _sequence_reply(question, parent, opening, scope, pending, previous):
    target = pending[len(previous)]
    value = _target_value(question, target['title'], target['field'])
    if value is None or parent['question'] != _ask(target):
        return None
    from . import scoped_handoff_table

    if opening.get(scoped_handoff_table.FIELD) and scoped_handoff_table.verified_value(value, target['field']) is None:
        return None
    return {'version': 2, 'parent': parent, 'opening': opening, 'scope': scope, 'pending': pending,
            'previous': previous, 'target': target, 'reply': value}


def next_question(context):
    snapshot = context.get(FIELD)
    if (not isinstance(snapshot, dict) or snapshot.get('version') != 2 or context.get('image_inputs')
            or source_texts(context.get('current_request'), snapshot) is None):
        return None
    index = len(snapshot['previous']) + 1
    return _ask(snapshot['pending'][index]) if index < len(snapshot['pending']) else None


def _delivery_value(record, numeric_fields):
    field, value = record['target']['field'], record['reply']
    if not re.fullmatch(_QUANTITY, field):
        return value
    if field not in numeric_fields and '數量' not in numeric_fields:
        return None
    from .document_calculation import _NUMBER, _number

    count = value[:-1].strip().replace('〇', '零')
    if re.fullmatch(r'[0-9０-９]+', count):
        return str(int(count))
    if re.fullmatch(_NUMBER, count):
        return str(int(_number(count)))
    return None


def _strict_handoff_rows(request, count):
    visible = _instruction_text(request, mask_unclosed=True)
    counts = {'二': 2, '兩': 2, '三': 3, '四': 4, '2': 2, '3': 3, '4': 4}
    return {counts[value] for value in _STRICT_ROWS.findall(visible)} == {count}


def _final_table(context):
    snapshot = context.get(FIELD)
    if (context.get('image_inputs') or source_texts(context.get('current_request'), snapshot) is None
            or snapshot['version'] != 2
            or len(snapshot['previous']) + 1 != len(snapshot['pending'])):
        return None
    request = snapshot['opening']['request']
    layout = _layout({'current_request': request, scoped_named_topics.FIELD: snapshot['scope']})
    if not layout:
        return None
    topics, fields, _ = layout
    visible = _instruction_text(request, mask_unclosed=True)
    numeric_fields = _NUMERIC_OUTPUT.findall(visible) if not _QUANTITY_STYLE_OVERRIDE.search(visible) else ()
    updates = {}
    for record in [*snapshot['previous'], snapshot]:
        target = record['target']
        value = _delivery_value(record, numeric_fields)
        if value is None or target['title'] not in topics or target['field'] not in fields:
            return None
        updates[target['title'], target['field']] = value
    strict = _strict_handoff_rows(request, len(topics))
    missing = _MISSING | {'缺欄'} if snapshot['opening'].get('table_gap') else _MISSING
    return topics, fields, updates, strict, missing


def _table_rows(raw, topics, fields):
    if not isinstance(raw, str) or not 1 <= len(raw) <= 4096:
        return None
    rows = []
    titles = set()
    for line in raw.splitlines(keepends=True):
        body = line.rstrip('\r\n')
        cells = re.split(r'([｜|])', body)
        title = cells[0].strip()
        if title not in topics or title in titles or len(cells) != 2 * len(fields) + 1:
            return None
        titles.add(title)
        rows.append((title, cells, line[len(body):]))
    return rows if titles == set(topics) else None


def verified_final_output(context, raw):
    """Apply only recorded user supplements to an intact final table."""
    if (plan := _final_table(context)) is None:
        return None
    topics, fields, updates, _, missing = plan
    if (rows := _table_rows(raw, topics, fields)) is None:
        return None
    output = []
    for title, cells, ending in rows:
        for index, field in enumerate(fields, start=1):
            slot = 2 * index
            old = cells[slot].strip()
            if not old:
                return None
            known = updates.get((title, field))
            if known is None:
                if old in missing:
                    return None
                continue
            if re.fullmatch(_QUANTITY, field) and old not in missing:
                if not re.fullmatch(r'[0-9０-９]+', old):
                    return None
                if int(old) == int(known):
                    continue
            if old != known:
                cells[slot] = re.sub(r'^([ \t]*).*?([ \t]*)$', lambda match: match[1] + known + match[2], cells[slot])
        output.append(''.join(cells) + ending)
    delivered = ''.join(output)
    return delivered if delivered != raw else None


def invalid_final_output(context, answer):
    if (plan := _final_table(context)) is None or not plan[3]:
        return False
    topics, fields, _, _, missing = plan
    rows = _table_rows(answer, topics, fields)
    return rows is None or any(not cell.strip() or cell.strip() in missing
                               for _, cells, _ in rows for cell in cells[2::2])


def format_delivery(context, raw):
    for method in (TABLE_GAP_METHOD, SOURCE_METHOD, METHOD, CODE_METHOD, CODE_FINAL_METHOD, FINAL_METHOD):
        if answer := replay_delivery(context, raw, method):
            return answer, method


def replay_delivery(context, raw, method):
    if method == TABLE_GAP_METHOD:
        missing = _table_gap_fields(context, raw)
        return _ask(missing[0]) if missing else None
    if method == SOURCE_METHOD:
        missing = _source_adjusted_fields(context, raw)
        return _ask(missing[0]) if missing else None
    if method == METHOD:
        return clarify_from_output(context, raw)
    if method == CODE_METHOD:
        return _code_question(context, raw)
    if method == CODE_FINAL_METHOD:
        return _code_final_section(context, raw)
    if method == FINAL_METHOD:
        return verified_final_output(context, raw)


def reference(store, sid, question, tail, exclude_id=None):
    if not tail or (exclude_id is None and tail['role'] != 'assistant'):
        return None
    with store.connect() as db:
        return capture(db, sid, question, exclude_id or tail['message_id'] + 1)


def source_texts(question, snapshot):
    if not isinstance(question, str) or not isinstance(snapshot, dict) or snapshot.get('version') not in (1, 2):
        return None
    parent, target = snapshot.get('parent'), snapshot.get('target')
    if not isinstance(parent, dict) or not isinstance(target, dict) or not isinstance(target.get('field'), str):
        return None
    scope = snapshot.get('scope')
    if snapshot['version'] == 2:
        return _sequence_texts(question, snapshot, parent, target, scope)
    texts = scoped_named_topics.source_texts(parent.get('request'), scope)
    if (texts is None or (value := _target_value(question, target.get('title'), target['field'])) is None
            or snapshot.get('reply') != value):
        return None
    asked = parent.get('question', '')
    observed = (_target(asked, scope['topics'])
                or _pending_code_target({'current_request': parent['request'], scoped_named_topics.FIELD: scope}, asked))
    if observed != (target.get('title'), target['field']):
        return None
    return [parent['request'], parent['question'], *texts]


def _sequence_texts(question, snapshot, parent, target, scope):
    from . import scoped_handoff_table

    opening, pending, previous = (snapshot.get(key) for key in ('opening', 'pending', 'previous'))
    if (not isinstance(opening, dict) or not isinstance(pending, list) or not isinstance(previous, list)
            or not 0 <= len(previous) < len(pending) <= _MAX_FIELDS
            or (len(pending) == 1 and opening.get(scoped_handoff_table.FIELD) is not True)):
        return None
    texts = scoped_named_topics.source_texts(opening.get('request'), scope)
    if texts is None or any(not isinstance(item, dict) for item in (*pending, *previous)):
        return None
    local_table = opening.get(scoped_handoff_table.FIELD) is True
    value = _target_value(question, target.get('title'), target['field'])
    if (value is None or value != snapshot.get('reply')
            or _target(opening.get('question'), scope['topics'], local_table=local_table)
            != (pending[0].get('title'), pending[0].get('field'))
            or target != pending[len(previous)] or _target(parent.get('question'), scope['topics'], local_table=local_table)
            != (target.get('title'), target['field'])):
        return None
    if not all(isinstance(item.get('title'), str) and isinstance(item.get('field'), str) for item in pending):
        return None
    replies = []
    for item, expected in zip(previous, pending):
        reply = item.get('reply')
        if item.get('target') != expected or not isinstance(reply, str) or _value(reply, expected['field']) != reply:
            return None
        replies.append(reply)
    return [opening['request'], opening['question'], *texts, *replies]


def settled_replies(db, sid, first, before):
    rows = db.execute('''SELECT r.user_message_id,u.content,r.context_json
        FROM answer_runs r JOIN messages u ON u.id=r.user_message_id AND u.session_id=r.session_id AND u.role='user'
        WHERE r.session_id=? AND r.status='succeeded' AND u.id>=? AND u.id<? AND r.answer_message_id<?
        AND instr(r.context_json, '"scoped_handoff_reply"')>0''', (sid, first, before, before))
    replies = {}
    for mid, content, raw in rows:
        context = load_context(raw)
        snapshot = context.get(FIELD) if isinstance(context, dict) else None
        if source_texts(content, snapshot) is not None:
            replies[mid] = {**snapshot['target'], 'reply': snapshot['reply']}
    return replies


def settled_targets(db, sid, first, before):
    return {mid: reply['title'] for mid, reply in settled_replies(db, sid, first, before).items()}


def validate_origin(db, sid, uid, context):
    if (observed := capture(db, sid, context['current_request'], uid)) is None or observed != context[FIELD]:
        raise ValueError('補答與保存的交件要求或缺欄問題不符。')


def validate_saved(db, mid, context):
    row = db.execute('''SELECT r.session_id,r.user_message_id,u.content,r.context_json,a.content
        FROM answer_runs r JOIN messages u ON u.id=r.user_message_id AND u.session_id=r.session_id AND u.role='user'
        JOIN messages a ON a.id=r.answer_message_id AND a.session_id=r.session_id AND a.role='assistant'
        WHERE r.answer_message_id=? AND r.status='succeeded' LIMIT 2''', (mid,)).fetchall()
    if len(row) != 1:
        raise ValueError('補答缺少已完成的原流程。')
    sid, uid, question, raw, answer = row[0]
    initial = load_context(raw)
    if (uid >= mid or context['current_request'] != question or not isinstance(initial, dict)
            or initial.get(FIELD) != context[FIELD]):
        raise ValueError('補答與已完成的原流程不符。')
    validate_origin(db, sid, uid, context)
    if (expected := next_question(context)) is not None and (
            context.get('answer_origin') != 'local_tool' or expected != answer):
        raise ValueError('下一個缺欄問題與保存的補答不符。')
