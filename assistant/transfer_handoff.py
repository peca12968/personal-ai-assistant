"""Highlight transfer evidence in a source-verified shift handoff."""

import re

from scripts.daily_identifiers import QUOTED

from . import confirmed_source_chat as source


_SPLIT_FIELD = re.compile(
    r'(?:的)?(?:(?P<authority>現行|正式|核定)(?:的)?)?(?:移轉|轉運|調撥)'
    r'(?P<field>前提|條件|去處|目的地|流向)[：:]\s*(?P<value>[^。！？；]{1,100})[。.]?')
_CONDITION = ('前提', '條件')
_HANDOFF = re.compile(r'交班|交接')
_TRANSFER = re.compile(r'轉運|移轉|調撥|移往|去處|目的地|下一站|流向')
_LOCAL_ONLY = re.compile(r'只(?:要|整理|寫|列|說明)[^，。！？；]{0,10}(?:現況|目前|當前)|本地(?:進度|工序)')
_OMIT_MOVE = re.compile(
    r'(?<!不得)(?<!不能)(?:不(?:用|必|需|要)?|勿)(?:再)?(?:提及?|列出?|說明|寫|附上?)'
    r'[^，。！？；]{0,6}(?:下一站|目的地|轉運|移轉|調撥|去處)(?=\s*(?:$|[，。！？；]))')
_DRAFT_FILE = re.compile(r'^(?:非現行|未核(?:准|定)?|已撤回|已作廢|未定稿|舊版)(?:草稿|草案)(?:[.][^.]+)?$')
_DRAFT_HEADER = re.compile(r'(?:建議(?:方案|方式)[，,])?(?:尚未核准|尚未核定|僅供參考)[。.]?')
_ASK_GAP = re.compile(r'(?:缺|不明|待核)[^。！？；]{0,18}(?:提問|追問|詢問|才問)')
_LITERAL_FIELD = re.compile(r'[\w（）()、 \u3000-]{2,100}')
_FIELD_CHANGE = re.compile(r'移轉前提|轉運前提|轉運條件|移轉條件|轉運去處|調撥條件|調撥目的地|目的地|改(?:送|往|至|到)')
_EXCLUDED = re.compile(r'逐字|原話|回顧|歷史|原排|比對|比較|引文|範句|格式化|表格|匯出|下載|JSON|CSV|Markdown', re.I)

LOCAL_GUIDANCE = '只交接本輪要求的現況與本地進度，省略前次的轉運、前提及去處。'
REVIEW_GUIDANCE = (
    '每件一行時併寫同件現況與完成更正。只用同件確定的前提和去處，寫明符合何條件才可送往何處，附對應原行。'
    '無轉運記錄的對象省略此欄；已有紀錄但缺欄，只問該欄。'
    '同條件去處有歧義則保留兩個來源並問去哪；條件相異則各自配對。忽略草案與未具名去處。'
)


def current_only(context):
    if context.get('context_scope') != source.SCOPE or not context[source.FIELD].get('followup'):
        return False
    task = QUOTED.sub('■', source.followup_task(context['current_request']))
    return bool(_HANDOFF.search(task) and _LOCAL_ONLY.search(task) and _OMIT_MOVE.search(task))


def _records(context):
    if (context.get('context_scope') != source.SCOPE
            or any(field in context for field in (source.TABLE_FIELD, source.PROSE_FIELD, source.QUOTE_FIELD))):
        return None
    plan = context[source.FIELD]
    if not (followup := plan.get('followup')) or not followup['scopes']:
        return None
    task = QUOTED.sub('■', source.followup_task(context['current_request']))
    if not _HANDOFF.search(task) or not _TRANSFER.search(task) or _EXCLUDED.search(task):
        return None

    from .confirmed_handoff import subjects

    names = subjects(followup['scopes'], [(f'[更正 #{mid}]', scope, answer)
                                         for mid, _, scope, answer in plan['corrections']])
    if not names or any(name in other for name in names for other in names if name != other):
        return None
    skipped = set()
    drafts = set()
    fields = {}
    ordinary = {}
    disputed = False
    for excerpt in plan['documents']['excerpts']:
        if excerpt['partial_line']:
            return None
        rows = list(source.quote_lines(excerpt))
        drafts_file = _DRAFT_FILE.fullmatch(excerpt['name']) or (rows and _DRAFT_HEADER.fullmatch(rows[0][1]))
        if drafts_file:
            if any(not _DRAFT_HEADER.fullmatch(line)
                   and not any(line.startswith(name) and _SPLIT_FIELD.fullmatch(line[len(name):]) for name in names)
                   for _, line in rows if line.strip()):
                disputed = True
            drafts.update(ref for ref, _ in rows)
            continue
        for ref, line in rows:
            name = next((item for item in names if line.startswith(item)), None)
            field = _SPLIT_FIELD.fullmatch(line[len(name):] if name else line)
            disputed_line = source._UNRESOLVED_RULE.search(line) or QUOTED.search(line)
            if field:
                skipped.add(ref)
                if disputed_line or not field['authority']:
                    disputed = True
                elif name:
                    key = '前提' if field['field'] in _CONDITION else '去處'
                    fields.setdefault(name, []).append((key, field['value'].strip(), ref, excerpt['document_id']))
            elif name and not disputed_line and any(
                    not any(other in line[:rule.start()] for other in names if other != name)
                    for rule in source._TRANSFER_RULE.finditer(line)):
                ordinary.setdefault(name, []).append(ref)
    return task, fields, ordinary, skipped, drafts, disputed


def literal_pairs(context):
    """Bind named field rows and retain a checked partial answer when asked."""
    records = _records(context)
    if records is None or current_only(context):
        return None
    task, fields, ordinary, skipped, drafts, disputed = records
    corrections = context[source.FIELD]['corrections']
    if (not fields or ordinary or disputed or re.search(r'假設|假如|假定|要是|可能|試填', task)
            or any(_FIELD_CHANGE.search(scope) or _FIELD_CHANGE.search(text) for _, _, scope, text in corrections)):
        return None
    pairs = {}
    for name, rows in fields.items():
        if any(not _LITERAL_FIELD.fullmatch(value) for _, value, _, _ in rows):
            return None
        keyed = {row[0]: row for row in rows}
        if len(keyed) != len(rows):
            return None
        condition = keyed.get('前提')
        destination = keyed.get('去處')
        if not condition or not destination:
            if not _ASK_GAP.search(task):
                return None
            field, value, ref, _ = rows[0]
            question = '這件核定的去處是哪裡？' if field == '前提' else '這件移轉前須完成什麼？'
            pairs[name] = [(f'移轉{field}', value, ref), ('待核', question, '')]
            continue
        _, premise, condition_ref, condition_doc = condition
        _, place, place_ref, place_doc = destination
        if condition_doc != place_doc:
            return None
        matched = [(text, f'[更正 #{mid}]') for mid, _, scope, text in corrections
                   if scope.rstrip('？?') in (f'{name}{premise}是否完成', f'{name}的{premise}是否完成')]
        notes = [('前提狀態', *matched[0])] if len(matched) == 1 else []
        pairs[name] = notes + [('轉運', f'若{premise}，才可送往{place}', f'{condition_ref} {place_ref}')]
    return pairs, skipped | drafts


def review(context):
    """Return optional source hints where transfer evidence needs ordinary interpretation."""
    records = _records(context)
    if records is None:
        return None
    _, fields, ordinary, _, _, disputed = records
    if disputed:
        return None
    if (fields or ordinary) and current_only(context):
        return LOCAL_GUIDANCE, {}
    if fields or any(len(refs) > 1 for refs in ordinary.values()):
        rows = {name: [[field, ref] for field, _, ref, _ in entries] for name, entries in fields.items()}
        for name, refs in ordinary.items():
            rows.setdefault(name, []).extend(['前提及去處', ref] for ref in refs)
        return REVIEW_GUIDANCE, rows
    return None
