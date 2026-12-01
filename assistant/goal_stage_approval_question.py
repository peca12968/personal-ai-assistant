"""Resolve approval questions and exact JSON delivery from verified stage fields."""

import hashlib
import json
import re

from . import artifacts, goal_artifact_manifest, goal_document_prerequisites as approvals, goal_guidance_sources, goal_reply_sources
from . import goal_draft_gates, goal_draft_rows, goal_stage_field_sources, goal_stage_files
from .acceptance import strict_json


MARK = 'fresh_stage_pending_v1'
DELIVERY_MARK = 'fresh_stage_verified_json_v1'
_FIELD = r'[\w -]{1,40}'
_JOIN = r'\s*(?:與|及|和|、)\s*'
_LITERAL = re.compile(r'[\w .:/+-]{1,180}')
_UNDECIDED = re.compile(r'或|待定|待補|待核|待確認|尚未|尚待|可能|暫定|暫緩|未定|未決|未核|未確認|未安排|撤回|取消|另議|如果|否則|不適用')
_TITLE = re.compile(r'整理[\u3400-\u9fff]{2,30}')
_TITLE_RULE = re.compile(r'先|後|須|必|不要|只|僅|並|改|如|等待|如果|不得|禁止|請|再|之後|然後|但|排除|除外|至少|至多')
_ASK = re.compile(rf'一次只追問一個仍缺的核定欄位(?:[，,]\s*先問(?P<first>{_FIELD}))?')
_FORMAT = {'JSON 各欄直接填值', *goal_stage_field_sources.REQUESTS}
_TOOLS = {goal_stage_files.TOOL, goal_stage_files.SUPPLEMENT, 'ask'}


def _objective(text, layout, names, adopted_fields):
    clauses = goal_guidance_sources.standalone_clauses(text)
    source_fields = [name for name in layout['fields'] if name not in names]
    for index, (_, clause, inquiry) in enumerate(clauses):
        if inquiry:
            return False
        if clause in _FORMAT or goal_stage_field_sources._source_directive(clause):
            continue
        if match := approvals._STAGE_CONFIRMATION.fullmatch(clause):
            fields = tuple(goal_draft_gates._fields((match['fields'] + '核定後才可交付',)))
            if fields and all(not field.subject and field.name in names for field in fields):
                continue
            return False
        if index == 0 and _TITLE.fullmatch(clause) and not _TITLE_RULE.search(clause):
            continue
        if clause in (f'只交付「{layout["filename"]}」', f'交付「{layout["filename"]}」'):
            continue
        if (match := goal_stage_files._QUOTED_FIELDS.fullmatch(clause)) and re.findall(
                r'「([^」]+)」', match['fields']) == layout['fields']:
            continue
        if clause.endswith('沿用已查讀的對應檔案'):
            listed = re.split(_JOIN, clause.removesuffix('沿用已查讀的對應檔案').strip())
            if listed == source_fields:
                continue
        if match := _ASK.fullmatch(clause):
            first = match['first']
            if first is None or first in names and (first == names[0] or first in adopted_fields):
                continue
        return False
    return bool(clauses)


def _pure_updates(goal, fields):
    names = '|'.join(re.escape(field.name) for field in fields)
    target = rf'(?:「(?:{names})」|{names})'
    scope = r'(?:(?:本階段|本次)\s*)?'
    use = re.compile(rf'{scope}{target}\s*(?:已(?:正式)?|正式)?(?:核定為|確認為)\s*(?P<code>[\w./-]+)')
    withdraw = re.compile(rf'{scope}撤回\s*{scope}{target}\s*的(?:正式)?(?:核定|確認)')
    changes = []
    for row in goal.get('guidance_sources', ()):
        raw = goal_guidance_sources.note(row['content'], row['steps_seen'], row['recorded_at'])
        changes.append((row['notes_start'], raw, row['content'], None))
    for row in goal.get('reply_sources', ()):
        raw = goal_reply_sources.note(row['question'], row['answer'])
        changes.append((row['notes_start'], raw, row['answer'], row['question']))
    cursor = 0
    for offset, raw, text, asked in sorted(changes):
        if offset != cursor or goal['notes'][cursor:cursor + len(raw)] != raw:
            return False
        cursor += len(raw)
        clauses = goal_guidance_sources.standalone_clauses(text)
        if not clauses:
            return False
        for _, clause, inquiry in clauses:
            if inquiry:
                return False
            if withdraw.fullmatch(clause):
                continue
            if (match := use.fullmatch(clause)) and approvals._BARE_CODE.fullmatch(match['code']):
                continue
            if len(clauses) == 1 and any(asked == field.question for field in fields) and approvals._BARE_CODE.fullmatch(clause):
                continue
            return False
    return cursor == len(goal['notes'])


def _inherited(source, needed):
    name, content = source['filename'].casefold(), source['content']
    if name.endswith('.json'):
        record = strict_json(content)
        if not isinstance(record, dict):
            raise ValueError('上階段 JSON 需是單筆資料。')
        for label in needed & record.keys():
            value = record[label]
            if isinstance(value, dict):
                value = next((value[key] for key, reference in (('值', '來源'), ('值', '引用'), ('value', 'source'))
                              if set(value) == {key, reference} and isinstance(value[reference], str)), None)
            if not isinstance(value, str):
                raise ValueError('沿用欄位的保存值需是完整文字。')
            yield label, value
    elif name.endswith(('.md', '.txt')):
        for line, visible in zip(content.splitlines(), goal_draft_rows._visible_lines(content), strict=True):
            named = {label for label in needed if label in line}
            if named:
                rows = list(goal_draft_rows._rows(visible))
                if len(rows) != 1 or named != {rows[0][0]}:
                    raise ValueError('沿用欄位需是唯一的原文欄列。')
                label, value, _ = rows[0]
                yield label, value.strip()
    else:
        raise ValueError('格式需要另外核對。')


def _verified_rows(goal, current, layout, active_files, seen, *, pending=None):
    tools = _TOOLS if pending else _TOOLS | {'write_artifact'}
    if (not layout or not active_files
            or any(step['action']['tool'] not in tools or step['observation'].get('error')
                   for step in goal['steps'])):
        return None
    fields = current['fields']
    if any(field.subject or field.name not in layout['fields'] for field in fields):
        return None
    names = [field.name for field in fields]
    if pending:
        names = [pending, *(name for name in names if name != pending)]
    adopted = {field.name for field in fields if any(step['action']['tool'] == 'ask' and
               step['action']['args']['question'] == field.question for step in goal['steps'])}
    if not _objective(goal['objective'], layout, names, adopted) or not _pure_updates(goal, fields):
        return None
    wanted = goal_stage_files.requested(goal['objective'], goal.get('reply_sources', ()),
                                       goal.get('guidance_sources', ()), len(goal['steps']) + 1)
    reads = {row['filename'].casefold(): row for row in seen}
    if set(wanted) != set(active_files) or any(
            name not in reads or reads[name]['sha256'] != item['sha256'] or reads[name]['content'] != item['content']
            for name, item in active_files.items()):
        return None
    verified = {field.name: (row['value'], row['citation']) for field in fields
                for row in current['confirmed'] if row['field'] == field.label}
    needed = set(layout['fields']) - set(names)
    try:
        for name in active_files:
            source = reads[name]
            for label, value in _inherited(source, needed):
                if (label in verified or not _LITERAL.fullmatch(value) or not value.strip()
                        or _UNDECIDED.search(value) or value != value.strip() or value.endswith('.')):
                    return None
                verified[label] = (value, source['citation'])
    except (ValueError, RecursionError):
        return None
    if set(verified) != set(layout['fields']) - {pending}:
        return None
    return [{'field': label, 'value': verified[label][0], 'citation': verified[label][1]}
            for label in layout['fields'] if label != pending]


def _line(row):
    return f'{row["field"]}：{row["value"]} {row["citation"]}'


def prepare(goal, current, layout, active_files, seen):
    if not current or len(current['missing']) != 1:
        return None
    missing, = current['missing']
    pending = next(field.name for field in current['fields'] if field.label == missing['field'])
    rows = _verified_rows(goal, current, layout, active_files, seen, pending=pending)
    if not rows:
        return None
    partial = '\n'.join(map(_line, rows))
    if not partial or len(partial) > 4000:
        return None
    action = {'tool':'ask', 'args':{'question':missing['question'], 'partial_result':partial},
              'note':'保留已核對的欄位，只重問仍缺的核定值。'}
    return action, {'filename':layout['filename'], 'missing':missing['field'], 'fields':rows}


def prepare_delivery(goal, current, layout, active_files, seen):
    if not current or current['missing'] or not layout or any(not re.fullmatch(_FIELD, name) for name in layout['fields']):
        return None
    clauses = {clause for _, clause, inquiry in goal_guidance_sources.standalone_clauses(goal['objective']) if not inquiry}
    if not {'JSON 各欄直接填值', '交付說明逐欄附來源'} <= clauses:
        return None
    rows = _verified_rows(goal, current, layout, active_files, seen)
    if not rows:
        return None
    name = layout['filename']
    content = json.dumps({row['field']:row['value'] for row in rows}, ensure_ascii=False, indent=2)
    report = '；'.join(map(_line, rows))
    if max(len(content), len(report)) > artifacts.MAX_CHARS:
        return None
    digest = hashlib.sha256(content.encode('utf-8')).hexdigest()
    proof = {'filename':name, 'sha256':digest, 'fields':rows}
    writes = [step for step in goal['steps'] if step['action']['tool'] == 'write_artifact']
    if not writes:
        action = {'tool':'write_artifact', 'args':{'filename':name, 'content':content},
                  'note':'依核對的欄位和順序組成 JSON。'}
    elif (len(writes) == 1 and writes[0]['action']['args'] == {'filename':name, 'content':content}
          and writes[0]['observation'].get('artifact', {}).get('sha256') == digest):
        action = {'tool':'deliver', 'args':{'filenames':[name], 'report':report},
                  'note':'交付已讀回核對的 JSON，逐欄附來源。'}
    else:
        return None
    return action, proof, content


def verify_saved(db, sid, gid, objective, notes, prior, replies, guidance, sequence, action, observation):
    before = {'objective':objective, 'steps':prior}
    before['reply_sources'] = [row for row in replies if row['ask_sequence'] < sequence]
    before['guidance_sources'] = [row for row in guidance if row['steps_seen'] < sequence]
    future = [row['notes_start'] for row in replies if row['ask_sequence'] >= sequence]
    future.extend(row['notes_start'] for row in guidance if row['steps_seen'] >= sequence)
    before['notes'] = notes[:min(future, default=len(notes))]
    current = approvals.stage_state(before)
    layout = goal_stage_files.confirmation_layout(objective, goal_artifact_manifest.plan(before))
    names = goal_stage_files.requested(objective, replies, guidance, sequence)
    files = goal_stage_files.available(db, sid, gid, names, prior)
    seen = goal_stage_files.read_sources(prior, names)
    if MARK in observation and (DELIVERY_MARK in observation or prepare(before, current, layout, files, seen)
                                != (action, observation[MARK])):
        raise ValueError('保存的本階段待核定問題或已核對欄位與來源不符。')
    if DELIVERY_MARK in observation:
        expected = prepare_delivery(before, current, layout, files, seen)
        if not expected or expected[:2] != (action, observation[DELIVERY_MARK]):
            raise ValueError('保存的本階段 JSON 與原始欄位或來源不符。')
