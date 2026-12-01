"""Keep drafts tied to the approval values that are still in force."""

import hashlib
import json
from collections import defaultdict

from . import goal_document_prerequisites, goal_draft_rows, goal_guidance_sources, goal_prerequisite_layout, goal_reply_sources
from . import goal_artifact_manifest, goal_prerequisite_json, goal_prerequisite_scope, goal_stage_files
from .acceptance import strict_json
from .goal_artifact_revision import _first_writes
from .goal_draft_gates import Field


RECEIPT = 'document_prerequisite_drafts_v1'
REVISED_RECEIPT = 'document_prerequisite_drafts_v2'
_DRAFT_MARKERS = {RECEIPT, REVISED_RECEIPT}
ALTERNATIVE_RECEIPT = 'document_prerequisite_alternatives_v1'
LEGACY_STAGE_RECEIPT = 'fresh_stage_confirmation_v1'
STAGE_RECEIPT = 'fresh_stage_confirmation_v2'
LAYOUT_RECEIPT = 'fresh_stage_json_layout_v1'
_STAGE_MARKERS = {LEGACY_STAGE_RECEIPT, STAGE_RECEIPT, LAYOUT_RECEIPT}
GUIDANCE = ('superseded_prerequisite_drafts 列出含失效核定欄位的草稿。保留原檔。'
            '只重作受影響的檔案，按目前交付清單使用新檔名。沿用同一清單上仍適用的檔案。')


def _json_rows(content):
    data = strict_json(content)
    if isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            for subject, label, value, source in (('對象', '欄位', '值', '來源'), ('subject', 'field', 'value', 'source')):
                if all(isinstance(row.get(key), str) for key in (label, value, source)) and isinstance(row.get(subject, ''), str):
                    yield Field(row[label], row.get(subject, '')).label, row[value], row[source]
        return
    if not isinstance(data, dict):
        return
    sources = next((data[key] for key in ('來源', '引用', 'sources') if isinstance(data.get(key), dict)), {})
    for label, cell in data.items():
        if isinstance(cell, dict):
            for value, source in (('值', '來源'), ('value', 'source'), ('值', '引用')):
                if isinstance(cell.get(value), str) and isinstance(cell.get(source), str):
                    yield label, cell[value], cell[source]
                    break
        elif isinstance(cell, str):
            inline = goal_draft_rows._CITATION.search(cell)
            if inline:
                yield label, cell[:inline.start()], cell[inline.start():]
            else:
                source = sources.get(label)
                yield label, cell, source if isinstance(source, str) else ''


def _rows(name, content):
    extension = name.casefold().rsplit('.', 1)[-1]
    if extension in {'md', 'txt', 'json'}:
        rows = _json_rows(content) if extension == 'json' else goal_draft_rows._rows(content)
        for label, value, source in rows:
            value = value.strip().removesuffix('。').removesuffix('.').strip()
            if value.startswith('「') and value.endswith('」'):
                value = value[1:-1]
            yield label, value, source


def _fields(name, content, prerequisites):
    if not prerequisites or not prerequisites['retired']:
        return []
    current = defaultdict(set)
    for field, value, citation in prerequisites['active']:
        current[field, value].add(citation)
    fields = set()
    try:
        for label, value, source in _rows(name, content):
            citations = set(goal_draft_rows._CITATION.findall(source))
            for field, previous, citation in prerequisites['retired']:
                if (label in goal_draft_rows._aliases(field) and value == previous
                        and (citation in citations or not current[field, value] & citations)):
                    fields.add(field.label)
    except (ValueError, RecursionError):
        # The ordinary file validator owns syntax errors; only literal rows bind here.
        pass
    return sorted(fields)


def superseded(prerequisites, steps, *, objective=None):
    if not prerequisites or not prerequisites['retired']:
        return {}
    stale = {}
    for name, step in _first_writes(steps).items():
        args = step['action']['args']
        fields = set(_fields(args['filename'], args['content'], prerequisites))
        if objective is not None and goal_prerequisite_layout.MARKERS & step['observation'].keys():
            fields.update(goal_prerequisite_layout.retired_fields(objective, args['content'], prerequisites))
        if fields:
            receipt = step['observation']['artifact']
            stale[name] = {'name': receipt['name'], 'sha256': receipt['sha256'],
                           'write_step': step['sequence'], 'fields': sorted(fields)}
    return stale


def check_action(prerequisites, stale, action):
    if not prerequisites or not prerequisites['retired']:
        return
    if action['tool'] == 'write_artifact':
        name, content = (action['args'][key] for key in ('filename', 'content'))
        digest = hashlib.sha256(content.encode('utf8')).hexdigest()
        affected = (name.casefold() in stale or any(row['sha256'] == digest for row in stale.values())
                    or _fields(name, content, prerequisites))
    elif action['tool'] == 'deliver':
        affected = any(name.casefold() in stale for name in action['args']['filenames'])
    else:
        return
    if affected:
        raise ValueError('草稿含已撤回的核定欄位。請依現行來源另存受影響檔案，沿用其他可用檔案。')


def proof(stale):
    return [stale[name] for name in sorted(stale)]


def _stage_rows(draft, layout):
    filename, content = draft['filename'], draft['content']
    if layout and filename.casefold() == layout['filename'].casefold():
        record = strict_json(goal_stage_files.check_single_record(content, layout))
        if any(type(value) not in (str, int, float, bool, type(None)) for value in record.values()):
            raise ValueError('單筆 JSON 欄位須直接放值。引用可在交付說明列出。')
        return ((label, value, '') for label, value in record.items())
    return _rows(filename, content)


def check_stage(prerequisites, action, steps, *, layout=None):
    if not prerequisites:
        return
    if action['tool'] == 'write_artifact':
        drafts = [action['args']]
    elif action['tool'] == 'deliver':
        written = _first_writes(steps)
        drafts = [written[name.casefold()]['action']['args'] for name in action['args']['filenames']
                  if name.casefold() in written]
    else:
        return
    active = defaultdict(set)
    for field, value, citation in prerequisites['active']:
        active[field].add((value, citation))
    for draft in drafts:
        for label, value, source in _stage_rows(draft, layout):
            for field in prerequisites['fields']:
                if label not in goal_draft_rows._aliases(field):
                    continue
                if not active[field] and value in {'待核定', '待確認', '待補'}:
                    continue
                # Preserve bare field formats, but a cited approval must cite this stage's decision.
                if not any(value == checked and (not source.strip() or citation in source)
                           for checked, citation in active[field]):
                    raise ValueError(f'{field.label}須採用本階段核定的值與來源。')


def validate_saved(db, *, replies_present, guidance_present):
    ordered_marker = goal_document_prerequisites.ORDERED_RECEIPT
    multi_marker = goal_document_prerequisites.MULTI_ORDERED_RECEIPT
    offer_marker = goal_document_prerequisites.CHOICE_OFFER
    choice_marker = goal_document_prerequisites.CHOICE_REPLIES
    scope_marker = goal_prerequisite_scope.QUESTION_MARK
    scope_reply = goal_prerequisite_scope.RESOLUTION_MARK
    scope_auto = goal_prerequisite_scope.AUTO_MARK
    scope_timeline = goal_prerequisite_scope.TIMELINE_MARK
    value_marker = goal_prerequisite_scope.VALUE_QUESTION_MARK
    markers = (_STAGE_MARKERS | _DRAFT_MARKERS |
               {ALTERNATIVE_RECEIPT, ordered_marker, multi_marker, offer_marker, choice_marker,
                scope_marker, scope_reply, scope_auto, scope_timeline, value_marker}
               | goal_prerequisite_layout.MARKERS | goal_prerequisite_json.MARKERS)
    where = ' OR '.join('observation_json LIKE ?' for _ in markers)
    for (gid,) in db.execute('SELECT DISTINCT goal_id FROM autonomous_steps WHERE ' + where,
                             tuple(f'%"{mark}"%' for mark in markers)):
        sid, objective, notes, sources = db.execute(
            'SELECT session_id,objective,notes,sources_json FROM autonomous_goals WHERE id=?', (gid,)).fetchone()
        steps = [{'sequence': sequence, 'action': json.loads(action), 'observation': json.loads(observation)}
                 for sequence, action, observation in db.execute('SELECT sequence,action_json,observation_json '
                     'FROM autonomous_steps WHERE goal_id=? ORDER BY sequence', (gid,))]
        docs = [dict(zip(('id', 'name', 'sha256', 'content'), row)) for row in db.execute(
            'SELECT id,name,sha256,content FROM documents WHERE session_id=?', (sid,))]
        pinned = {(row['document_id'], row['name'], row['sha256']) for row in json.loads(sources)}
        pinned_docs = [row for row in docs if (row['id'], row['name'], row['sha256']) in pinned]
        guidance = goal_guidance_sources.read(db, gid, notes, len(steps)) if guidance_present else []
        replies = goal_reply_sources.read(db, gid, notes, include_positions=True) if replies_present else []
        for index, step in enumerate(steps):
            observation = step['observation']
            if not observation.keys() & markers:
                continue
            prior = {'objective': objective, 'steps': steps[:index],
                     'guidance_sources': [row for row in guidance if row['steps_seen'] < step['sequence']],
                     'reply_sources': [row for row in replies if row['ask_sequence'] < step['sequence']]}
            stage = None
            if observation.keys() & _STAGE_MARKERS:
                scoped_withdrawals = STAGE_RECEIPT in observation
                marker = STAGE_RECEIPT if scoped_withdrawals else LEGACY_STAGE_RECEIPT
                stage = goal_document_prerequisites.stage_state(prior, scoped_withdrawals=scoped_withdrawals)
                if (step['action']['tool'] != 'deliver' or not stage or stage['missing']
                        or observation.get(marker) != stage['confirmed']
                        or scoped_withdrawals and LEGACY_STAGE_RECEIPT in observation
                        or not db.execute('SELECT 1 FROM autonomous_handoffs WHERE goal_id=?', (gid,)).fetchone()):
                    raise ValueError('本階段核定值與保存的交付證據不符。')
                layout = None
                if LAYOUT_RECEIPT in observation:
                    layout = goal_stage_files.confirmation_layout(objective, goal_artifact_manifest.plan(prior))
                    if (not layout or layout != observation[LAYOUT_RECEIPT]
                            or layout['filename'] not in step['action']['args']['filenames']):
                        raise ValueError('本階段 JSON 欄位與保存的交付證據不符。')
                check_stage(stage, step['action'], prior['steps'], layout=layout)
            checked_layout = goal_prerequisite_layout.MARKERS & observation.keys()
            draft_markers = _DRAFT_MARKERS & observation.keys()
            multi = multi_marker in observation
            ordered = ordered_marker in observation or multi
            offered = offer_marker in observation
            chose = choice_marker in observation
            scoped = scope_marker in observation
            resolved_scope = scope_reply in observation
            automatic_scope = scope_auto in observation
            timeline = scope_timeline in observation
            value_question = value_marker in observation
            approval_json = bool(goal_prerequisite_json.MARKERS & observation.keys())
            if value_question and not (automatic_scope and timeline):
                raise ValueError('核定值追問缺少已保存的唯一對象。')
            if timeline and (observation[scope_timeline] is not True or not (scoped or resolved_scope or automatic_scope)):
                raise ValueError('核定對象的時間順序版本不符。')
            if not (checked_layout or draft_markers or ordered or offered or chose or scoped or resolved_scope or automatic_scope
                    or approval_json
                    or ALTERNATIVE_RECEIPT in observation):
                continue
            alternatives = bool(ALTERNATIVE_RECEIPT in observation or checked_layout or ordered or offered or chose
                                or scoped or resolved_scope or automatic_scope or approval_json)
            question_proof = observation.get(scope_marker, {})
            choices = observation.get(scope_reply, [])
            if (not isinstance(question_proof, dict) or not isinstance(choices, list)
                    or any(not isinstance(row, dict) or not isinstance(row.get('scope'), dict) for row in choices)):
                raise ValueError('撤回對象的保存證明格式不符。')
            extended_scope = bool(automatic_scope or approval_json or question_proof.get('document_candidates')
                                  or any(row['scope'].get('document_candidates') for row in choices))
            prerequisites = stage or goal_document_prerequisites.state(
                prior, pinned_docs if extended_scope else docs, alternative_rules=alternatives,
                ordered_updates=ordered or offered or scoped or value_question or approval_json,
                multiple_orders=multi, choice_rules=offered or chose or scoped or resolved_scope or value_question or approval_json,
                scope_rules=scoped or resolved_scope or automatic_scope or approval_json,
                document_scopes=extended_scope, scope_timeline=timeline or approval_json)
            if approval_json:
                future = [row['notes_start'] for row in guidance if row['steps_seen'] >= step['sequence']]
                future.extend(row['notes_start'] for row in replies if row['ask_sequence'] >= step['sequence'])
                prior['notes'] = notes[:min(future, default=len(notes))]
                goal_prerequisite_json.verify(
                    db, gid, prior, step, prerequisites, goal_artifact_manifest.plan(prior), pinned_docs)
            if scoped and (stage or not prerequisites or not prerequisites.get('scope_pending')
                           or observation[scope_marker] != prerequisites['scope_pending'][0]
                           or goal_prerequisite_scope.question_action(prerequisites) != step['action']):
                raise ValueError('撤回對象的保存提問與原始補充不符。')
            if resolved_scope:
                if (stage or not (scoped or offered or value_question or step['action']['tool'] in ('write_artifact', 'deliver'))
                        or not prerequisites or not prerequisites.get('scope_replies')
                        or observation[scope_reply] != prerequisites['scope_replies']):
                    raise ValueError('撤回對象的保存選擇與原始補答不符。')
                goal_document_prerequisites.check_action(prerequisites, step['action'])
            if value_question:
                expected = goal_prerequisite_scope.value_question(prerequisites)
                if (stage or expected != (step['action'], observation[value_marker])
                        or observation.get('question') != step['action']['args'].get('question')):
                    raise ValueError('保存的核定值追問與唯一對象及附件來源不符。')
            if automatic_scope:
                if (stage or step['action']['tool'] not in ('ask', 'write_artifact', 'deliver')
                        or not prerequisites or not prerequisites.get('scope_automatic')
                        or observation[scope_auto] != prerequisites['scope_automatic']):
                    raise ValueError('唯一核定對象與保存的附件來源不符。')
                goal_document_prerequisites.check_action(prerequisites, step['action'])
            if offered:
                offer = goal_document_prerequisites.selected_offer(prerequisites, step['action'])
                if (not offer or offer != observation[offer_marker] or offer['question'] != observation.get('question')
                        or offer['question'] != step['action']['args'].get('question')):
                    raise ValueError('競爭核定的保存提問與原始候選不符。')
            if chose:
                if (stage or step['action']['tool'] not in ('write_artifact', 'deliver') or not prerequisites
                        or not prerequisites.get('choice_replies') or observation[choice_marker] != prerequisites['choice_replies']):
                    raise ValueError('競爭核定的保存選擇與原始補答不符。')
                goal_document_prerequisites.check_action(prerequisites, step['action'])
            if ordered:
                marker = multi_marker if multi else ordered_marker
                file_action = step['action']['tool'] in ('write_artifact', 'deliver')
                if (stage or (multi and ordered_marker in observation)
                        or not (file_action or multi and (offered or scoped or value_question))
                        or not prerequisites or not prerequisites.get('ordered_updates')
                        or prerequisites['ordered_multi'] != multi
                        or observation[marker] != prerequisites['ordered_updates']):
                    raise ValueError('依序撤回與重新核定的驗證紀錄不符。')
                goal_document_prerequisites.check_action(prerequisites, step['action'])
            if checked_layout:
                goal_prerequisite_layout.verify(db, gid, prior, step, prerequisites, goal_artifact_manifest.plan(prior))
            if ALTERNATIVE_RECEIPT in observation:
                if (stage or step['action']['tool'] != 'deliver' or not prerequisites
                        or not prerequisites.get('alternatives')
                        or observation[ALTERNATIVE_RECEIPT] != prerequisites['alternatives']):
                    raise ValueError('任選核定條件與保存的交付證據不符。')
                goal_document_prerequisites.check_action(prerequisites, step['action'])
            if not draft_markers:
                continue
            if len(draft_markers) != 1:
                raise ValueError('草稿核定的驗證版本不符。')
            marker, = draft_markers
            stale = superseded(prerequisites, prior['steps'], objective=objective if marker == REVISED_RECEIPT else None)
            if step['action']['tool'] != 'deliver' or not stale or observation[marker] != proof(stale):
                raise ValueError('草稿核定版本與保存的交付證據不符。')
            goal_document_prerequisites.check_action(prerequisites, step['action'])
            check_action(prerequisites, stale, step['action'])
