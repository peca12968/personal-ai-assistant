"""Keep an explicitly named set of deliverables tied to the saved user request."""
import re

from . import artifacts, goal_guidance_sources, goal_reply_sources
from .acceptance import strict_json


RECEIPT = 'artifact_manifest_v1'
GUIDANCE = ('delivery_manifest 是目前有效的交付清單。交付時須包含清單中的每個檔名。'
            '已保存且仍適用的檔案可直接列入交付，缺少的才寫入。exclusive 為真時只交清單上的檔案。')
_EXTENSION = r'\.(?:csv|json|txt|md)'
_NAME = rf'(?:「[^「」\r\n]{{1,60}}{_EXTENSION}」|`[^`\r\n]{{1,60}}{_EXTENSION}`|[\w.-]{{1,60}}?{_EXTENSION})'
_JOIN = r'(?:[、，,]|和|與|及|以及)'
_LIST = rf'{_NAME}(?:\s*{_JOIN}\s*{_NAME})*'
_TOKEN = re.compile(rf'{_NAME}(?=\s*(?:{_JOIN}|$))', re.I)
_INITIAL = re.compile(rf'(?:最後\s*|最終\s*)?(?:請\s*)?(?P<only>只|僅)?\s*'
                      rf'(?:交付\s*(?P<label>檔案|清單)?|交件)\s*[:：]?\s*(?P<names>{_LIST})', re.I)
_LIST_CHANGE = re.compile(rf'(?:請\s*)?交付清單\s*(?P<operation>改為|改成|新增|加入|移除|取消)\s*(?P<names>{_LIST})', re.I)
_RENAME = re.compile(rf'(?:請\s*)?交付清單\s*(?:把|將)\s*(?P<old>{_NAME})\s*(?:改為|改成|改交)\s*(?P<new>{_NAME})', re.I)
_OPERATIONS = {'改為': 'set', '改成': 'set', '新增': 'add', '加入': 'add', '移除': 'remove', '取消': 'remove'}


def _names(text):
    return [artifacts.filename(token[0][1:-1] if token[0].startswith(('「', '`')) else token[0])
            for token in _TOKEN.finditer(text)]


def _event(operation, names, clause, citation):
    return {'operation': operation, 'filenames': names, 'quote': clause, 'citation': citation}


def _changes(content, citation):
    if not isinstance(content, str):
        return []
    changes = []
    for _, clause, inquiry in goal_guidance_sources.standalone_clauses(content):
        if inquiry:
            continue
        if match := _LIST_CHANGE.fullmatch(clause):
            changes.append(_event(_OPERATIONS[match['operation']], _names(match['names']), clause, citation))
        elif match := _RENAME.fullmatch(clause):
            names = _names(match['old']) + _names(match['new'])
            changes.append(_event('rename', names, clause, citation))
    return changes


def _apply(state, event):
    names, operation = event['filenames'], event['operation']
    known = state['filenames'] if state else []
    exclusive = state['exclusive'] if state else True
    if operation == 'set':
        desired = names
    elif not state:
        raise ValueError('請先指定完整交付清單。')
    elif operation == 'add':
        artifacts.validate_names(names)
        desired = known + [name for name in names if name not in known]
    elif operation == 'remove':
        if not set(names) <= set(known):
            raise ValueError('請指定交付清單中目前有效的完整檔名。')
        artifacts.validate_names(names)
        desired = [name for name in known if name not in names]
    else:
        old, new = names
        if old not in known or old.casefold() == new.casefold():
            raise ValueError('請指定目前的交付檔名與不同的新檔名。')
        desired = [new if name == old else name for name in known]
    artifacts.validate_names(desired)
    return {'filenames': desired, 'exclusive': exclusive, 'events': [*(state['events'] if state else []), event]}


def _initial(objective):
    instructions = []
    for _, clause, inquiry in goal_guidance_sources.standalone_clauses(objective):
        if not inquiry and (match := _INITIAL.fullmatch(clause)):
            instructions.append((match, _names(match['names']), clause))
    if not instructions or not (len(instructions) > 1 or any(
            len(names) > 1 or match['label'] == '清單' or match['only'] for match, names, _ in instructions)):
        return None
    state = None
    for match, names, clause in instructions:
        operation = 'set' if not state or match['only'] else 'add'
        state = _apply(state or {'filenames': [], 'exclusive': False, 'events': []},
                       _event(operation, names, clause, '[目標]'))
        if match['only']:
            state['exclusive'] = True
    return state


def plan(goal, *, sequence=None):
    state = _initial(goal['objective'])
    guidance = [(row['notes_start'], row['content'], row['citation']) for row in goal.get('guidance_sources', ())
                if sequence is None or row['steps_seen'] < sequence]
    replies = [(row['notes_start'], row['answer'], row['citation']) for row in goal.get('reply_sources', ())
               if sequence is None or row['ask_sequence'] < sequence]
    for _, text, citation in sorted(guidance + replies):
        try:
            updated = state
            for event in _changes(text, citation):
                updated = _apply(updated, event)
            state = updated
        except ValueError:
            # An older goal may have saved these words as ordinary notes.
            continue
    return state


def saved_plan(db, goal, step_count):
    gid, notes = goal['id'], goal['notes']
    return plan({**goal,
                 'reply_sources': goal_reply_sources.read(db, gid, notes, include_positions=True),
                 'guidance_sources': goal_guidance_sources.read(db, gid, notes, step_count)})


def validate_update(goal, content, *, explicit=False):
    events = _changes(content, '[本次更正]')
    if not events and not explicit:
        return
    clauses = goal_guidance_sources.standalone_clauses(content)
    if not events or explicit and len(events) != len(clauses):
        raise ValueError('請使用完整檔名更正交付清單。')
    state = plan(goal)
    for event in events:
        state = _apply(state, event)


def check(state, names):
    if not state:
        return
    missing = [name for name in state['filenames'] if name not in names]
    extra = [name for name in names if name not in state['filenames']] if state['exclusive'] else []
    if missing or extra:
        messages = []
        for label, files in (('交付清單缺少', missing), ('交付清單未包含', extra)):
            if files:
                messages.append(label + '、'.join(f'「{name}」' for name in files))
        raise ValueError('。'.join(messages) + '。')


def overrides_name(state, requirement):
    if not state or not requirement:
        return False
    if requirement['filename'] in state['filenames']:
        return True
    original = requirement['filename']
    return requirement['citation'] == '[目標]' and any(
        event['operation'] == 'set' and event['citation'] != '[目標]'
        or event['operation'] == 'remove' and original in event['filenames']
        or event['operation'] == 'rename' and original == event['filenames'][0] for event in state['events'])


def proof(state, receipts):
    return {'manifest': state, 'files': [{key: row[key] for key in ('name', 'sha256')} for row in receipts]}


def validate_saved(db, *, artifacts_present, replies_present, guidance_present):
    marked = db.execute('''SELECT g.id,g.objective,g.notes,s.sequence,s.action_json,s.observation_json
        FROM autonomous_goals g JOIN autonomous_steps s ON s.goal_id=g.id
        WHERE json_type(s.observation_json,?) IS NOT NULL''', ('$.' + RECEIPT,))
    for gid, objective, notes, sequence, saved_action, saved_observation in marked:
        try:
            if not artifacts_present:
                raise ValueError()
            action, obs = strict_json(saved_action), strict_json(saved_observation)
            count = db.execute('SELECT COUNT(*) FROM autonomous_steps WHERE goal_id=?', (gid,)).fetchone()[0]
            goal = {'objective': objective,
                    'reply_sources': goal_reply_sources.read(db, gid, notes, include_positions=True) if replies_present else [],
                    'guidance_sources': goal_guidance_sources.read(db, gid, notes, count) if guidance_present else []}
            state = plan(goal, sequence=sequence)
            names = artifacts.validate_names(action['args']['filenames'])
            if not state or action['tool'] != 'deliver' or action['args']['report'] != obs['report']:
                raise ValueError()
            check(state, names)
            if [row['name'] for row in obs['artifacts']] != names or obs[RECEIPT] != proof(state, obs['artifacts']):
                raise ValueError()
            for row in obs['artifacts']:
                if db.execute('SELECT 1 FROM autonomous_artifacts WHERE goal_id=? AND name=? AND sha256=? AND size_bytes=?',
                              (gid, row['name'], row['sha256'], row['size_bytes'])).fetchone() is None:
                    raise ValueError()
        except (ValueError, KeyError, TypeError, AttributeError):
            raise ValueError('交付清單、原始指示或已交付檔案的保存紀錄不一致。') from None
