"""Save an explicit field-source choice against the question that offered it."""
from functools import partial
import json
import re

from . import artifacts, goal_stages, goal_stage_files as stage, goal_stage_field_sources as fields

SELECT = 'select_stage_field_source'
WITHDRAW = 'withdraw_stage_field_source'
STATE = 'stage_field_source_event_v1'
NEXT_QUESTION = 'stage_field_next_question_v1'
TOOLS = {SELECT, WITHDRAW}
ERROR = '來源選擇與目前欄位、候選檔或保存問題不符。'
_SELECTION = re.compile(r'(?:(?:「(?P<field>[^「」\r\n]{1,80})」[ \t]*)?(?:採用|選用)\s*)?'
                        rf'「(?P<file>{stage._NAME})」[。.]?', re.I)
_WITHDRAWAL = re.compile(r'撤回「(?P<field>[^「」\r\n]{1,80})」的來源選擇[。.]?')
_PREFIX = '要採用哪一份來源核對「'


def active(steps):
    decisions = {}
    for step in steps:
        if event := step['observation'].get(STATE):
            decisions[event['field']] = {**event, 'sequence': step['sequence']}
    return decisions


def _context(db, sid, gid, objective, prior, replies, guidance, sequence):
    names = stage.requested(objective, replies, guidance, sequence)
    visible = stage.available(db, sid, gid, names, prior)
    seen = stage.read_sources(prior, names)
    catalog = stage.catalog(names, visible, seen)
    updates = ([row['answer'] for row in replies if row['ask_sequence'] < sequence] +
               [row['content'] for row in guidance if row['steps_seen'] < sequence])
    return visible, seen, catalog, updates


def _selection(answer, plan, catalog, visible, prior):
    match = _SELECTION.fullmatch(answer)
    if not prior:
        raise ValueError(ERROR)
    current = plan()
    if not current or not current['missing'] or prior[-1]['action'] != fields.ask(current, catalog):
        current = plan(legacy_empty=True)
    if not current or not current['missing']:
        raise ValueError(ERROR)
    missing = current['missing'][0]
    filename = match['file'] if match else answer.removesuffix('。')
    if (not missing['options'] or prior[-1]['action'] != fields.ask(current, catalog)
            or prior[-1]['observation'].get('question') != prior[-1]['action']['args']['question']
            or (match and match['field'] is not None and match['field'] != missing['field'])
            or filename not in missing['options']):
        raise ValueError(ERROR)
    source = visible[filename.casefold()]
    event = {'field': missing['field'], 'filename': source['filename'], 'sha256': source['sha256'],
             'anchor': prior[-1]['sequence']}
    return ({'tool': SELECT, 'args': {'answer': answer}, 'note': '依目前問題保存這一欄的來源選擇。'},
            {STATE: event})


def _withdrawal(answer, current, prior):
    match = _WITHDRAWAL.fullmatch(answer)
    selected = active(prior).get(match['field']) if match else None
    if not selected or selected['filename'] is None or not current:
        raise ValueError(ERROR)
    return ({'tool': WITHDRAW, 'args': {'answer': answer}, 'note': '撤回使用者明確指定的欄位來源。'},
            {STATE: {'field': match['field'], 'filename': None, 'anchor': selected['sequence']}})


def _insert(db, gid, sequence, action, observation):
    db.execute('INSERT INTO autonomous_steps(goal_id,sequence,action_json,observation_json) VALUES(?,?,?,?)',
               (gid, sequence, json.dumps(action, ensure_ascii=False), json.dumps(observation, ensure_ascii=False)))


def _question_observation(action, seen, anchor):
    from .documents import check_citations

    result = {**action['args'], NEXT_QUESTION: anchor}
    if 'partial_result' in result:
        citations = check_citations(result['partial_result'], [], allow_joined_lines=True)
        if any(not row['range_valid'] for row in citations):
            raise ValueError(ERROR)
        result['citation_checks'] = citations
    checks = stage.citations(action, seen, result)
    if checks:
        result['previous_file_citations'] = checks
    return result


def apply_reply(db, sid, checked, answer):
    """Called inside the regular reply transaction with its verified fingerprint."""
    from .autonomy import MAX_STEPS
    from .goal_guidance import _steps

    goal = checked['goal']
    gid = goal['id']
    withdraw = _WITHDRAWAL.fullmatch(answer)
    selecting = goal['status'] == 'needs_input' and goal['question'].startswith(_PREFIX)
    if not (withdraw or selecting) or not goal_stages.read(db, gid):
        return False
    prior = _steps(db, gid)
    if withdraw and not selecting and not active(prior):
        return False
    if (goal['status'] not in ('needs_input', 'paused', 'failed') or not checked['sources_match']
            or json.loads(goal['sources_json']) or not artifacts.enabled(db, gid)):
        raise ValueError(ERROR)
    sequence = checked['step_count'] + 1
    visible, seen, catalog, updates = _context(db, sid, gid, goal['objective'], prior, goal.get('reply_sources', ()),
                                                goal.get('guidance_sources', ()), sequence)
    plan = partial(fields.plan, goal['objective'], visible, seen, updates=updates, decisions=active(prior))
    layout = plan()
    if withdraw:
        action, observation = _withdrawal(answer, layout, prior)
    else:
        if not layout:
            return False
        action, observation = _selection(answer, plan, catalog, visible, prior)
    future = [*prior, {'sequence': sequence, 'action': action, 'observation': observation}]
    revised = fields.plan(goal['objective'], visible, seen, updates=updates, decisions=active(future))
    pending = fields.pending_question(revised, catalog)
    if sequence + int(pending is not None) > MAX_STEPS:
        raise ValueError('剩餘步數不足，請帶入目前進度建立下一階段。')
    _insert(db, gid, sequence, action, observation)
    question = ''
    if pending:
        result = _question_observation(pending, seen, sequence)
        _insert(db, gid, sequence + 1, pending, result)
        question = result['question']
    notice = '已撤回這項來源選擇。' if withdraw else '已保存這一欄的來源選擇。'
    db.execute("UPDATE autonomous_goals SET status=?,question=?,notice=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
               ('needs_input' if question else 'paused', question, notice, gid))
    return True


def review(db, checked):
    from .goal_guidance import _steps

    goal = checked['goal']
    if not goal_stages.read(db, goal['id']):
        return []
    return [{key: row[key] for key in ('field', 'filename')} for row in active(_steps(db, goal['id'])).values()
            if row['filename'] is not None]


def verify_saved(db, sid, gid, objective, prior, replies, guidance, sequence, action, observation):
    try:
        if not goal_stages.read(db, gid) or sequence != prior[-1]['sequence'] + 1:
            raise ValueError(ERROR)
        visible, seen, catalog, updates = _context(db, sid, gid, objective, prior, replies, guidance, sequence)
        plan = partial(fields.plan, objective, visible, seen, updates=updates, decisions=active(prior))
        current = plan()
        if NEXT_QUESTION in observation:
            if (not current or prior[-1]['action']['tool'] not in TOOLS
                    or observation[NEXT_QUESTION] != prior[-1]['sequence']):
                raise ValueError(ERROR)
            pending = fields.pending_question(current, catalog)
            if action != pending:
                legacy = plan(legacy_empty=True)
                pending = fields.ask(legacy, catalog) if legacy and legacy['missing'] else None
            if pending is None:
                raise ValueError(ERROR)
            expected = pending, _question_observation(pending, seen, prior[-1]['sequence'])
        elif action['tool'] == SELECT:
            expected = _selection(action['args']['answer'], plan, catalog, visible, prior)
        elif action['tool'] == WITHDRAW:
            expected = _withdrawal(action['args']['answer'], current, prior)
        else:
            raise ValueError(ERROR)
        if (action, observation) != expected:
            raise ValueError(ERROR)
    except (TypeError, KeyError, IndexError, ValueError):
        raise ValueError(ERROR) from None
