"""Resolve a displayed historical source choice and update the original delivery."""
from dataclasses import dataclass, field
import json
import re
from unicodedata import normalize

from . import current_chat_field, historical_handoff_context as context_source
from . import historical_handoff_read as history, local_answer_receipts as receipts
from . import withdrawn_choice as records


SCHEMA = 'historical_handoff_selection_v1'
MULTI_SCHEMA = 'historical_handoff_selection_v2'
COMPOUND_SCHEMA = 'historical_handoff_selection_with_decision_v1'
SCHEMAS = (SCHEMA, MULTI_SCHEMA, COMPOUND_SCHEMA)
ERROR = '舊交付選擇與當時的追問或來源不符。'
_EXPLICIT = re.compile(r'接續舊交付比較[ \t]*#([1-9][0-9]{0,18})[ \t]*,[ \t]*(?:選|選用|用)'
                       r'(?:訊息)?[ \t]*#([1-9][0-9]{0,18})[。.]?')
_SHORT = re.compile(r'(?:是|用|選|選用|改用)?[ \t]*(?:訊息[ \t]*)?#([1-9][0-9]{0,18})[。.]?')
_FIELDS = {'schema', 'request', 'parent', 'source', 'current', 'answer'}
_BREAK = re.compile(r'[。；;\n，,]')
_DECISIONS = (records._CONFIRMED_CHANGE, records._REGISTERED, records._WITHDRAWAL,
              records._PROPOSAL, records._UNDECIDED, records._CONFLICT)


@dataclass
class _Parent:
    id: int
    user_id: int
    answer: str
    evidence: dict
    parsed: tuple
    anchor: int
    chosen: dict = field(default_factory=dict)


def _selection_request(question):
    if len(question) > 96:
        return None
    text = normalize('NFKC', question.strip())
    if match := _EXPLICIT.fullmatch(text):
        parent, source = map(int, match.groups())
        return (parent, source) if max(parent, source) < 2**63 else None
    if match := _SHORT.fullmatch(text):
        source = int(match[1])
        if source < 2**63:
            return None, source
    return None


def _decision(statement):
    statement = statement.strip()
    statement = re.sub(r'^(?:另外|同時)[ \t，,]*', '', statement, count=1)
    for rule in _DECISIONS:
        match = rule.fullmatch(statement)
        if match is None and rule in (records._REGISTERED, records._WITHDRAWAL):
            match = rule.fullmatch(statement + '。')
        if match is not None:
            return match, statement
    if conditional := records._CONDITIONAL_CHANGE.fullmatch(statement):
        target = f'「{conditional["item"]}」的{conditional["field"]}'
        proposal = f'有人提議{target}改為「{conditional["value"]}」，尚未核准。'
        return records._PROPOSAL.fullmatch(proposal), statement
    return None


def _compound(question):
    if not isinstance(question, str) or len(question) > 360 or '「' not in question or not ('#' in question or '＃' in question):
        return None
    pairs = []
    for delimiter in _BREAK.finditer(question):
        left = question[:delimiter.end() if delimiter[0] == '。' else delimiter.start()].strip()
        right = question[delimiter.end():].strip()
        for selector, statement in ((left, right), (right, left)):
            target = _selection_request(re.sub(r'^(?:先|再)[ \t]*', '', selector, count=1))
            if target is not None and (decision := _decision(statement)) is not None:
                pairs.append((target, decision))
    return pairs[0] if len(pairs) == 1 else None


def request(question):
    if not isinstance(question, str):
        return None
    if target := _selection_request(question):
        return target
    parsed = _compound(question)
    return parsed[0] if parsed else None


def decision_clause(db, sid, mid, text, before, *, inflight=None):
    parsed = _compound(text)
    if parsed is None:
        return None
    if mid == inflight:
        return parsed[1]
    from . import chat_message_compare as compare

    row = db.execute('''SELECT r.answer_message_id,
            CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        WHERE r.session_id=? AND r.user_message_id=? AND r.status='succeeded'
          AND r.answer_message_id>r.user_message_id AND r.answer_message_id<?
          AND json_extract(r.context_json,?)=?''',
        (receipts.MAX_JSON_BYTES, sid, mid, before, f'$.{compare.FIELD}.schema', COMPOUND_SCHEMA)).fetchone()
    if row is None:
        return None
    context = receipts.load_context(row[1])
    if not isinstance(context, dict) or context.get('response_mode') != compare.MODE:
        raise ValueError(ERROR)
    plan = receipts.checked_row(db, row[0], context, compare.MODE, compare.FIELD, compare.validate)['plan']
    if plan['schema'] != COMPOUND_SCHEMA or plan['parent'] is None:
        raise ValueError(ERROR)
    return parsed[1]


def matches(question, *, store=None, sid=None, before=2**63 - 1):
    target = request(question)
    if target is None:
        return False
    if target[0] is not None:
        return True
    if store is None or sid is None:
        return False
    with store.connect() as db:
        db.execute('BEGIN')
        return _parent(db, sid, before, None) is not None


def _parent(db, sid, before, parent, *, root_only=False):
    from . import chat_message_compare as compare

    row = db.execute('''SELECT m.id,m.role,m.content,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END,
                                r.user_message_id
                         FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
                         LEFT JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id
                         WHERE m.session_id=? AND m.id<? AND (? IS NULL OR m.id=?)
                         ORDER BY m.id DESC LIMIT 1''', (receipts.MAX_JSON_BYTES, sid, before, parent, parent)).fetchone()
    if row is None or row[1] != 'assistant' or row[3] is None:
        return None
    mid, _, answer, raw, uid = row
    context = receipts.load_context(raw)
    if not isinstance(context, dict):
        return None
    if not root_only and context.get('response_mode') == compare.MODE:
        previous = context.get(compare.FIELD, {}).get('plan', {})
        if previous.get('schema') == SCHEMA and previous.get('parent') is not None and previous.get('source') is None:
            if parent is None:
                receipts.checked_row(db, mid, context, compare.MODE, compare.FIELD, compare.validate)
                return _parent(db, sid, before, previous['parent'], root_only=True)
        if previous.get('schema') in (MULTI_SCHEMA, COMPOUND_SCHEMA) and previous.get('remaining'):
            receipts.checked_row(db, mid, context, compare.MODE, compare.FIELD, compare.validate)
            root = _parent(db, sid, uid, previous['parent'], root_only=True)
            if root is None:
                raise ValueError(ERROR)
            remaining = []
            for entry in root.parsed[0]:
                choice = entry['版次']
                selected = previous['chosen'].get(choice)
                if selected is None:
                    remaining.append(choice)
                elif _confirmed_source(db, sid, uid, root.user_id, selected['message_id'], root.evidence, entry) != selected:
                    raise ValueError(ERROR)
            if remaining != previous['remaining'] or len(remaining) + len(previous['chosen']) != len(root.parsed[0]):
                raise ValueError(ERROR)
            root.anchor = mid
            root.chosen = previous['chosen']
            return root
        return None
    if context_source.FIELD not in context or context.get('answer_origin') != 'model':
        return None
    context_source.validate_saved(db, mid, context)
    parsed = context_source.pending_delivery(context, answer)
    if parsed is None or parsed[2][parsed[1]['pending']].value != context_source._question_for(parsed[0][0]):
        return None
    return _Parent(mid, uid, answer, context[context_source.FIELD], parsed, mid)


def _prior_attempts(db, sid, parent, before):
    # Choice-only turns are reads. Compound turns can carry a formal decision.
    from . import chat_message_compare as compare

    rows = db.execute("""SELECT user_message_id,answer_message_id FROM answer_runs
        WHERE session_id=? AND user_message_id>? AND answer_message_id<? AND status='succeeded'
          AND json_extract(context_json,?) IN (?,?) AND json_extract(context_json,?)=?
        ORDER BY user_message_id DESC LIMIT ?""",
        (sid, parent, before, f'$.{compare.FIELD}.schema', SCHEMA, MULTI_SCHEMA, f'$.{compare.FIELD}.parent', parent,
         current_chat_field.MAX_ROWS)).fetchall()
    verified = []
    for uid, mid in rows:
        saved = db.execute('''SELECT CASE WHEN length(CAST(payload AS BLOB))<=? THEN payload END
                              FROM answer_contexts WHERE message_id=?''', (receipts.MAX_JSON_BYTES, mid)).fetchone()
        context = receipts.load_context(saved[0]) if saved else None
        if not isinstance(context, dict):
            raise ValueError(ERROR)
        checked = receipts.checked_row(db, mid, context, compare.MODE, compare.FIELD, compare.validate)
        if checked['plan']['schema'] not in SCHEMAS or checked['plan']['parent'] != parent:
            raise ValueError(ERROR)
        verified.append(uid)
    return verified


def saved_read(db, sid, uid, question, before, *, allow_recent=False):
    """Return the replay version needed to verify this read, or zero when unproven."""
    from . import chat_message_compare as compare

    selection = _selection_request(question) is not None
    if not selection and not context_source.read_only_request(question):
        return 0
    receipt_path = f'$.{compare.FIELD}.schema' if selection else f'$.{context_source.FIELD}'
    row = db.execute('''SELECT r.answer_message_id,
                                CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                         FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
                         WHERE r.session_id=? AND r.user_message_id=? AND r.status='succeeded'
                           AND r.answer_message_id>? AND r.answer_message_id<?
                           AND (? OR json_extract(r.context_json,?) IS NOT NULL)
                         ORDER BY (json_extract(r.context_json,?) IS NOT NULL) DESC, r.answer_message_id DESC LIMIT 1''',
                     (receipts.MAX_JSON_BYTES, sid, uid, uid, before, allow_recent and not selection,
                      receipt_path, receipt_path)).fetchone()
    if row is None:
        return 0
    mid, raw = row
    context = receipts.load_context(raw)
    if not isinstance(context, dict):
        raise ValueError(ERROR)
    if not selection:
        if context.get('answer_origin') != 'model' or context.get('current_request') != question:
            return 0
        if context_source.FIELD not in context:
            return 2 if allow_recent and context_source.saved_recent_read(db, mid, context) else 0
        context_source.validate_saved(db, mid, context)
        return 1
    if context.get('response_mode') != compare.MODE:
        raise ValueError(ERROR)
    # Only prove the previous turn was a read here. Its current-value snapshot is checked separately.
    result = receipts.checked_row(db, mid, context, compare.MODE, compare.FIELD, compare.validate)
    return int(result['plan']['schema'] in (SCHEMA, MULTI_SCHEMA))


def _confirmed_source(db, sid, before, uid, mid, evidence, pending):
    count = pending['候選數']
    if 0 < count <= context_source._MAX_CANDIDATES:
        return next((src for src in pending['候選'] if src['message_id'] == mid), None)
    cutoff = uid if count else before
    source = history.capture_named_reply(db, sid, cutoff, mid, evidence['工作'], evidence['欄位'],
                                        max_bytes=context_source._MAX_BYTES)
    if source is None:
        return None
    text, = db.execute('SELECT content FROM messages WHERE id=?', (source['request_message_id'],)).fetchone()
    opening = context_source._HEADER.match(text)
    return source if opening is not None and opening['choice'].strip('「」') == pending['版次'] else None


def capture(db, sid, before, question):
    parent, mid = request(question)
    compound = _compound(question) is not None
    plan = {'schema': SCHEMA, 'request': question, 'parent': None, 'source': None, 'current': None,
            'answer': '請指定這段對話中仍在等待舊交付來源的比較回答。'}
    found = _parent(db, sid, before, parent)
    if found is None:
        return plan
    evidence, answer = found.evidence, found.answer
    pending, labels, fields = found.parsed
    plan['parent'] = found.id
    chosen = dict(found.chosen)
    remaining = [entry for entry in pending if entry['版次'] not in chosen]
    target = remaining[0]
    source = _confirmed_source(db, sid, before, found.user_id, mid, evidence, target)
    if source is not None:
        chosen[target['版次']] = source
        remaining = remaining[1:]
    if compound or len(pending) > 1 or found.anchor != found.id:
        plan.update(schema=COMPOUND_SCHEMA if compound else MULTI_SCHEMA,
                    anchor=found.anchor, chosen=chosen, remaining=[row['版次'] for row in remaining])
    if source is None and not compound:
        plan['answer'] = context_source._question_for(target)
        return plan
    plan['source'] = source
    work, field = evidence['工作'], evidence['欄位']
    current_question = f'依我在這段對話的原話，「{work}」目前生效的「{field}」是什麼？'
    current = (current_chat_field.capture(db, sid, current_question, before + int(compound), policy=current_chat_field.POLICY,
                                         handoff_reads=(found.user_id, *_prior_attempts(db, sid, found.id, before)),
                                         handoff_decision=before if compound else None)
               if current_chat_field.parse(current_question) else None)
    plan['current'] = current
    latest = fields[labels['current']]
    needs_confirmation = current is None or current['state'] != 'found'
    if needs_confirmation:
        latest_value = 'null'
        followup = json.dumps(f'請確認「{work}」目前生效的「{field}」。', ensure_ascii=False)
    else:
        value = current['answer']
        latest_value = answer[latest.start:latest.end] if latest.value == value else json.dumps(value, ensure_ascii=False)
        followup = 'null'
    if remaining:
        followup = json.dumps(context_source._question_for(remaining[0]), ensure_ascii=False)
    replacements = [(fields[choice], history.value_literal(old['content'], field)) for choice, old in chosen.items()]
    replacements += [(latest, latest_value), (fields[labels['pending']], followup)]
    for leaf, value in sorted(replacements, key=lambda pair: pair[0].start, reverse=True):
        answer = answer[:leaf.start] + value + answer[leaf.end:]
    plan['answer'] = answer
    return plan


def validate(plan, delivered, question):
    target = request(question)
    compound = plan.get('schema') == COMPOUND_SCHEMA
    multi = compound or plan.get('schema') == MULTI_SCHEMA
    fields = _FIELDS | {'anchor', 'chosen', 'remaining'} if multi else _FIELDS
    if (plan.keys() != fields or plan['request'] != question or target is None
            or not isinstance(plan['answer'], str) or plan['answer'] != delivered):
        raise ValueError(ERROR)
    parent, source = plan['parent'], plan['source']
    if (parent is not None and (type(parent) is not int or not 0 < parent < 2**63)
            or not multi and parent is not None and target[0] not in (None, parent)
            or source is not None and (parent is None or not isinstance(source, dict)
                                       or source.get('message_id') != target[1])
            or not compound and source is None and plan['current'] is not None
            or parent is not None and compound != (_compound(question) is not None)):
        raise ValueError(ERROR)
    if multi:
        anchor, chosen, remaining = (plan[key] for key in ('anchor', 'chosen', 'remaining'))
        if (parent is None or type(anchor) is not int or not parent <= anchor < 2**63 or target[0] not in (None, anchor)
                or not isinstance(chosen, dict) or not isinstance(remaining, list)
                or not 1 <= len(chosen) + len(remaining) <= 2 or any(not isinstance(name, str) for name in remaining)
                or len(set(remaining)) != len(remaining) or set(chosen).intersection(remaining)
                or any(not isinstance(row, dict) or type(row.get('message_id')) is not int for row in chosen.values())
                or (source is not None and source not in chosen.values()) or (source is None and not remaining)):
            raise ValueError(ERROR)
