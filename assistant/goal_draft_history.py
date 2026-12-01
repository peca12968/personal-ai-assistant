"""Compare the preceding confirmed value and the current one for a named field."""
from dataclasses import dataclass
import json
import re

from . import goal_chat_fields, goal_draft_cause_updates, goal_draft_explanation, goal_draft_gates, goal_draft_json, goal_sources
from .acceptance import strict_json
from .goal_guidance_sources import standalone_clauses


MARK = 'source_draft_json_history_v1'
ASK_MARK = 'source_draft_history_question_v1'
ASK_NOTE = '先保留現行值，詢問同一欄的歷史核定值。'
DOCUMENT_MARK = 'source_draft_json_history_document_v1'
DOCUMENT_ASK_MARK = goal_draft_gates.DOCUMENT_HISTORY_ASK_MARK
SOURCE_ASK_NOTE = '先保留現行值，請使用者更正指定欄位的歷史原文。'
_KEYS = ('對象', '欄位', '歷史值', '歷史來源', '現行值', '現行來源')
_FORMATS = (_KEYS, (*_KEYS, '變更說明'))
_COMPARE = re.compile(r'(?:請)?(?P<only>只)?比較(?P<fields>.+?)(?:各自)?的'
                      r'(?:歷史值|(?P<different>上一個不同的核定值))與現行值')
_PAST_CONFIRMATION = '的歷史核定值為'
_PENDING = re.compile(r'還沒找到|還沒確認|尚未確認|仍待確認|不確定|待補|稍後補充')
_SELECTOR = re.compile(r'(?P<label>.+)的歷史來源(?:為|改為|指定為)\s*'
                       r'\[D(?P<doc>[1-9]\d{0,11}):L(?P<first>[1-9]\d{0,11})(?:-L(?P<last>[1-9]\d{0,11}))?\]')
_LINE = re.compile(r'\[D(\d+):L(\d+)\]')


def _question(field):
    return f'請提供{field.label}先前已核定的值（回覆『{field.label}{_PAST_CONFIRMATION}…』）。'


def _source_question(field):
    return (f'請確認{field.label}的歷史原文。指定範圍需有同一欄完整的核定值，'
            f'可回覆『{field.label}的歷史來源改為 [D編號:L行號]』。')


@dataclass(frozen=True)
class Profile:
    keys: tuple
    targets: tuple
    different: bool
    sources: tuple
    historical_ranges: tuple
    explain: bool
    rephrase: bool
    causes: bool
    cause_updates: tuple
    exact_lead: bool
    cause_revision: bool
    cancellations: tuple


@dataclass(frozen=True)
class Comparison:
    keys: tuple
    rows: list
    question: str | None
    sources: tuple
    needs_source: bool
    document_scoped: bool
    explained: bool
    paraphrases: tuple | None
    grouped_causes: bool
    cause_question: str | None
    cause_ranges: tuple
    cause_revision: bool
    cause_cancellation: bool

    @property
    def ranges(self):
        return list(dict.fromkeys(span for _, span in self.sources))

    def preview(self):
        for row in self.rows:
            owner, name, previous, previous_source, current, current_source = (row[key] for key in _KEYS)
            if any(identity == (owner, name) for identity, _ in self.sources):
                continue  # The pending preview is ordinary text, without a checked historical column.
            field = goal_draft_gates.Field(name, owner)
            yield f'{field.label}歷史核定值 {previous} {previous_source}，現行值 {current} {current_source}。'

    def validate(self, content):
        value = strict_json(content)
        if self.question or not isinstance(value, list) or len(value) != len(self.rows):
            raise ValueError('JSON 比較的歷史值、現行值、順序或各自來源與已核對的紀錄不符。')
        if self.paraphrases is not None:
            for row, expected, variants in zip(value, self.rows, self.paraphrases, strict=True):
                if not isinstance(row, dict) or row.get('變更說明') not in variants or row != {**expected, '變更說明': row['變更說明']}:
                    raise ValueError('JSON 比較重述與已核對的值、來源或原因狀態不符。')
        elif value != self.rows:
            raise ValueError('JSON 比較的歷史值、現行值、順序或各自來源與已核對的紀錄不符。')
        return value

    def current_citations_text(self, content):
        rows = self.validate(content)
        scoped = {identity for identity, _ in self.sources}
        current = []
        for row in rows:
            projected = dict(row)
            if (row['對象'], row['欄位']) in scoped:
                earlier = projected.pop('歷史來源')
                if self.explained:
                    projected['變更說明'] = projected['變更說明'].replace(earlier, '', 1)
            current.append(projected)
        return json.dumps(current, ensure_ascii=False)


def _history_answer(text, field):
    pattern = re.compile(re.escape(field.label + _PAST_CONFIRMATION) + r'\s*(.+)')
    values = {goal_chat_fields._literal(match[1].strip())
              for _, clause, inquiry in standalone_clauses(text) if not inquiry and (match := pattern.fullmatch(clause))}
    return next(iter(values)) if len(values) == 1 else None


def _linked_replies(goal, fields, *, source=False):
    latest = max(step['sequence'] for step in goal['steps'] if step['action']['tool'] == goal_sources.REQUIRED_SUPPLEMENT
                 and 'replaces' in step['action']['args'])
    steps = {step['sequence']: step for step in goal['steps']}
    questions = {(_source_question(field) if source else _question(field)): field for field in fields}
    marks = (DOCUMENT_ASK_MARK, goal_draft_gates.EXPLANATION_ASK_MARK, goal_draft_gates.REPHRASE_ASK_MARK,
             goal_draft_gates.CAUSE_ASK_MARK, goal_draft_gates.CAUSE_REVISION_ASK_MARK,
             goal_draft_gates.CAUSE_CANCELLATION_ASK_MARK, goal_draft_gates.REFERENCE_WITHDRAWAL_ASK_MARK,
             goal_draft_gates.FOCUS_WITHDRAWAL_ASK_MARK, goal_draft_gates.NAMED_FOCUS_WITHDRAWAL_ASK_MARK,
             goal_draft_gates.ALIAS_FOCUS_WITHDRAWAL_ASK_MARK, goal_draft_gates.CONTINUITY_FOCUS_WITHDRAWAL_ASK_MARK)
    if not source:
        marks = (ASK_MARK, *marks)
    note = SOURCE_ASK_NOTE if source else ASK_NOTE
    for reply in goal.get('reply_sources', ()):
        step = steps.get(reply['ask_sequence'])
        field = questions.get(reply['question'])
        if (reply['ask_sequence'] > latest and field and step and step['action']['note'] == note
                and any(mark in step['observation'] for mark in marks)):
            yield reply, field


def _selector(clause, fields_by_label):
    if not (match := _SELECTOR.fullmatch(clause)) or match['label'] not in fields_by_label:
        return None
    doc, first, last = int(match['doc']), int(match['first']), int(match['last'] or match['first'])
    if first <= last:
        field = fields_by_label[match['label']]
        return (field.subject, field.name), (doc, first, last)
    return None


def requested(goal, filename, *, allow_documents=True, allow_explanation=True, allow_rephrase=True, allow_cause_updates=True,
              allow_cause_revisions=True, allow_cause_cancellations=True, acknowledged_notes=()):
    if not filename.casefold().endswith('.json'):
        return None
    fields = goal_draft_gates.declared(goal)
    directives_by_user = [row for row in goal.get('guidance_sources', ()) if not goal_sources.is_plan_mapping(row['content'])]
    guidance = [row['content'] for row in directives_by_user]
    clauses = [clause for text in (goal['objective'], *guidance)
               for _, clause, inquiry in standalone_clauses(text) if not inquiry]
    if not any(goal_draft_json._ARRAY_MODE.fullmatch(clause) for clause in clauses):
        return None
    matches = [match for clause in clauses if (match := _COMPARE.fullmatch(clause))]
    format_patterns = {keys: goal_draft_json._item_pattern(keys) for keys in (*goal_draft_json._KEYS, *_FORMATS)}
    keys = next((keys for clause in reversed(clauses) for keys, pattern in format_patterns.items()
                 if pattern.fullmatch(clause)), None)
    if not matches or keys not in _FORMATS or (len(matches) > 1 and not matches[-1]['only']):
        return None
    explain = (allow_explanation and '變更說明' in keys
               and any(goal_draft_explanation.REQUEST.fullmatch(clause) for clause in clauses))
    rephrase = (explain and allow_rephrase
                and any(goal_draft_explanation.REPHRASE.fullmatch(clause) for clause in clauses))
    match = matches[-1]
    targets = goal_draft_json._selections(match['fields'].strip(), [(field.subject, field.name) for field in fields])
    if not targets:
        return None
    benign = (goal_draft_json._READ, goal_draft_json._FILE, goal_draft_json._ARRAY_MODE, goal_draft_json._LAYOUT_SOURCE,
              *format_patterns.values())
    directives = {comparison[0] for comparison in matches}
    history_replies = {row['ask_sequence']: field for row, field in _linked_replies(goal, fields)}
    source_replies = ({row['ask_sequence']: field for row, field in _linked_replies(goal, fields, source=True)}
                      if allow_documents else {})
    fields_by_label = {field.label: field for field in fields}
    exact_lead = (explain and allow_cause_revisions
                  and any(goal_draft_cause_updates.EXACT_LEAD.fullmatch(clause) for clause in clauses))
    changes = goal_draft_cause_updates.Changes((), set(), False, ())
    if explain and allow_cause_updates:
        ask_marks = (goal_draft_gates.CAUSE_ASK_MARK,)
        if allow_cause_revisions:
            ask_marks += (goal_draft_gates.CAUSE_REVISION_ASK_MARK,)
        if allow_cause_cancellations:
            ask_marks += (goal_draft_gates.CAUSE_CANCELLATION_ASK_MARK,)
            ask_marks += (goal_draft_gates.REFERENCE_WITHDRAWAL_ASK_MARK, goal_draft_gates.FOCUS_WITHDRAWAL_ASK_MARK,
                          goal_draft_gates.NAMED_FOCUS_WITHDRAWAL_ASK_MARK, goal_draft_gates.ALIAS_FOCUS_WITHDRAWAL_ASK_MARK,
                          goal_draft_gates.CONTINUITY_FOCUS_WITHDRAWAL_ASK_MARK)
        changes = goal_draft_cause_updates.collect(
            goal, fields_by_label, directives_by_user, ask_marks, allow_withdrawal=allow_cause_revisions,
            allow_cancellation=allow_cause_cancellations)
        if changes is None:
            return None
    group_causes = (explain and allow_cause_updates and (exact_lead or bool(changes.updates or changes.cancellations) or
                   any(goal_draft_cause_updates.REQUEST.fullmatch(clause) for clause in clauses)))
    events = []
    sources = [(-1, goal['objective']), *((row['notes_start'], row['content']) for row in directives_by_user)]
    for position, text in sources:
        current = {}
        for _, clause, inquiry in standalone_clauses(text):
            selected = _selector(clause, fields_by_label) if allow_documents and not inquiry else None
            if selected:
                identity, span = selected
                if identity in current and current[identity] != span:
                    return None
                current[identity] = span
        events.extend((position, identity, span) for identity, span in current.items())
    for row in goal.get('reply_sources', ()):
        field = source_replies.get(row['ask_sequence'])
        if field is None:
            continue
        clauses = standalone_clauses(row['answer'])
        if len(clauses) != 1 or clauses[0][2]:
            return None
        clause = clauses[0][1]
        if _PENDING.fullmatch(clause):
            continue
        if not (selected := _selector(clause, {field.label: field})):
            return None
        identity, span = selected
        events.append((row['notes_start'], identity, span))
    bindings = {identity: span for _, identity, span in sorted(events)}
    replies = [(row['answer'], history_replies.get(row['ask_sequence'])) for row in goal.get('reply_sources', ())
               if row['ask_sequence'] not in source_replies and row['ask_sequence'] not in changes.replies]
    for text, history_field in ([(goal['objective'], None), *((note, None) for note in guidance)] + replies):
        if text in guidance and text in acknowledged_notes:
            continue
        for _, clause, inquiry in standalone_clauses(text):
            if inquiry:
                return None
            if history_field:
                if _history_answer(clause, history_field) or _PENDING.fullmatch(clause):
                    continue
                return None
            listed = goal_draft_json._LIST.fullmatch(clause)
            if (clause in directives or any(pattern.fullmatch(clause) for pattern in benign)
                    or (explain and goal_draft_explanation.REQUEST.fullmatch(clause))
                    or (rephrase and goal_draft_explanation.REPHRASE.fullmatch(clause))
                    or (exact_lead and goal_draft_cause_updates.EXACT_LEAD.fullmatch(clause))
                    or (group_causes and (goal_draft_cause_updates.REQUEST.fullmatch(clause)
                                         or (text in guidance and goal_draft_cause_updates.parse(
                                             clause, fields_by_label, '[原話]', allow_withdrawal=allow_cause_revisions,
                                             allow_cancellation=allow_cause_cancellations))))
                    or (allow_documents and _selector(clause, fields_by_label))
                    or tuple(goal_draft_gates._fields([clause]))
                    or (match['only'] and listed and not goal_draft_json._ADDITIONAL_WORK.search(listed['topic'] or ''))
                    or any(tuple(field.records(clause, user=True)) for field in fields)):
                continue
            return None
    return Profile(keys, tuple(targets), bool(match['different']),
                   tuple((identity, bindings[identity]) for identity in targets if identity in bindings),
                   tuple(dict.fromkeys(span for _, _, span in events)), explain, rephrase, group_causes,
                   tuple(row for row in changes.updates if (row.field.subject, row.field.name) in targets), exact_lead,
                   exact_lead or changes.withdrawal_seen, changes.cancellations)


def _document_value(field, span, evidence):
    document, first, last = span
    choices, covered = [], set()
    for text, citation, complete in evidence:
        match = _LINE.fullmatch(citation) if complete else None
        if match and int(match[1]) == document and first <= int(match[2]) <= last:
            covered.add(int(match[2]))
            choices.extend((value, citation) for value in field.records(text))
    return goal_draft_gates._confirmed(choices) if len(covered) == last - first + 1 else None


def compare(goal, profile, confirmed, previous, historical_evidence=(), *, explanation_evidence=()):
    current = {(row.get('對象', ''), row['欄位']): (row['值'], row['來源']) for row in confirmed}
    linked = {}
    for reply, field in _linked_replies(goal, [goal_draft_gates.Field(name, owner) for owner, name in profile.targets]):
        value = _history_answer(reply['answer'], field)
        linked[field.subject, field.name] = (value, reply['citation']) if value is not None else None
    bindings = dict(profile.sources)
    rows, missing, variants = [], [], []
    cause_ranges = [row.span for row in profile.cause_updates]
    cause_question = None
    for identity in profile.targets:
        if identity not in current:
            continue
        owner, name = identity
        field = goal_draft_gates.Field(name, owner)
        new = current[identity]
        if span := bindings.get(identity):
            old = _document_value(field, span, historical_evidence)
        else:
            earlier = reversed(previous.get(identity, ()))
            old = next((item for item in earlier if not profile.different or item[0] != new[0]), None) or linked.get(identity)
        if old is None or (profile.different and old[0] == new[0]):
            missing.append((field, span is not None))
            continue
        row = dict(zip(_KEYS, (*identity, *old, *new), strict=True))
        if profile.causes:
            cancellations = [(cancel, original) for cancel, original in profile.cancellations if cancel.field == field]
            cause_ranges.extend(original.span for _, original in cancellations if original is not None)
            pending = next((cancel for cancel, original in cancellations if original is None), None)
            if pending:
                cause_question = cause_question or pending.question()
                continue
            original = (goal_draft_explanation.claims(field, old[0], new[0], explanation_evidence)
                        if old[0] != new[0] else ())
            groups, withdrawals, needed = goal_draft_cause_updates.verified_groups(field, old[0], new[0], original,
                                                                                  profile.cause_updates)
            if needed:
                cause_question = cause_question or needed
                continue
            choices = goal_draft_explanation.grouped_phrasings(field, old, new, groups, colloquial=profile.rephrase,
                                                              exact_lead=profile.exact_lead, withdrawals=withdrawals,
                                                              cancellations=tuple(cancel.citation for cancel, _ in cancellations))
            row['變更說明'] = choices[0]
            if profile.rephrase:
                variants.append(choices)
        elif profile.rephrase:
            choices = goal_draft_explanation.paraphrases(field, old, new, explanation_evidence)
            row['變更說明'] = choices[0]
            variants.append(choices)
        elif profile.explain:
            row['變更說明'] = goal_draft_explanation.describe(field, old, new, explanation_evidence)
        elif '變更說明' in profile.keys:
            row['變更說明'] = (f'{field.label}維持 {new[0]}。' if old[0] == new[0] else
                            f'{field.label}由 {old[0]} 改為 {new[0]}。')
        rows.append(row)
    if missing:
        field, needs_source = missing[0]
        question = _source_question(field) if needs_source else _question(field)
    else:
        question, needs_source = cause_question, False
    return Comparison(profile.keys, rows, question, profile.sources, needs_source, bool(profile.historical_ranges),
                      profile.explain, tuple(variants) if profile.rephrase else None, profile.causes, cause_question,
                      tuple(dict.fromkeys(cause_ranges)), profile.cause_revision, bool(profile.cancellations))
