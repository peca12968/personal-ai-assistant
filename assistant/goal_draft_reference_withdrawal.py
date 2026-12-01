"""Resolve a colloquial withdrawal against one verified comparison role."""
from dataclasses import dataclass, replace
from pathlib import PurePath
import re

from . import goal_draft_cause_updates, goal_draft_explanation, goal_draft_gates, goal_draft_history
from . import goal_guidance_sources, goal_required_reads, goal_required_supplement


MARK = 'source_draft_json_comparison_causes_v5'
FOCUS_MARK = 'source_draft_json_comparison_causes_v6'
NAMED_FOCUS_MARK = 'source_draft_json_comparison_causes_v7'
ALIAS_FOCUS_MARK = 'source_draft_json_comparison_causes_v8'
CONTINUITY_FOCUS_MARK = 'source_draft_json_comparison_causes_v9'
ASK_NOTE = '確認口語撤回指的是哪一筆紀錄。'
_DOC = r'\[D([1-9]\d{0,11}):L([1-9]\d{0,11})\]'
_NOTE = r'\[(?:更正|補充)#[1-9]\d{0,11}\]'
_REFERENCE = re.compile(rf'{_DOC}|{_NOTE}')
_ROLES = {'只撤回原因': 'cause', '撤回核定值': 'approval', '取消更正': 'edit'}
_ANSWER = re.compile(rf'(?P<ref>{_DOC}|{_NOTE})(?:\s*(?P<role>{"|".join(_ROLES)}))?')
_FILE_NAME = r'[^「」\[\]\/\\\r\n]{1,255}'
_NAMED_ANSWER = re.compile(rf'「(?P<name>{_FILE_NAME})」(?:\s*(?P<role>{"|".join(_ROLES)}))?')
_ALIAS = re.compile(rf'這份工作的「(?P<alias>{_FILE_NAME})」指\s*'
                    rf'(?:\[D(?P<doc>[1-9]\d{{0,11}})\]|「(?P<name>{_FILE_NAME})」)')
_DEICTIC = r'這一項|那一項|剛剛說的|這筆|那筆'
_POINTER = rf'(?P<ref>{_DOC}|{_NOTE}|{_DEICTIC})'
_FOCUS_REF = rf'(?P<ref>{_DOC}|{_NOTE})'
_PATTERNS = (
    (None, re.compile(rf'(?:請)?(?:先)?(?:把|將)\s*{_POINTER}\s*(?:那一項|那一筆|那筆|那項)?'
                      r'(?:從定稿)?(?:先)?(?:撤掉|擱下|撤下|作廢)(?:[，,](?:其餘照原樣|其他依原本的紀錄|剩下的別動))?')),
    (None, re.compile(rf'(?P<ref>{_DEICTIC})先(?:作廢|撤下|擱下)(?:[，,]剩下的別動)?')),
    ('cause', re.compile(rf'拿掉\s*{_POINTER}\s*那個解釋就好[，,]另一個來源與核定編號繼續用')),
    ('cause', re.compile(rf'比較表先撇開\s*{_POINTER}\s*那條理由[，,]我說的是這份文件上的記載')),
    ('edit', re.compile(rf'{_POINTER}\s*是我後補進去的原因[，,]當作沒修過[，,]把原來那句接回來')),
)
_QUESTION_END = '請回覆一個可核對的引用。同一行有多種用途時，請加上「只撤回原因」、「撤回核定值」或「取消更正」。'
_QUESTION = re.compile(rf'請確認(?P<request>{_NOTE})要撤回哪筆紀錄。' + re.escape(_QUESTION_END))
_FOLLOWUP = re.compile(r'(?:那筆先擱下[，,]別的都照舊|剛剛講的那筆先別算了[，,]其他照原樣|先撤掉這一筆[，,]其餘紀錄照留)')
_RESET = re.compile(rf'(?:先放下剛才的焦點|清除剛才的焦點|接著一起看\s*(?:{_DOC}|{_NOTE})\s*(?:與|和|及)\s*'
                    rf'(?:{_DOC}|{_NOTE})\s*兩筆原文)')


def _focus_patterns(pointer):
    return (
        ('cause', re.compile(rf'(?:先談|改講|接著只處理|還是針對)\s*{pointer}\s*'
                             r'(?:那條理由|的原件理由|的原件原因|那份原件的原因)')),
        ('edit', re.compile(rf'(?:現在只談|換成只談上次的更正|現在討論我後補的更正)\s*{pointer}\s*(?:那筆更正)?')),
        ('approval', re.compile(rf'(?:接著請看|焦點改成)\s*{pointer}\s*(?:的核定紀錄|核定的那個值)')),
        (None, re.compile(rf'(?:只談|換成只談)\s*{pointer}\s*(?:那筆紀錄|那份原文)')),
    )


_FOCUS_PATTERNS = _focus_patterns(_FOCUS_REF)
_NAMED_PATTERNS = tuple(pair for pair in _focus_patterns(rf'「(?P<ref>{_FILE_NAME})」') if pair[0] != 'edit')


@dataclass(frozen=True)
class Request:
    reference: str | None
    role: str | None
    name: str | None = None


@dataclass(frozen=True)
class Alias:
    name: str
    target: str | int


@dataclass(frozen=True)
class Projection:
    goal: dict
    question: str | None
    ranges: tuple
    continued: bool


def parse(text):
    clauses = goal_guidance_sources.standalone_clauses(text)
    if len(clauses) != 1 or clauses[0][2]:
        return None
    for role, pattern in _PATTERNS:
        if match := pattern.fullmatch(clauses[0][1]):
            reference = match['ref']
            return Request(reference if _REFERENCE.fullmatch(reference) else None, role)
    return None


def focus_event(text, *, allow_named=False):
    clauses = goal_guidance_sources.standalone_clauses(text)
    if len(clauses) != 1 or clauses[0][2]:
        return None
    clause = clauses[0][1]
    for role, pattern in _FOCUS_PATTERNS:
        if match := pattern.fullmatch(clause):
            return Request(match['ref'], role)
    if allow_named:
        for role, pattern in _NAMED_PATTERNS:
            if match := pattern.fullmatch(clause):
                return Request(None, role, match['ref'])
    return Request(None, None) if _RESET.fullmatch(clause) else None


def _alias_event(text):
    clauses = goal_guidance_sources.standalone_clauses(text)
    if len(clauses) == 1 and not clauses[0][2] and (match := _ALIAS.fullmatch(clauses[0][1])):
        return Alias(match['alias'].casefold(), int(match['doc']) if match['doc'] else match['name'].casefold())
    return None


def _answer_text(answer):
    return answer.strip().removesuffix('。')


def named_answer(answer):
    return _NAMED_ANSWER.fullmatch(_answer_text(answer))


def events(goal, enabled, *, allow_focus=False, allow_named=False, allow_alias=False, allow_continuity=False):
    if not enabled:
        return (), (), (), ()
    focused, guided, aliases = [], [], []
    for row in goal.get('guidance_sources', ()):
        text = row['content']
        if request := parse(text):
            guided.append((row, request))
        elif allow_focus and (focus := focus_event(text, allow_named=allow_named)):
            focused.append((row, focus))
        elif allow_focus and _FOLLOWUP.fullmatch(text.strip().removesuffix('。')):
            guided.append((row, Request(None, None)))
        elif allow_alias and (alias := _alias_event(text)):
            aliases.append((row, alias))
    by_step = {step['sequence']: step for step in goal['steps']}
    marks = (goal_draft_gates.REFERENCE_WITHDRAWAL_ASK_MARK,)
    if allow_focus:
        marks += (goal_draft_gates.FOCUS_WITHDRAWAL_ASK_MARK,)
    if allow_named:
        marks += (goal_draft_gates.NAMED_FOCUS_WITHDRAWAL_ASK_MARK,)
    if allow_alias:
        marks += (goal_draft_gates.ALIAS_FOCUS_WITHDRAWAL_ASK_MARK,)
    if allow_continuity:
        marks += (goal_draft_gates.CONTINUITY_FOCUS_WITHDRAWAL_ASK_MARK,)
    linked = tuple((row, question['request']) for row in goal.get('reply_sources', ())
                   if (step := by_step.get(row['ask_sequence'])) and step['action']['note'] == ASK_NOTE
                   and any(mark in step['observation'] for mark in marks)
                   and (question := _QUESTION.fullmatch(row['question'])))
    return tuple(guided), linked, tuple(focused), tuple(aliases)


def _instruction(prefix, profile, request, evidence, historical, references):
    previous = {}
    confirmed, _, _ = goal_draft_gates.resolve(prefix, evidence, previous=previous)
    fields = {identity: goal_draft_gates.Field(identity[1], identity[0]) for identity in profile.targets}
    core = goal_draft_history.compare(prefix, replace(profile, causes=False, explain=False, rephrase=False),
                                      confirmed, previous, historical)
    choices = set()
    ref = request.reference
    for row in confirmed:
        field = fields.get((row.get('對象', ''), row['欄位']))
        if field and row['來源'] in references:
            choices.add(('approval', f'撤回{field.label}的核定。'))
    if ref and re.fullmatch(_NOTE, ref):
        changes = goal_draft_cause_updates.collect(
            prefix, {field.label: field for field in fields.values()}, prefix['guidance_sources'],
            (goal_draft_gates.CAUSE_ASK_MARK, goal_draft_gates.CAUSE_REVISION_ASK_MARK,
             goal_draft_gates.CAUSE_CANCELLATION_ASK_MARK, goal_draft_gates.REFERENCE_WITHDRAWAL_ASK_MARK,
             goal_draft_gates.FOCUS_WITHDRAWAL_ASK_MARK, goal_draft_gates.NAMED_FOCUS_WITHDRAWAL_ASK_MARK,
             goal_draft_gates.ALIAS_FOCUS_WITHDRAWAL_ASK_MARK, goal_draft_gates.CONTINUITY_FOCUS_WITHDRAWAL_ASK_MARK),
            allow_withdrawal=True, allow_cancellation=True)
        if changes:
            for amendment in changes.updates:
                if amendment.citation == ref and amendment.reason is not None:
                    choices.add(('edit', f'取消 {ref} 對{amendment.field.label}的原因更正。'))
    else:
        original = [item for item in evidence if item[1] in references]
        for row in core.rows:
            field = fields[row['對象'], row['欄位']]
            old, new = row['歷史值'], row['現行值']
            if old != new:
                choices.update(('cause', f'撤回{field.label}的原因 {citation}。')
                               for _, citation in goal_draft_explanation.claims(field, old, new, original))
    scoped = [directive for role, directive in choices if request.role is None or request.role == role]
    return scoped[0] if len(scoped) == 1 else None


def _named_document(goal, documents, name, aliases):
    name = name.casefold()
    pinned = {(row['document_id'], row['name'], row['sha256']) for row in goal['sources']}
    scoped = [doc for doc in documents if (doc['id'], doc['name'], doc['sha256']) in pinned]
    def by_name(key):
        return [doc for doc in scoped if key in (doc['name'].casefold(), PurePath(doc['name']).stem.casefold())]

    matches = by_name(name)
    if name in aliases:
        target = aliases[name]
        bound = by_name(target) if isinstance(target, str) else [doc for doc in scoped if doc['id'] == target]
        if len(bound) != 1 or (matches and matches != bound):
            return None
        matches = bound
    return matches[0] if len(matches) == 1 else None


def _named_references(goal, profile, documents, evidence, name, spans, aliases):
    """Check the complete named snapshot before choosing any active line."""
    document = _named_document(goal, documents, name, aliases)
    if document is None:
        return set()
    doc, length = document['id'], len(document['content'].splitlines())
    if not length:
        return set()
    ranges = [(doc, 1, length)]
    spans.extend(ranges)
    if goal_required_reads.progress(goal, documents, required=ranges):
        return set()
    inactive = [span for span in profile.historical_ranges if span[0] == doc]
    inactive.extend((doc, row['start_line'], row['end_line']) for row in goal_required_supplement.superseded_ranges(goal)
                    if row['document_id'] == doc)
    expected = {f'[D{doc}:L{line}]' for line in range(1, length + 1)
                if not any(first <= line <= last for _, first, last in inactive)}
    verified = {citation for _, citation, complete in evidence if complete}
    return expected if expected <= verified else set()


def _keeps_focus(goal, documents, aliases, fields, focus, row):
    clauses = goal_guidance_sources.standalone_clauses(row['content'])
    if not clauses or any(inquiry for _, _, inquiry in clauses):
        return False
    for _, clause, _ in clauses:
        if (goal_draft_explanation.REPHRASE.fullmatch(clause)
                or goal_draft_cause_updates.EXACT_LEAD.fullmatch(clause)):
            continue
        change = goal_draft_cause_updates.parse(clause, fields, row['citation'], allow_withdrawal=True)
        if not isinstance(change, goal_draft_cause_updates.Update):
            return False
        if focus.name:
            document = _named_document(goal, documents, focus.name, aliases)
            if document is None or document['id'] == change.span[0]:
                return False
        elif (not focus.reference or not re.fullmatch(_DOC, focus.reference)
              or focus.reference == change.source):
            return False
    return True


def project(goal, profile, evidence, historical, documents, guided, linked, focused=(), alias_events=(),
            *, allow_alias=False, allow_continuity=False):
    """Use each request's prior confirmed state and keep the saved words for replay."""
    requests = {row['citation']: request for row, request in guided}
    answered = {row['ask_sequence']: request for row, request in linked}
    awaiting_answer = set(answered.values())
    focus_notes = {row['citation']: focus for row, focus in focused}
    alias_notes = {row['citation']: alias for row, alias in alias_events}
    reply_rows = tuple(row for row in goal.get('reply_sources', ()) if row['ask_sequence'] not in answered)
    inputs = [(row['notes_start'], row, None) for row in goal.get('guidance_sources', ())]
    inputs.extend((row['notes_start'], row, original) for row, original in linked)
    pending, directives, spans, aliases = {}, [], [], {}
    pinned = {row['document_id'] for row in goal['sources']}
    lengths = {doc['id']: len(doc['content'].splitlines()) for doc in documents if doc['id'] in pinned}
    fields = {field.label: field for field in goal_draft_gates.declared(goal)}
    focus, focused_at = None, -1
    continued = False
    for position, row, answer_to in sorted(inputs, key=lambda entry: entry[0]):
        if answer_to is None and (alias := alias_notes.get(row['citation'])):
            aliases[alias.name] = alias.target
            if allow_continuity and focus and (focus.reference or focus.name) and (
                    not focus.name or focus.name.casefold() != alias.name):
                continued = True
            else:
                focus = None
            continue
        if answer_to is None and row['citation'] in focus_notes:
            focus, focused_at = focus_notes[row['citation']], position
            continue
        if answer_to is None and row['citation'] not in requests:
            directives.append(row)
            if (allow_continuity and focus and (focus.reference or focus.name)
                    and _keeps_focus(goal, documents, aliases, fields, focus, row)):
                continued = True
            else:
                focus = None
            continue
        prior_replies = [item for item in reply_rows if item['notes_start'] < position]
        if answer_to is not None:
            if answer_to not in pending:
                continue
            explicit = _ANSWER.fullmatch(_answer_text(row['answer']))
            named = named_answer(row['answer']) if allow_alias else None
            match = explicit or named
            if match is None:
                continue
            initial = pending[answer_to]
            role = _ROLES.get(match['role'])
            if initial.role and role and initial.role != role:
                continue
            request = Request(explicit['ref'] if explicit else None, role or initial.role, named['name'] if named else None)
        else:
            request = requests[row['citation']]
            if (request.reference is None and focus and (focus.reference or focus.name)
                    and (not request.role or not focus.role or request.role == focus.role)
                    and not any(item['notes_start'] > focused_at for item in prior_replies)):
                request = replace(focus, role=request.role or focus.role)
            focus = None
            if row['citation'] in awaiting_answer:
                pending[row['citation']] = request if request.name else requests[row['citation']]
                continue
        ref = request.reference
        if ref and (match := re.fullmatch(_DOC, ref)):
            doc, line = map(int, match.groups())
            if line <= lengths.get(doc, 0):
                spans.append((doc, line, line))
        prefix = {**goal, 'guidance_sources': directives, 'reply_sources': prior_replies}
        references = {ref} if ref else set()
        if request.name:
            references = _named_references(goal, profile, documents, evidence, request.name, spans, aliases)
        directive = _instruction(prefix, profile, request, evidence, historical, references) if references else None
        if directive is not None:
            directives.append({**row, 'content': directive, 'steps_seen': row.get('steps_seen', row.get('ask_sequence'))})
            pending.pop(answer_to, None)
        elif answer_to is None:
            pending[row['citation']] = request if request.name else requests[row['citation']]
    first = next(iter(pending), None)
    question = f'請確認{first}要撤回哪筆紀錄。{_QUESTION_END}' if first else None
    return Projection({**goal, 'guidance_sources': directives, 'reply_sources': reply_rows},
                      question, tuple(dict.fromkeys(spans)), continued)
