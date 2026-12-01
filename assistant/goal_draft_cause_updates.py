"""Bind a reason correction or withdrawal to one verified original claim."""
from dataclasses import dataclass
import re

from . import goal_chat_fields, goal_draft_gates
from .goal_draft_explanation import literal_cause
from .goal_guidance_sources import standalone_clauses


MARK = 'source_draft_json_comparison_causes_v2'
REVISION_MARK = 'source_draft_json_comparison_causes_v3'
CANCELLATION_MARK = 'source_draft_json_comparison_causes_v4'
ASK_NOTE = '保留已核對的值，確認指定原因更正的原行。'
REQUEST = re.compile(r'(?:請)?逐項並列原因說法(?:及|與)來源')
EXACT_LEAD = re.compile(r'(?:請)?(?:逐字保留(?:已核對的)?前後值原句|前後值原句(?:請)?照抄(?:[，,]不要加標題)?)')
_SOURCE = r'(?P<source>\[D(?P<doc>[1-9]\d{0,11}):L(?P<line>[1-9]\d{0,11})\])'
_COMMAND = re.compile(r'正式更正[：:]?\s*(?P<label>.+?)由\s*(?P<old>.+?)\s*改為\s*(?P<new>.+?)\s*的原因\s*'
                      + _SOURCE + r'\s*為\s*(?P<reason>.+)')
_WITHDRAWALS = (
    re.compile(r'(?:請)?(?:正式)?撤回\s*(?P<label>.+?)的原因\s*' + _SOURCE),
    re.compile(r'(?P<label>.+?)的\s*' + _SOURCE + r'\s*那筆原因(?:先)?撤回'),
)
_NOTE = r'(?P<target>\[(?:更正|補充)#[1-9]\d{0,11}\])'
_CANCEL = re.compile(r'(?:請)?取消\s*' + _NOTE + r'\s*對(?P<label>.+?)的原因更正')
_CANCEL_QUESTION = re.compile(r'請核對(?P<label>.+?)要取消的原因更正編號「(?P<target>(?:更正|補充)#[1-9]\d{0,11})」'
                              r'（取消指示 (?P<cite>\[(?:更正|補充)#\d+\])）。請回覆包含欄位及更正引用的取消指示。')
_QUESTION = re.compile(r'請核對(?P<label>.+?)的原因(?P<verb>更正|撤回)(?P<cite>\[(?:更正|補充)#\d+\])'
                       r'（原行 D(?P<doc>\d+) 第 (?P<line>\d+) 行）。'
                       r'請回覆(?:包含前後值、原行及更正原因的完整指示|包含欄位和原行的完整撤回指示)。')
_PENDING = {'還沒確認', '還沒找到', '尚未確認', '待補'}


@dataclass(frozen=True)
class Update:
    field: goal_draft_gates.Field
    old: str | None
    new: str | None
    reason: str | None
    source: str
    span: tuple
    citation: str

    def question(self):
        verb, instruction = ('撤回', '包含欄位和原行的完整撤回指示') if self.reason is None else (
            '更正', '包含前後值、原行及更正原因的完整指示')
        return (f'請核對{self.field.label}的原因{verb}{self.citation}（原行 D{self.span[0]} 第 {self.span[1]} 行）。'
                f'請回覆{instruction}。')


@dataclass(frozen=True)
class Cancellation:
    field: goal_draft_gates.Field
    target: str
    citation: str

    def question(self):
        return (f'請核對{self.field.label}要取消的原因更正編號「{self.target[1:-1]}」（取消指示 {self.citation}）。'
                '請回覆包含欄位及更正引用的取消指示。')


@dataclass(frozen=True)
class Changes:
    updates: tuple
    replies: set
    withdrawal_seen: bool
    cancellations: tuple


def parse(clause, fields, citation, *, allow_withdrawal=False, allow_cancellation=False):
    if allow_cancellation and (cancel := _CANCEL.fullmatch(clause)):
        field = fields.get(cancel['label'].strip())
        return Cancellation(field, cancel['target'], citation) if field else None
    match = _COMMAND.fullmatch(clause)
    old = new = reason = None
    if match:
        old, new = (goal_chat_fields._literal(match[key].strip()) for key in ('old', 'new'))
        reason = literal_cause(match['reason'])
        if old is None or new is None or reason is None:
            return None
    elif allow_withdrawal:
        match = next((result for pattern in _WITHDRAWALS if (result := pattern.fullmatch(clause))), None)
    if not match or not (field := fields.get(match['label'].strip())):
        return None
    line = int(match['line'])
    return Update(field, old, new, reason, match['source'], (int(match['doc']), line, line), citation)


def collect(goal, fields, directives, ask_marks, *, allow_withdrawal=False, allow_cancellation=False):
    """Resolve updates in source order, including replies to verified questions."""
    events = [(row['notes_start'], row['content'], row['citation'], None) for row in directives]
    steps = {step['sequence']: step for step in goal['steps']}
    linked = set()
    for row in goal.get('reply_sources', ()):
        step = steps.get(row['ask_sequence'])
        if step and step['action']['note'] == ASK_NOTE and any(mark in step['observation'] for mark in ask_marks):
            question = _QUESTION.fullmatch(row['question'])
            if question is None and allow_cancellation:
                question = _CANCEL_QUESTION.fullmatch(row['question'])
            if question is None or question['label'] not in fields:
                return None
            events.append((row['notes_start'], row['answer'], row['citation'], question))
            linked.add(row['ask_sequence'])
    active, cancellations = {}, {}
    withdrawal_seen = False
    for _, body, citation, reply_to in sorted(events, key=lambda event: event[0]):
        clauses = standalone_clauses(body)
        cancel_reply = reply_to is not None and reply_to.re is _CANCEL_QUESTION
        if reply_to and (len(clauses) != 1 or clauses[0][2]):
            if cancel_reply:
                continue
            return None
        for _, clause, inquiry in clauses:
            if inquiry:
                continue
            item = parse(clause, fields, citation, allow_withdrawal=allow_withdrawal, allow_cancellation=allow_cancellation)
            if reply_to and clause in _PENDING:
                continue
            if cancel_reply:
                key = reply_to['cite'], reply_to['label'], f'[{reply_to["target"]}]'
                if key not in cancellations or cancellations[key][1] is not None:
                    return None
                if not isinstance(item, Cancellation) or item.field.label != reply_to['label']:
                    continue
                del cancellations[key]
            if isinstance(item, Cancellation):
                if reply_to and not cancel_reply:
                    return None
                key = citation, item.field.label, item.target
                if key in cancellations:
                    continue
                matches = [key for key, row in active.items()
                           if row.field == item.field and row.citation == item.target and row.reason is not None]
                original = active.pop(matches[0]) if len(matches) == 1 else None
                cancellations[key] = item, original
                continue
            if reply_to:
                prior = reply_to['cite'], reply_to['label'], f'[D{reply_to["doc"]}:L{reply_to["line"]}]'
                if (item is None or item.field.label != reply_to['label'] or prior not in active
                        or (item.reason is None) != (reply_to['verb'] == '撤回')):
                    return None
                active.pop(prior)
            if item:
                withdrawal_seen |= item.reason is None
                key = citation, item.field.label, item.source
                if key in active and active[key] != item:
                    return None
                active[key] = item
    latest = {(row.field, row.source): row for row in active.values()}
    return Changes(tuple(latest.values()), linked, withdrawal_seen, tuple(cancellations.values()))


def verified_groups(field, previous, current, claims, updates):
    """Retain independent support and apply only source-specific changes."""
    claims = list(dict.fromkeys(claims))
    withdrawals = set()
    for update in updates:
        if update.field != field:
            continue
        matching = [pair for pair in claims if pair[1] == update.source]
        changed_values = update.reason is not None and (update.old, update.new) != (previous, current)
        if len(matching) != 1 or changed_values:
            return (), (), update.question()
        claims.remove(matching[0])
        if update.reason is None:
            withdrawals.add(update.citation)
        else:
            claims.append((update.reason, update.citation))
    grouped = {}
    for reason, source in claims:
        grouped.setdefault(reason, set()).add(source)
    return (tuple((reason, tuple(sorted(sources))) for reason, sources in sorted(grouped.items())),
            tuple(sorted(withdrawals)), None)
