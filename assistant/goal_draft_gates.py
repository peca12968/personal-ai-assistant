"""Resolve explicitly named prerequisites for a document-based draft."""
from dataclasses import dataclass
import re

from . import goal_chat_fields, goal_guidance_sources, goal_sources


ASK_MARK = 'source_draft_question_v2'
DOCUMENT_HISTORY_ASK_MARK = 'source_draft_history_document_question_v1'
EXPLANATION_ASK_MARK = 'source_draft_history_explanation_question_v1'
REPHRASE_ASK_MARK = 'source_draft_history_rephrase_question_v1'
CAUSE_ASK_MARK = 'source_draft_history_causes_question_v2'
CAUSE_REVISION_ASK_MARK = 'source_draft_history_causes_question_v3'
CAUSE_CANCELLATION_ASK_MARK = 'source_draft_history_causes_question_v4'
REFERENCE_WITHDRAWAL_ASK_MARK = 'source_draft_history_causes_question_v5'
FOCUS_WITHDRAWAL_ASK_MARK = 'source_draft_history_causes_question_v6'
NAMED_FOCUS_WITHDRAWAL_ASK_MARK = 'source_draft_history_causes_question_v7'
ALIAS_FOCUS_WITHDRAWAL_ASK_MARK = 'source_draft_history_causes_question_v8'
CONTINUITY_FOCUS_WITHDRAWAL_ASK_MARK = 'source_draft_history_causes_question_v9'
ASK_NOTE = '交件所需的欄位仍待核定，保留已核對的原文。'
LABEL = r'[A-Za-z0-9\u3400-\u9fff][A-Za-z0-9\u3400-\u9fff ·_-]{1,39}?'
_QUOTED = rf'「{LABEL}」(?:\s*的\s*「{LABEL}」)?'
_JOIN = r'\s*(?:、|以及|與|及|和)\s*'
_RULE = re.compile(rf'^(?:須等|需等|必須等|等|待)?(?P<targets>{_QUOTED}(?:{_JOIN}{_QUOTED})*|{LABEL})'
                   r'(?:正式)?(?:核定|確認)(?:之後|完成後|後)才(?:可|能)(?:交件|交付|定稿)$')
_CURRENT = r'(?:本輪|本次|本批|當前|現在)?\s*'
_FORMAL = r'(?:正式(?:更正|確認)\s*[：:]\s*)?'


@dataclass(frozen=True)
class Field:
    name: str
    subject: str = ''

    @property
    def label(self):
        field = f'「{self.name}」'
        return f'「{self.subject}」的{field}' if self.subject else field

    @property
    def question(self):
        example = f'『{self.label}已核定為…』' if self.subject else f'「{self.name}已核定為…」'
        return f'請提供{self.label}的核定值（回覆{example}）。'

    def records(self, text, *, user=False):
        label = rf'「{re.escape(self.name)}」'
        target = (rf'「{re.escape(self.subject)}」\s*的\s*{label}' if self.subject
                  else rf'(?:{label}|{re.escape(self.name)})')
        prefix = _CURRENT + target + r'\s*'
        normal = prefix + r'(?:已(?:正式)?|正式)?(?:核定為|確認為|核定值為|核定值是)\s*(.+)'
        correction = rf'(?:正式更正\s*[：:]\s*{prefix}(?:正式)?改為|{prefix}正式改為)\s*(.+)'
        pending = prefix + r'(?:尚未|仍未|未|尚待|仍待|待)(?:核定|確認)'
        withdrawal = rf'撤回\s*{target}\s*的(?:正式)?(?:核定|確認)'
        for _, clause, inquiry in goal_guidance_sources.standalone_clauses(text):
            if inquiry:
                continue
            match = re.fullmatch((_FORMAL if user else '') + normal, clause)
            if user and not match:
                match = re.fullmatch(correction, clause)
            if match:
                yield goal_chat_fields._literal(match[1].strip())
            elif re.fullmatch(pending, clause) or user and re.fullmatch(withdrawal, clause):
                yield None


def _fields(directives):
    for text in directives:
        for _, clause, inquiry in goal_guidance_sources.standalone_clauses(text):
            if inquiry or not (match := _RULE.fullmatch(clause)):
                continue
            targets = match['targets']
            if not targets.startswith('「'):
                yield Field(targets.strip())
                continue
            yield from quoted_fields(targets)


def quoted_fields(targets):
    for target in re.finditer(_QUOTED, targets):
        *subject, name = re.findall(r'「([^」]+)」', target[0])
        yield Field(name.strip(), subject[0].strip() if subject else '')


def declared(goal):
    return tuple(dict.fromkeys(_fields([goal['objective'], *(row['content'] for row in goal.get('guidance_sources', ()))])))


def _confirmed(known):
    if known and known[0][0] is not None and all(value == known[0][0] for value, _ in known):
        return known[0]
    return None


def resolve(goal, evidence, *, previous=None):
    guidance = goal.get('guidance_sources', ())
    fields = declared(goal)
    if not fields:
        return [], [], evidence
    newest = max(step['sequence'] for step in goal['steps']
                 if step['action']['tool'] == goal_sources.REQUIRED_SUPPLEMENT and 'replaces' in step['action']['args'])
    steps = {step['sequence']: step for step in goal['steps']}
    by_question = {field.question: field for field in fields}
    user = [(row['notes_start'], row['citation'], row['content'], None, False) for row in guidance
            if row['steps_seen'] >= newest]
    for row in goal.get('reply_sources', ()):
        step = steps.get(row['ask_sequence'])
        current = by_question.get(row['question'])
        if row['ask_sequence'] <= newest or not step or not current or step['action']['note'] != ASK_NOTE:
            continue
        legacy = not any(mark in step['observation'] for mark in
                         (ASK_MARK, DOCUMENT_HISTORY_ASK_MARK, EXPLANATION_ASK_MARK, REPHRASE_ASK_MARK, CAUSE_ASK_MARK,
                          CAUSE_REVISION_ASK_MARK, CAUSE_CANCELLATION_ASK_MARK, REFERENCE_WITHDRAWAL_ASK_MARK,
                          FOCUS_WITHDRAWAL_ASK_MARK, NAMED_FOCUS_WITHDRAWAL_ASK_MARK, ALIAS_FOCUS_WITHDRAWAL_ASK_MARK,
                          CONTINUITY_FOCUS_WITHDRAWAL_ASK_MARK))
        user.append((row['notes_start'], row['citation'], row['answer'], current, legacy))
    ordered = sorted(user, key=lambda row: row[0])
    confirmed, missing = [], []
    for field in fields:
        known = [(value, source) for text, source, complete in evidence if complete for value in field.records(text)]
        accepted = []
        for _, source, text, asked, legacy in ordered:
            if legacy and asked != field:
                continue
            stated = list(field.records(text, user=True))
            if stated or asked == field:
                if previous is not None and (prior := _confirmed(known)) is not None:
                    accepted.append(prior)
                known = [(value, source) for value in stated]
        if current := _confirmed(known):
            value, source = current
            if previous is not None and accepted:
                previous[field.subject, field.name] = tuple(accepted)
            record = {'欄位': field.name, '值': value, '來源': source}
            if field.subject:
                record['對象'] = field.subject
            confirmed.append(record)
        else:
            missing.append(field)
    return confirmed, missing, list(_independent_evidence(evidence, fields))


def _independent_evidence(evidence, fields):
    for text, citation, complete in evidence:
        clauses = goal_guidance_sources.standalone_clauses(text) if complete else ()
        remaining = [clause for _, clause, inquiry in clauses
                     if inquiry or not any(tuple(field.records(clause)) for field in fields)]
        if len(remaining) == len(clauses):
            yield text, citation, complete
        else:
            for clause in remaining:
                yield clause, citation, complete


def display(record):
    field = Field(record['欄位'], record.get('對象', ''))
    return f'{field.label}已核定為 {record["值"]}。 {record["來源"]}'
