"""Keep the confirmed action and required check in a scoped notice translation."""
from dataclasses import dataclass
import re

from .goal_guidance_sources import standalone_clauses

TERMS = 'access_terms_v1'
CHECKED_TERMS = 'access_terms_v2'
REPAIRED_TERM = 'access_term_repair_v1'
CARRIED_TERM = 'access_term_repair_v2'
REUSE_VERIFIED = 'access_verified_terms_v1'
REUSE_ISSUED = 'access_issued_terms_v1'
CLARIFICATION = 'access_question_v1'
SCOPED_CLARIFICATION = 'access_question_v2'
SCOPED_TERMS = 'access_renamed_terms_v1'
_NAME = r'[^\s「」『』，,。；;！!?？：:]{1,64}'
_SOURCE = re.compile(
    rf'(?:需要|需|須|必須)?核對(?P<checks>[^\r\n。！？]{{1,120}}?)(?:後)?[，,]'
    rf'才(?:可|能)(?:依|按)本次定案(?:開放|處理)(?P<subject>{_NAME})。?'
)
_ACTIONS = {
    'accept': ('(?:只|僅)?(?:開放受理|受理)(?:新的?)?使用申請|(?:只|僅)?開放使用申請',
               'open applications to use {subject}'),
    'approve': ('核准使用申請', 'approve applications to use {subject}'),
    'use': ('開放實際使用', 'open {subject} for actual use'),
}
_CLAUSE = r'(?:本件的|本次的)?{name}'
_DECISION = r'(?:已(?:正式)?定案(?:為)?|(?:審核已結束[，,])?正式(?:定案|更正)(?:為)?[：:]?)'
_LABEL = r'(?:正式(?:定案|更正)[：:])?'
_UNKNOWN = ('尚待確認是開放申請還是開放實際使用', '尚待確認', '本次定案已撤回', '這次的定案先撤回')
_OTHER_REPORT = re.compile(rf'(?P<subject>{_NAME})(?:已開放使用|正在受理新申請)')
_FRAGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9 &'’/()–\-,]*")
_CHECK_PART = re.compile(r'[\u4e00-\u9fffA-Za-z0-9 ]{1,60}')
_CHECK_SEPARATOR = re.compile(r'以及|及|與|和')
_CHECK_CLAUSE = re.compile(r'核對|檢查|確認|比對|是否|毋須|不必|無須|無需|不需|不用|不含')
_ENGLISH_SEPARATOR = re.compile(r',\s+(?:and\s+)?|\s+(?:and|&)\s+', re.I)
_IDENTIFIER = re.compile(r'(?:編號|號碼|代號|牌號|序號|證號|單號|款號|批號|識別號|標籤|標號|條碼)$')
_TIME_FIELD = re.compile(r'(開始|結束|截止)?(日期|時間|時段)$')
_PICKUP_AVAILABLE = r'(?:可領(?:取|回)?|可取(?:件|物))(?:的)?(時間|時段|日期)'
_AVAILABILITY = re.compile(rf'(?:{_PICKUP_AVAILABLE}|(?:可用|可借(?:用)?|可預約)(?:的)?(?:時間|時段|日期))$')
_PICKUP = re.compile(rf'(?:{_PICKUP_AVAILABLE}|(?:領取|領回|取件|取物)(?:的)?(?:時間|時段|日期))$')
_LITERAL_PICKUP = re.compile(_PICKUP_AVAILABLE)
_PICKUP_ENGLISH = {'時間': 'the available pickup time', '時段': 'the available pickup window',
                   '日期': 'the available pickup date'}
_RETURN = re.compile(r'(?:歸還|繳回|交回)(?:的)?(?:時間|時段|日期)$')
LITERAL_REPAIRS = {'借閱截止日期': 'the borrowing cutoff date'}
_DATE_TERMS = r'\b(?:dates?|days?)\b'
_TIME_TERMS = r'\b(?:times?|clock|hours?)\b'
_SLOT_TERMS = r'\b(?:slots?|periods?|hours|windows?|intervals?|time (?:frames?|ranges?))\b'
_BOUNDARIES = {
    '開始': ('開始 start 或 opening', r'\b(?:start\w*|open\w*|begin\w*|commenc\w*)\b'),
    '結束': ('結束 end 或 closing', r'\b(?:end\w*|clos\w*|finish\w*|conclu\w*)\b'),
    '截止': ('截止 cutoff 或 deadline', r'\b(?:cut.?off|deadline|clos\w*)\b'),
}


@dataclass(frozen=True)
class CheckField:
    source: str
    requirements: tuple[tuple[str, str], ...]
    forbidden: str = ''

    def verify(self, english):
        missing = [label for label, pattern in self.requirements if not re.search(pattern, english, re.I)]
        if missing:
            raise ValueError(f'「{self.source}」的譯文缺少 {"、".join(missing)}。')
        if self.forbidden and re.search(self.forbidden, english, re.I):
            raise ValueError(f'「{self.source}」的譯文混入了另一種日期或時間欄位。')


def check_field(source):
    if match := _TIME_FIELD.search(source):
        boundary, kind = match.groups()
        name, required = {'日期': ('date', _DATE_TERMS), '時間': ('time', _TIME_TERMS),
                          '時段': ('time slot', _SLOT_TERMS)}[kind]
        requirements = [(f'{kind} {name}', required)]
        if boundary:
            requirements.append(_BOUNDARIES[boundary])
        if _AVAILABILITY.search(source):
            availability = r'\b(?:availab\w*|permitt\w*|allow\w*|eligible)\b'
            if kind == '時段':
                availability += r'|\bwindows?\b'
            requirements.append(('可用性 available', availability))
        if _PICKUP.search(source):
            requirements.append(('取物 pickup 或 collection', r'\b(?:pick.?up|collect\w*|retriev\w*|claim\w*)\b'))
        if _RETURN.search(source):
            requirements.append(('歸還 return', r'\b(?:return\w*|drop.?off)\b'))
        return CheckField(source, tuple(requirements), _TIME_TERMS if kind == '日期' else _DATE_TERMS)
    if match := _IDENTIFIER.search(source):
        name, required = {
            '標籤': ('label 或 tag', r'\b(?:labels?|tags?|stickers?)\b'),
            '條碼': ('barcode', r'\bbar.?codes?\b'),
        }.get(match[0], ('number、code 或 ID', r'\b(?:numbers?|codes?|ids?|identif\w*|serials?|references?)\b'))
        return CheckField(source, ((f'{match[0]} {name}', required),))


def check_pair(checks):
    parts = [fragment.strip() for fragment in _CHECK_SEPARATOR.split(checks)]
    if (len(parts) != 2 or parts[0] == parts[1]
            or not all(_CHECK_PART.fullmatch(part) and not _CHECK_CLAUSE.search(part) for part in parts)):
        return None
    fields = tuple(check_field(part) for part in parts)
    if all(fields) and any(field.forbidden for field in fields):
        return fields


def bounded_phrase(value):
    return isinstance(value, str) and 1 <= len(value) <= 250 and value.strip() == value and value.isprintable()


def valid_fragment(value):
    return bounded_phrase(value) and bool(_FRAGMENT.fullmatch(value)) and bool(re.search(r'[A-Za-z]', value))


def bind_checks(proposal, fields):
    combined = proposal[TERMS]
    if not isinstance(combined, dict) or set(combined) != {'subject', 'checks'} or not valid_fragment(combined['checks']):
        raise ValueError('請依原文順序逐項提供兩項核對的英文片語。')
    phrases = _ENGLISH_SEPARATOR.split(combined['checks'])
    if len(phrases) != len(fields):
        raise ValueError('請依原文順序逐項提供兩項核對的英文片語。')
    for index, field in enumerate(fields):
        # These complete literal fields require no guess about the item or place.
        if match := _LITERAL_PICKUP.fullmatch(field.source):
            try:
                field.verify(phrases[index])
            except ValueError:
                phrases[index] = _PICKUP_ENGLISH[match[1]]
    return {CHECKED_TERMS: {'subject': combined['subject'], 'checks': phrases}}


@dataclass(frozen=True)
class AccessDecision:
    subject: str
    checks: str
    phase: str | None

    @property
    def fields(self):
        return check_pair(self.checks)

    def translation_parts(self, proposal):
        checked = set(proposal) == {CHECKED_TERMS}
        terms = proposal.get(CHECKED_TERMS if checked else TERMS)
        if not isinstance(terms, dict) or set(terms) != {'subject', 'checks'}:
            raise ValueError('請分別提供對象和核對項目的英文名詞片語。')
        subject, checks = terms['subject'], terms['checks']
        if checked:
            fields = self.fields
            if fields is None or not isinstance(checks, list) or len(checks) != len(fields):
                raise ValueError('請依原文順序逐項提供兩項核對的英文片語。')
        fragments = [subject, *checks] if checked else [subject, checks]
        suitable = bounded_phrase if checked else valid_fragment
        if (not all(map(suitable, fragments))
                or len({fragment.casefold() for fragment in fragments}) != len(fragments)):
            raise ValueError('請分別提供不含完整句子的英文對象和核對項目。')
        return subject, checks

    def term_sources(self):
        return [self.subject, *(field.source for field in self.fields)]

    def checked_errors(self, subject, checks):
        fields = [None, *self.fields]
        sources = self.term_sources()
        for index, (source, field, phrase) in enumerate(zip(sources, fields, [subject, *checks], strict=True)):
            if not valid_fragment(phrase):
                yield index, f'「{source}」須譯成英文名詞片語。'
            elif field is not None:
                try:
                    field.verify(phrase)
                except ValueError as exc:
                    yield index, str(exc)

    def repairable_term(self, proposal, *, allow_two_failures=False):
        if not isinstance(proposal, dict) or set(proposal) != {CHECKED_TERMS}:
            return None
        try:
            subject, checks = self.translation_parts(proposal)
        except ValueError:
            return None
        failures = list(self.checked_errors(subject, checks))
        if len(failures) == 1 or (allow_two_failures and len(failures) == 2):
            return failures[0]

    def render(self, proposal):
        subject, checks = self.translation_parts(proposal)
        checked = set(proposal) == {CHECKED_TERMS}
        if checked:
            if failure := next(self.checked_errors(subject, checks), None):
                raise ValueError(failure[1])
            checks = ' and '.join(map(lower_article, checks))
        action = _ACTIONS[self.phase][1].format(subject=lower_article(subject))
        return f'Check {lower_article(checks)} before you {action}.'


def lower_article(text):
    return re.sub(r'^(?:The|A|An)(?= )', lambda match: match[0].lower(), text)


def question(subject):
    return f'請確認「{subject}」這次定案是受理使用申請、核准使用申請，還是開放實際使用？'


def confirmed_note(text, phase):
    stages = {'accept': '只受理使用申請', 'approve': '核准使用申請', 'use': '開放實際使用'}
    if isinstance(phase, str) and phase in stages and (line := _SOURCE.fullmatch(text.strip())):
        return {'補充': f'{line["subject"]}已正式定案{stages[phase]}。'}


def decision(text, notes, *, accept_confirmed_prefix=False):
    if (line := _SOURCE.fullmatch(text.strip())) is None:
        return None
    subject = line['subject']
    named = _CLAUSE.format(name=re.escape(subject))
    action = '|'.join(f'(?P<{phase}>{pattern})' for phase, (pattern, _) in _ACTIONS.items())
    declared = re.compile(rf'(?:{named}{_DECISION}|正式(?:定案|更正)[：:]{named})(?:{action})'
                          rf'(?:[，,](?P<closed>{_NAME})尚未開放使用)?')
    prefix = r'(?:這次|是|已(?:正式)?)?' if accept_confirmed_prefix else r'(?:這次|是)?'
    direct_answer = re.compile(rf'{prefix}(?:{action})')
    pending = re.compile(rf'{_LABEL}{named}(?:{"|".join(_UNKNOWN)})')
    acceptance_context = re.compile(rf'個別申請尚待審核[，,](?P<short>{_NAME})還沒有開放使用')
    # Keep an earlier confirmation when a later note reports only another object.
    current = None
    for note in notes:
        clauses = standalone_clauses(note.get('回覆', note.get('補充', '')))
        if not clauses:
            return None
        states = set()
        has_acceptance_context = False
        for _, clause, is_question in clauses:
            if is_question:
                return None
            if note.get('問題') == question(subject) and (match := direct_answer.fullmatch(clause)):
                states.add(match.lastgroup)
            elif match := declared.fullmatch(clause):
                phase = next(phase for phase in _ACTIONS if match[phase] is not None)
                if (closed := match['closed']) and (phase == 'use' or not subject.endswith(closed)):
                    return None
                states.add(phase)
            elif pending.fullmatch(clause):
                states.add(None)
            elif ((other := _OTHER_REPORT.fullmatch(clause)) and subject not in other['subject']
                  and not subject.endswith(other['subject'])):
                continue
            elif (context := acceptance_context.fullmatch(clause)) and subject.endswith(context['short']):
                # A short object name can corroborate a confirmed acceptance only within this note.
                has_acceptance_context = True
            else:
                return None
        if has_acceptance_context and states != {'accept'}:
            return None
        if states:
            current = next(iter(states)) if len(states) == 1 else None
    return AccessDecision(subject, line['checks'], current)
