"""Bind explicit English naming decisions to the three fields of one original notice."""
from dataclasses import dataclass
import json
import re

from .access_translation import valid_fragment
from .goal_guidance_sources import standalone_clauses
from .notice_action_translation import source_action, source_frame


PROPOSAL = 'notice_terms_v1'
QUESTION = 'notice_terms_question_v1'
REUSE = 'notice_terms_reuse_v1'
RECEIPTS = {PROPOSAL, QUESTION, REUSE}
KEYS = ('subject', 'first_check', 'second_check')
_CHECK_SPLIT = re.compile(r'以及|及|與|和')
_CHECK_CLAUSE = re.compile(r'核對|查核|檢查|確認|比對|是否|無需|不需|另須|才能')
_FIELD = r'「(?P<field>[^「」\r\n]{1,90})」'
_ASSIGN = re.compile(rf'(?:請)?(?:將|把)?{_FIELD}(?:的)?(?:英譯|英文譯名)'
                     r'(?:請用|採用|用|改為|改成|(?:正式)?更正為|定為)「(?P<value>[^「」\r\n]{1,160})」')
_WITHDRAW = re.compile(rf'(?:請)?撤回{_FIELD}(?:的)?指定(?:英譯|英文譯名)')
_NOT_A_TERM = re.compile(r'(?<![\w-])(?:before|after|but|or|not|never|then|unless|must|should|cannot|'
                         r'maybe|perhaps|probably|unsure|I think|publicly|staff only|employees only)(?![\w-])', re.I)
_ACTIONS = {
    'print': 'start bulk printing of {subject}',
    'produce': 'start mass production of {subject}',
    'public': 'make {subject} publicly available for download',
    'staff': 'make {subject} available for download by staff only',
}
_CHECK_VERBS = {'核對': 'Check', '查核': 'Verify', '確認': 'Confirm', '檢查': 'Check', '比對': 'Cross-check'}


def phrase(value):
    return valid_fragment(value) and not _NOT_A_TERM.search(value)


def question(source):
    return f'請提供這份公告中「{source}」要採用的英文片語。'


@dataclass(frozen=True)
class Terms:
    fields: dict[str, str]
    confirmed: dict[str, str]
    waiting: tuple[str, ...]
    action: str
    verify: str

    @property
    def missing(self):
        return tuple(key for key in self.fields if key not in self.confirmed)

    def prompt(self, error=None):
        requested = [self.fields[key] for key in self.missing]
        context = [value for key, value in self.fields.items() if key in self.confirmed]
        if len(requested) == 1:
            data = {'待譯欄位': requested[0], '同一公告的其他欄位': context}
            instruction = ('把指定的單一中文名詞片語譯成英文，保留物品、欄位種類與限定詞。'
                           '例如「文件條碼」是 the document barcode。只回 JSON {"phrase":"英文片語"}。')
        else:
            data = {'待譯欄位': requested, '同一公告的其他欄位': context}
            instruction = ('按原順序把兩個待譯欄位分別譯成英文名詞片語，保留欄位種類與限定詞。'
                           '只回 JSON {"phrases":["第一項英文片語","第二項英文片語"]}。')
        if error:
            data['上次問題'] = error
        return (instruction + '其他欄位只供理解。若待譯詞義不明，只回 {"question":"一個明確問題"}。\n'
                + json.dumps(data, ensure_ascii=False))

    def bind(self, response):
        missing = self.missing
        if isinstance(response, dict):
            if len(missing) == 1 and set(response) == {'phrase'}:
                return {missing[0]: response['phrase']}
            multiple = response.get('phrases')
            if (len(missing) > 1 and set(response) == {'phrases'} and isinstance(multiple, list)
                    and len(multiple) == len(missing)):
                return dict(zip(missing, multiple, strict=True))
        raise ValueError('請依序提供這份公告尚無指定英譯的欄位片語。')

    def render(self, values):
        if self.waiting or not isinstance(values, dict) or set(values) != set(self.missing):
            raise ValueError('請只提供這份公告尚無指定英譯的欄位。')
        if not all(phrase(value) for value in values.values()):
            raise ValueError('公告各欄位須為可辨認的單行英文名詞片語。')
        terms = {**values, **self.confirmed}
        if values and len({value.casefold() for value in terms.values()}) != len(KEYS):
            raise ValueError('公告的對象與兩個核對欄位須各自翻譯。')
        action = _ACTIONS[self.action].format(subject=terms['subject'])
        return f'{self.verify} {terms["first_check"]} and {terms["second_check"]} before you {action}.'


def source_fields(text):
    frame = source_frame(text)
    if frame is None:
        return None
    checks = tuple(part.strip() for part in _CHECK_SPLIT.split(frame['checks']))
    fields = (frame['subject'].strip(), *checks)
    if len(checks) != 2 or len(set(fields)) != len(KEYS) or not all(fields) or _CHECK_CLAUSE.search(frame['checks']):
        return None
    return dict(zip(KEYS, fields, strict=True)), frame['check_verb']


def changes(note, names, waiting):
    text = note.get('回覆', note.get('補充', '')).strip()
    awaiting = next((field for field in waiting if note.get('問題') == question(field)), None)
    if awaiting and phrase(text) and not re.search(r'[/,]', text):
        return {names[awaiting]: {text}}
    clauses = standalone_clauses(text)
    if not clauses:
        return {} if awaiting else None
    updates = {}
    for _, clause, inquiry in clauses:
        if inquiry:
            return {} if awaiting else None
        if match := _ASSIGN.fullmatch(clause):
            value = match['value']
            if not phrase(value):
                return {} if awaiting else None
        elif match := _WITHDRAW.fullmatch(clause):
            value = None
        else:
            return {} if awaiting else None
        if key := names.get(match['field']):
            updates.setdefault(key, set()).add(value)
    return updates


def decision(text, notes):
    if not notes or (parsed := source_fields(text)) is None:
        return None
    fields, verify = parsed
    names = {value: key for key, value in fields.items()}
    confirmed = {}
    waiting = set()
    for note in notes:
        updates = changes(note, names, tuple(fields[key] for key in fields if key in waiting))
        if updates is None:
            return None
        for key, values in updates.items():
            value = next(iter(values)) if len(values) == 1 else None
            if value is None:
                confirmed.pop(key, None)
                waiting.add(key)
            else:
                confirmed[key] = value
                waiting.discard(key)
    if confirmed or waiting:
        return Terms(fields, confirmed, tuple(key for key in fields if key in waiting), source_action(text), _CHECK_VERBS[verify])
    return None
