"""Check an explicit text report format and unambiguously confirmed fields."""
from decimal import Decimal, InvalidOperation
import re

from . import work_plan_scope
from .acceptance import strict_json
from .goal_guidance_sources import standalone_clauses


GUIDANCE = ('report_json_keys 是使用者明列的最終報告欄位。finish.args.report 須為純 JSON 物件字串，'
            '頂層欄位與順序逐一相符。report_json_confirmations 中每個鍵須使用其對應的已確認值。'
            '純數值可用等值 JSON 數字。單位、名稱及代碼保留原文；引用時用該欄對應來源。缺必要資料時先問。')
MARK = 'report_json_bindings_v1'
_KEY = r'「[^「」\x00\r\n]{1,80}」'
_JSON = re.compile(rf'最後只輸出\s*JSON\s*物件[，,]\s*欄位依序為(?P<keys>{_KEY}(?:\s*[、，,]\s*{_KEY})*)', re.I)
_TEXT = re.compile(r'(?:最後只輸出\s*純文字|改用\s*純文字交付)')
_NUMBER = re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?')
_DECIMAL_TRANSLATION = str.maketrans('０１２３４５６７８９．－', '0123456789.-')


def json_keys(goal):
    if goal['file_delivery']:
        return None
    updates = [(row['notes_start'], row['answer']) for row in goal.get('reply_sources', ())]
    updates.extend((row['notes_start'], row['content']) for row in goal.get('guidance_sources', ()))
    keys = None
    for text in (goal['objective'], *(text for _, text in sorted(updates))):
        for _, clause, inquiry in standalone_clauses(text):
            if inquiry:
                continue
            if match := _JSON.fullmatch(clause):
                names = re.findall(r'「([^「」]+)」', match['keys'])
                if len(names) == len(set(names)):
                    keys = names
            elif _TEXT.fullmatch(clause):
                keys = None
    return keys


def bindings(keys, steps, scope):
    groups = {key: [] for key in keys}
    for question, target in work_plan_scope.confirmation_targets(steps, scope).items():
        name = work_plan_scope.full_confirmation_field(question)
        if name in groups:
            groups[name].append(target)
    checked = {}
    for name, targets in groups.items():
        if len(targets) != 1:
            continue
        group = targets[0]
        confirmed = group['confirmed']
        if (len(confirmed) == len(group['items']) and confirmed
                and len({(row['value'], row['citation'], row['sha256']) for row in confirmed}) == 1):
            checked[name] = confirmed[0]
    return checked


def _value_matches(actual, proof):
    expected, citation = proof['value'], proof['citation']
    if isinstance(actual, str):
        return actual == expected or (actual.endswith(citation) and actual.removesuffix(citation).rstrip() == expected)
    numeric = expected.translate(_DECIMAL_TRANSLATION)
    return type(actual) in (int, Decimal) and _NUMBER.fullmatch(numeric) is not None and actual == Decimal(numeric)


def check(report, keys, confirmed=None):
    try:
        value = strict_json(report, parse_float=Decimal)
    except (ValueError, RecursionError, InvalidOperation):
        raise ValueError('最終成果須為純 JSON 物件，請依指定欄位重新交付。') from None
    if not isinstance(value, dict) or list(value) != keys:
        raise ValueError('最終成果的 JSON 欄位順序須為 ' + '、'.join(f'「{key}」' for key in keys) + '。')
    mismatches = [key for key, proof in (confirmed or {}).items() if not _value_matches(value[key], proof)]
    if mismatches:
        raise ValueError('最終成果與已核對的欄位值不符：' + '、'.join(f'「{key}」' for key in mismatches) + '。')


def verify_saved(goal, prior, action, observation, replies, guidance):
    sequence = len(prior) + 1
    keys = json_keys({**goal, 'file_delivery': False,
                      'reply_sources': [row for row in replies if row['ask_sequence'] < sequence],
                      'guidance_sources': [row for row in guidance if row['steps_seen'] < sequence]})
    report = action['args'].get('report')
    if (not keys or action['tool'] != 'finish' or not isinstance(report, str)
            or observation.get('report') != report):
        raise ValueError('保存的 JSON 成果與對應交付步驟不符。')
    fields = bindings(keys, prior, observation.get('goal_conditions_sha256'))
    if not fields or observation[MARK] != {'keys': keys, 'fields': fields}:
        raise ValueError('保存的 JSON 欄位核對與實際確認資料不符。')
    check(report, keys, fields)
