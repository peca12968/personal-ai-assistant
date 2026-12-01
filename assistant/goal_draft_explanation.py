"""Explain a verified field comparison using only an explicit matching cause."""
import json
import re

from . import goal_chat_fields
from .goal_guidance_sources import standalone_clauses


MARK = 'source_draft_json_comparison_explanation_v1'
REPHRASE_MARK = 'source_draft_json_comparison_rephrase_v1'
REQUEST = re.compile(r'(?:請)?(?:另(?:請)?|一併)?說明變更原因(?:並(?:附(?:上)?|標示|列出|引用)(?:原文)?來源)?')
REPHRASE = re.compile(r'(?:請)?用(?:(?:較)?口語|自然)(?:的?語氣)?重述變更說明')
_NO_CAUSE = re.compile(r'未載明|未說明|無資料|原因不明|原因不詳|不明確|(?:尚|仍)?待.{0,16}(?:確認|查明|核對|調查)')
_SEPARATORS = re.compile(r'[\s,，、]+')


def _quoted(text):
    exact = re.escape(text)
    return rf'(?:「{exact}」|{exact})'


def literal_cause(text):
    reason = goal_chat_fields._literal(text.strip())
    return reason if reason is not None and not _NO_CAUSE.fullmatch(reason) else None


def claims(field, old, new, evidence):
    label = re.escape(field.label) if field.subject else _quoted(field.name)
    prefix = r'(?:本輪|本次)?\s*' + label + r'\s*'
    change = rf'由\s*{_quoted(old)}\s*(?:正式)?改為\s*{_quoted(new)}'
    after = re.compile(prefix + change + r'\s*[，,]\s*(?:變更)?原因(?:是|為|[：:])\s*(?P<cause>.+)')
    before = re.compile(prefix + r'因(?:為)?\s*(?P<cause>.+?)\s*[，,]\s*' + change)
    for text, citation, complete in evidence:
        if not complete:
            continue
        clauses = standalone_clauses(text)
        statements = [clause for _, clause, inquiry in clauses if not inquiry]
        if len(clauses) == len(statements) == 2:
            statements.append('，'.join(statements))
        for clause in statements:
            match = after.fullmatch(clause) or before.fullmatch(clause)
            if match and (reason := literal_cause(match['cause'])) is not None:
                yield reason, citation


def _causes(field, old, new, evidence):
    found = {}
    for reason, citation in claims(field, old, new, evidence):
        found.setdefault(reason, citation)
    return found


def describe(field, old, new, evidence):
    previous, prior_source = old
    current, current_source = new
    if previous == current:
        return f'{field.label}維持 {current}（前次 {prior_source}、現行 {current_source}）。'
    change = f'{field.label}由 {previous} {prior_source} 改為 {current} {current_source}。'
    causes = _causes(field, previous, current, evidence)
    if not causes:
        return change + '已查讀的資料未交代變更原因。'
    if len(causes) == 1:
        reason, source = next(iter(causes.items()))
        return change + f'原文記載變更原因為「{reason}」{source}。'
    alternatives = '、'.join(f'「{reason}」{source}' for reason, source in causes.items())
    return change + f'原文對變更原因有不同說法（{alternatives}）。'


def paraphrases(field, old, new, evidence):
    previous, prior_source = old
    current, current_source = new
    label = field.label
    if previous == current:
        return (f'{label}這次仍是 {current}（前次 {prior_source}、現行 {current_source}）。',
                f'{label}沒有變，前次是 {previous} {prior_source}，這次也確認為 {current} {current_source}。')
    a = f'{label}從 {previous} {prior_source} 改成 {current} {current_source}。'
    b = f'{label}先前是 {previous} {prior_source}，這次改為 {current} {current_source}。'
    causes = _causes(field, previous, current, evidence)
    if not causes:
        return a + '查過的資料沒有交代原因。', b + '目前讀到的原文沒有說明為什麼變更。'
    if len(causes) == 1:
        reason, source = next(iter(causes.items()))
        return a + f'原文說明是因為「{reason}」{source}。', b + f'原文列的原因是「{reason}」{source}。'
    accounts = '、'.join(f'「{reason}」{source}' for reason, source in causes.items())
    return (a + f'原因有不同的記載（{accounts}）。',
            b + f'原文的說法不一致（{accounts}）。')


def grouped_phrasings(field, old, new, groups, *, colloquial, exact_lead=False, withdrawals=(), cancellations=()):
    before, previous_source = old
    after, current_source = new
    if before == after:
        if colloquial and not exact_lead:
            return paraphrases(field, old, new, ())
        unchanged = describe(field, old, new, ())
        return (unchanged, unchanged) if colloquial else (unchanged,)
    label = field.label
    formal = f'{label}由 {before} {previous_source} 改為 {after} {current_source}。'
    if colloquial and not exact_lead:
        leads = (f'{label}從 {before} {previous_source} 改成 {after} {current_source}。',
                 f'{label}先前是 {before} {previous_source}，這次改為 {after} {current_source}。')
    else:
        leads = (formal,)
    accounts = '、'.join(f'「{reason}」{" ".join(sources)}' for reason, sources in groups)
    if len(groups) > 1:
        tail = f'原因記載不一致，現有資料無法判定。各說法為{accounts}。'
        conversational = f'現有資料無法判定原因，各來源說法不一致。查到的說法有{accounts}。'
    elif groups:
        tail = f'已核對的原因說法為{accounts}。'
        conversational = f'目前查到的原因說法是{accounts}。'
    else:
        tail = ('現有有效資料未交代變更原因。' if withdrawals else '已查讀的資料未交代變更原因。')
        conversational = '目前沒有可引用的變更原因。'
    withdrawn = f'已撤回的原因紀錄見{" ".join(withdrawals)}。' if withdrawals else ''
    if cancellations:
        withdrawn += f'取消原因更正的紀錄見{" ".join(cancellations)}。'
    if colloquial and exact_lead:
        return formal + tail + withdrawn, formal + conversational + withdrawn
    return tuple(lead + tail + withdrawn for lead in leads)


def choice_prompt(variants):
    options = [dict(zip(('A', 'B'), pair, strict=True)) for pair in variants]
    if len(options) == 1:
        return ('挑選較自然、清楚又簡潔的說明。只輸出一個大寫英文字母，選 A 或 B。不要附加任何文字。\n'
                + json.dumps(options, ensure_ascii=False))
    return ('為每列挑選一句最自然、清楚又簡潔的說明。只選 A 或 B，保留資料順序。'
            '整行只輸出 A 和 B，例如 AB。不要重寫說明或增減資料。\n'
            + json.dumps(options, ensure_ascii=False))


def choose(raw, variants):
    if not isinstance(raw, str) or len(raw) > 4000:
        return None
    selected = _SEPARATORS.sub('', raw)
    if len(selected) != len(variants) or not re.fullmatch('[AB]+', selected):
        return None
    return [pair[letter == 'B'] for pair, letter in zip(variants, selected, strict=True)]
