"""Answer a standalone provenance question from the preceding saved response."""
import re

from . import answer_runs, local_answer_receipts


MODE = 'local_web_answer_read'
FIELD = 'web_answer_read'
_PREVIOUS = r'(?:上一[則輪]|上一次|上次|剛才(?:的|那則|那個)?)(?:回答|回覆)'
_MODEL_QUERY = r'(?:是用|使用了?|用(?:了|的是|的)?|是)(?:哪個|哪一個|什麼)模型'
_USAGE_QUERY = r'(?:用(?:了)?|花(?:了)?|消耗(?:了)?)多少\s*tokens?'
_JOIN = r'[ \t]*(?:[，,、]|以及|[和及與])[ \t]*'
_MODEL = re.compile(_PREVIOUS + _MODEL_QUERY + r'[？?]?')
_USAGE = re.compile(_PREVIOUS + _USAGE_QUERY + r'[？?]?', re.IGNORECASE)
_COMBINED = re.compile(_PREVIOUS + r'(?:' + _MODEL_QUERY + _JOIN + _USAGE_QUERY + r'|'
                       + _USAGE_QUERY + _JOIN + _MODEL_QUERY + r'|的模型' + _JOIN
                       + r'\s*tokens?\s*用量)[？?]?', re.IGNORECASE)


def matches(question):
    request = question.strip()
    return any(pattern.fullmatch(request) for pattern in (_MODEL, _USAGE, _COMBINED))


def accepts_offline(engine, question):
    from .engine import IIS_CHAT_INTERFACE
    from scripts.learning.runtime import web_lookup_allowed

    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and matches(question)
            and web_lookup_allowed(lookup_only=True))


def capture(db, sid, user_message_id, question):
    from .html_chat import is_local_reply, model_reference

    row = db.execute('''SELECT m.id, CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
                        WHERE m.session_id=? AND m.role='assistant' AND m.id<?
                        ORDER BY m.id DESC LIMIT 1''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, user_message_id)).fetchone()
    plan = {'request': question, 'source_message_id': None, 'kind': 'missing', 'label': None, 'usage': None}
    if row is None:
        return plan
    plan.update(source_message_id=row[0], kind='unknown')
    if row[1] is None:
        return plan
    try:
        context = local_answer_receipts.load_context(row[1])
    except ValueError:
        return plan
    if not isinstance(context, dict):
        return plan
    reference = model_reference(context.get('engine_selection'))
    label = reference[1] if reference else None
    if context.get(answer_runs.ORIGIN_FIELD) == 'model':
        plan.update(kind='model', label=label, usage=answer_runs.checked_token_usage(context.get(answer_runs.USAGE_FIELD)))
    elif is_local_reply(context):
        plan['kind'] = 'local'
    elif label:
        plan.update(kind='selection', label=label)
    return plan


def _usage_answer(usage):
    return (f'上一則已保存的回答用量為輸入 {usage["input_tokens"]:,} tokens，回覆 {usage["output_tokens"]:,} tokens。'
            if usage else '上一則已保存的回答沒有記錄模型 token 用量。')


def evaluate(plan):
    kind, label, usage = plan['kind'], plan['label'], plan['usage']
    request = plan['request'].strip()
    if kind == 'missing':
        answer = '這段對話還沒有可核對的回答。'
    elif kind == 'local':
        answer = '上一則已保存的回答由本機程式提供。模型用量為輸入 0 tokens，回覆 0 tokens。'
    elif _USAGE.fullmatch(request):
        answer = _usage_answer(usage)
    elif kind == 'model':
        answer = f'上一則已保存的回答使用 {label}。' if label else '上一則已保存的回答由模型產生，版本未記錄。'
    elif kind == 'selection':
        answer = f'當時選用 {label}，上一則已保存的回答沒有記錄實際來源。'
    else:
        answer = '上一則已保存的回答來源未記錄。'
    if kind not in ('missing', 'local') and _COMBINED.fullmatch(request):
        answer += '\n' + _usage_answer(usage)
    return answer, {'plan': plan, 'output': answer}


def validate(receipt, delivered, question):
    if isinstance(receipt, dict) and isinstance(question, str) and matches(question):
        plan = receipt.get('plan')
        if isinstance(plan, dict) and set(plan) == {'request', 'source_message_id', 'kind', 'label', 'usage'}:
            kind, label, usage, mid = plan['kind'], plan['label'], plan['usage'], plan['source_message_id']
            if (plan['request'] == question and kind in ('missing', 'unknown', 'local', 'selection', 'model')
                    and (mid is None if kind == 'missing' else type(mid) is int and mid > 0)
                    and (label is None and kind != 'selection' or isinstance(label, str) and 0 < len(label) <= 140
                         and kind in ('model', 'selection'))
                    and (usage is None or kind == 'model' and answer_runs.checked_token_usage(usage))):
                expected, verified = evaluate(plan)
                if delivered == expected and receipt == verified:
                    return verified
    raise ValueError('歷史回答的文字或來源快照不符。')


def validate_origin(db, sid, user_message_id, plan):
    if capture(db, sid, user_message_id, plan['request']) != plan:
        raise ValueError('歷史回答與當時保存的來源不符。')
