"""Look up the recorded provenance of a previous answer."""
import re

from . import answer_runs, local_answer_receipts


MODE = 'local_web_answer_read'
FIELD = 'web_answer_read'
UNAVAILABLE = '找不到可接續的來源查詢。請先查閱那則回答的模型、用量或耗時，再問同一則。'
ERROR = '歷史回答與當時保存的來源不符。'
_PREVIOUS = r'(?:上一[則輪]|上一次|上次|剛才(?:的|那則|那個)?)(?:回答|回覆)'
_SAME = r'(?:同一[則輪筆]|同一次)(?:(?:的)?(?:回答|回覆))?[ \t]*'
_MODEL_QUERY = r'(?:是用|使用了?|用(?:了|的是|的)?|是)(?:哪個|哪一個|什麼)模型'
_USAGE_QUERY = r'(?:用(?:了)?|花(?:了)?|消耗(?:了)?)多少\s*tokens?'
_JOIN = r'[ \t]*(?:[，,、]|以及|[和及與])[ \t]*'
_MODEL = re.compile(_PREVIOUS + _MODEL_QUERY + r'[？?]?')
_USAGE = re.compile(_PREVIOUS + _USAGE_QUERY + r'[？?]?', re.IGNORECASE)
_COMBINED_QUERY = (r'(?:' + _MODEL_QUERY + _JOIN + _USAGE_QUERY + r'|'
                   + _USAGE_QUERY + _JOIN + _MODEL_QUERY + r'|的模型' + _JOIN + r'\s*tokens?\s*用量)')
_COMBINED = re.compile(_PREVIOUS + _COMBINED_QUERY + r'[？?]?', re.IGNORECASE)
_SAME_MODEL = re.compile(_SAME + _MODEL_QUERY + r'[？?]?', re.IGNORECASE)
_SAME_USAGE = re.compile(_SAME + _USAGE_QUERY + r'[？?]?', re.IGNORECASE)
_SAME_COMBINED = re.compile(_SAME + _COMBINED_QUERY + r'[？?]?', re.IGNORECASE)
_TIMING_QUERY = (r'(?:(?P<slowest>哪(?:個|一個)階段(?:最久|花(?:了)?最久)|耗時最久的是哪(?:個|一個)階段)'
                 r'|(?P<stages>各階段(?:耗時|用了多久|花了多久)|每個階段(?:用了多久|花了多久)))')
_PREVIOUS_TIMING = re.compile(_PREVIOUS + _TIMING_QUERY + r'[？?]?')
_SAME_TIMING = re.compile(_SAME + _TIMING_QUERY + r'[？?]?')
_STAGE_LABELS = {
    'queued': '等待本機程序',
    'chat_context': '整理對話與輸入',
    'chat_checking': '核對模型設定與本機資源',
    'chat_preflight': '載入權重前核對輸入 token',
    'chat_launch': '啟動本機推理程序',
    'chat_listening': '等待本機推理服務開始回應',
    'chat_runtime': '初始化推理環境',
    'chat_assets': '核對模型權重檔案',
    'chat_tokenizing': '套用提示格式並計算 token',
    'chat_loading': '將模型載入 RAM 與顯存',
    'chat_initializing': '權重載入後初始化推理環境',
    'chat_prefill': '處理輸入並建立快取',
    'chat_generating': '逐步生成回覆',
    'chat_completing': '處理輸入與生成回覆',
    'chat_finalizing': '檢查並保存回覆',
}


def matches(question):
    request = question.strip()
    return any(pattern.fullmatch(request) for pattern in (_MODEL, _USAGE, _COMBINED))


def same_answer_requested(question):
    if not isinstance(question, str) or len(question) > 120:
        return False
    return any(pattern.fullmatch(question.strip()) for pattern in (_SAME_MODEL, _SAME_USAGE, _SAME_COMBINED, _SAME_TIMING))


def timing_request(question):
    if not isinstance(question, str) or len(question) > 120:
        return None
    text = question.strip()
    match = _PREVIOUS_TIMING.fullmatch(text) or _SAME_TIMING.fullmatch(text)
    return match.lastgroup if match else None


def pinned_request(question):
    return same_answer_requested(question) or timing_request(question) is not None


def accepts_offline(engine, question):
    from .engine import IIS_CHAT_INTERFACE
    from scripts.learning.runtime import web_lookup_allowed

    return (getattr(engine, 'interface', None) == IIS_CHAT_INTERFACE and matches(question)
            and web_lookup_allowed(lookup_only=True))


def _saved_context(raw):
    if raw is not None:
        try:
            context = local_answer_receipts.load_context(raw)
        except ValueError:
            return None
        if isinstance(context, dict):
            return context
    return None


def _capture_previous(db, sid, user_message_id, question):
    from .html_chat import is_local_reply, model_reference

    row = db.execute('''SELECT m.id, CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
                        WHERE m.session_id=? AND m.role='assistant' AND m.id<?
                        ORDER BY m.id DESC LIMIT 1''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, user_message_id)).fetchone()
    plan = {'request': question, 'source_message_id': None, 'kind': 'missing', 'label': None, 'usage': None}
    needs_timing = timing_request(question) is not None
    if needs_timing:
        plan['timing'] = None
    if row is None:
        return plan
    plan.update(source_message_id=row[0], kind='unknown')
    context = _saved_context(row[1])
    if context is None:
        return plan
    if needs_timing:
        plan['timing'] = answer_runs.checked_timing(context.get(answer_runs.TIMING_FIELD))
    reference = model_reference(context.get('engine_selection'))
    label = reference[1] if reference else None
    if context.get(answer_runs.ORIGIN_FIELD) == 'model':
        plan.update(kind='model', label=label, usage=answer_runs.checked_token_usage(context.get(answer_runs.USAGE_FIELD)))
    elif is_local_reply(context):
        plan['kind'] = 'local'
    elif label:
        plan.update(kind='selection', label=label)
    return plan


def _previous_message(db, sid, before):
    return db.execute('''SELECT m.id, m.role, CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                         FROM messages m LEFT JOIN answer_contexts c ON m.id=c.message_id
                         WHERE m.session_id=? AND m.id<? ORDER BY m.id DESC LIMIT 1''',
                      (local_answer_receipts.MAX_JSON_BYTES, sid, before)).fetchone()


def _answer_timing(db, sid, mid):
    row = db.execute('''SELECT CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
                        FROM messages m JOIN answer_contexts c ON c.message_id=m.id
                        WHERE m.session_id=? AND m.id=? AND m.role='assistant' ''',
                     (local_answer_receipts.MAX_JSON_BYTES, sid, mid)).fetchone()
    context = _saved_context(row[0]) if row is not None else None
    return answer_runs.checked_timing(context.get(answer_runs.TIMING_FIELD)) if context is not None else None


def _capture_same(db, sid, before, question):
    latest = _previous_message(db, sid, before)
    if latest is None:
        raise ValueError(UNAVAILABLE)
    parent = latest[0]
    inherited = None
    timing_plan = None
    needs_timing = timing_request(question) is not None
    row = latest
    # Answer IDs decrease through the chain. Verify each link without recursive calls.
    while row is not None and row[1] == 'assistant' and row[2] is not None:
        mid, _, raw = row
        context = local_answer_receipts.load_context(raw)
        if not isinstance(context, dict) or context.get('response_mode') != MODE:
            break
        owner = None

        def bind_question(db, session_id, uid, plan):
            nonlocal owner
            owner = _previous_message(db, sid, mid)
            if session_id != sid or owner is None or owner[:2] != (uid, 'user'):
                raise ValueError(ERROR)

        plan = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate,
                                                 validate_origin=bind_question)['plan']
        snapshot = {key: plan[key] for key in ('source_message_id', 'kind', 'label', 'usage')}
        if inherited is not None and inherited != snapshot:
            raise ValueError(ERROR)
        if 'timing' in plan:
            if timing_plan is not None and timing_plan['timing'] != plan['timing']:
                raise ValueError(ERROR)
            timing_plan = plan
        if plan['source_message_id'] is None:
            raise ValueError(UNAVAILABLE)
        inherited = snapshot
        if 'parent_message_id' not in plan:
            if _capture_previous(db, sid, owner[0], plan['request']) != plan:
                raise ValueError(ERROR)
            if needs_timing or timing_plan is not None:
                timing = plan['timing'] if 'timing' in plan else _answer_timing(db, sid, plan['source_message_id'])
                if timing_plan is not None and timing_plan['timing'] != timing:
                    raise ValueError(ERROR)
                if needs_timing:
                    snapshot['timing'] = timing
            return {**snapshot, 'request': question, 'parent_message_id': parent}
        row = _previous_message(db, sid, owner[0])
        if row is None or row[0] != plan['parent_message_id']:
            raise ValueError(ERROR)
    raise ValueError(UNAVAILABLE if inherited is None else ERROR)


def capture(db, sid, user_message_id, question):
    if same_answer_requested(question):
        return _capture_same(db, sid, user_message_id, question)
    return _capture_previous(db, sid, user_message_id, question)


def _usage_answer(usage, subject):
    if not usage:
        return f'{subject}沒有記錄模型 token 用量。'
    sent = usage['input_tokens']
    answer = f'{subject}用量為輸入 {sent:,} tokens，回覆 {usage["output_tokens"]:,} tokens。'
    if initial := usage.get('initial_input_tokens'):
        answer += f'當輪初版提示為 {initial:,} tokens，採用版少 {initial - sent:,} tokens。'
    return answer


def _duration(ms):
    seconds, fraction = divmod(ms, 1000)
    text = f'{seconds:,}.{fraction:03d}'.rstrip('0') if fraction else f'{seconds:,}'
    return f'{text} 秒'


def _timing_answer(plan, mode):
    subject = f'回答 #{plan["source_message_id"]}'
    timing = plan['timing']
    if timing is None:
        return f'{subject}沒有可核對的階段耗時紀錄。'
    durations = {}
    for phase in timing['stages']:
        stage = phase['stage']
        durations[stage] = durations.get(stage, 0) + phase['elapsed_ms']
    total = timing['total_ms']
    longest = max(durations.values())
    output = [f'{subject}總耗時 {_duration(total)}。']
    if total:
        names = [f'「{_STAGE_LABELS.get(stage, stage)}」' for stage, ms in durations.items() if ms == longest]
        timing_label = '各用時' if len(names) > 1 else '用時'
        output.append(f'{"、".join(names)}耗時最久，{timing_label} {_duration(longest)}。')
    else:
        output.append('紀錄中的各階段均為 0 秒。')
    if mode == 'stages':
        output.extend(f'{_STAGE_LABELS.get(stage, stage)} · {_duration(ms)}' for stage, ms in durations.items())
    elif 'chat_loading' in durations and durations['chat_loading'] != longest:
        output.append(f'模型載入用時 {_duration(durations["chat_loading"])}。')
    if inference := timing.get('inference'):
        output.append(f'引擎量測的推理分項為輸入處理 {_duration(inference["input_ms"])}、'
                      f'生成回覆 {_duration(inference["generation_ms"])}。')
    return '\n'.join(output)


def evaluate(plan):
    kind, label, usage = plan['kind'], plan['label'], plan['usage']
    request = plan['request'].strip()
    same = 'parent_message_id' in plan
    subject = f'回答 #{plan["source_message_id"]}' if same else '上一則已保存的回答'
    if kind == 'missing':
        answer = '這段對話還沒有可核對的回答。'
    elif 'timing' in plan:
        answer = _timing_answer(plan, timing_request(request))
    elif kind == 'local':
        answer = f'{subject}由本機程式提供。模型用量為輸入 0 tokens，回覆 0 tokens。'
    elif (_SAME_USAGE if same else _USAGE).fullmatch(request):
        answer = _usage_answer(usage, subject)
    elif kind == 'model':
        answer = f'{subject}使用 {label}。' if label else f'{subject}由模型產生，版本未記錄。'
    elif kind == 'selection':
        answer = f'當時選用 {label}，{subject}沒有記錄實際來源。'
    else:
        answer = f'{subject}來源未記錄。'
    if kind not in ('missing', 'local') and (_SAME_COMBINED if same else _COMBINED).fullmatch(request):
        answer += '\n' + _usage_answer(usage, subject)
    return answer, {'plan': plan, 'output': answer}


def validate(receipt, delivered, question):
    same = same_answer_requested(question)
    timing = timing_request(question)
    if isinstance(receipt, dict) and isinstance(question, str) and (same or timing or matches(question)):
        plan = receipt.get('plan')
        keys = {'request', 'source_message_id', 'kind', 'label', 'usage'}
        if same:
            keys.add('parent_message_id')
        if timing:
            keys.add('timing')
        if isinstance(plan, dict) and set(plan) == keys:
            kind, label, usage, mid = plan['kind'], plan['label'], plan['usage'], plan['source_message_id']
            parent = plan.get('parent_message_id')
            recorded_timing = plan.get('timing')
            if (plan['request'] == question and kind in ('missing', 'unknown', 'local', 'selection', 'model')
                    and (mid is None if kind == 'missing' else type(mid) is int and mid > 0)
                    and (not same or type(parent) is int and mid is not None and 0 < mid < parent < 2**63)
                    and (recorded_timing is None or mid is not None and answer_runs.checked_timing(recorded_timing) == recorded_timing)
                    and (label is None and kind != 'selection' or isinstance(label, str) and 0 < len(label) <= 140
                         and kind in ('model', 'selection'))
                    and (usage is None or kind == 'model' and answer_runs.checked_token_usage(usage) == usage)):
                expected, verified = evaluate(plan)
                if delivered == expected and receipt == verified:
                    return verified
    raise ValueError('歷史回答的文字或來源快照不符。')


def validate_origin(db, sid, user_message_id, plan):
    if capture(db, sid, user_message_id, plan['request']) != plan:
        raise ValueError(ERROR)
