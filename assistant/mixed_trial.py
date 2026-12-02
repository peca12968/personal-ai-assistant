"""Bind a formal change and a single what-if to explicit clauses of one note."""

import re
import unicodedata

from . import exact_math
from .expression_math import check_cancel
from .goal_guidance_sources import standalone_clauses
from .response_delivery import digest


PLAN = 'document_calculation_mixed_trial_plan_v1'
RECEIPT = 'document_calculation_mixed_trial_receipt_v1'
FOLLOWUP_PLAN = 'document_calculation_formal_followup_plan_v1'
FOLLOWUP_RECEIPT = 'document_calculation_formal_followup_receipt_v1'
NAMED_FOLLOWUP_PLAN = 'document_calculation_formal_named_followup_plan_v1'
NAMED_FOLLOWUP_RECEIPT = 'document_calculation_formal_named_followup_receipt_v1'
FOLLOWUP_RECEIPTS = (FOLLOWUP_RECEIPT, NAMED_FOLLOWUP_RECEIPT)
TRIAL_READ_PLAN = 'document_calculation_formal_trial_read_plan_v1'
TRIAL_READ_RECEIPT = 'document_calculation_formal_trial_read_receipt_v1'
FORMAL_PLANS = (PLAN, FOLLOWUP_PLAN, NAMED_FOLLOWUP_PLAN, TRIAL_READ_PLAN)
PENDING_CHANGED = '待補的正式結果已變更。請重新載入對話，或指出要接續的正式結果 #編號。'
_REQUEST = re.compile(r'(?:請)?沿用文件試算[ \t]*#([1-9][0-9]{0,18})[，,][ \t]*核對正式更正與一次試算。\s+([\s\S]+)')
_FOLLOWUP = re.compile(r'(?:請)?(?:沿用正式結果[ \t]*#([1-9][0-9]{0,18})|以正式結果[ \t]*#([1-9][0-9]{0,18})[ \t]*為準)[，,][ \t]*([^\r\n]+)')
_NAMED_FOLLOWUP = re.compile(r'(?:請)?沿用「([^「」\x00-\x1f]{1,100})」的工作[，,][ \t]*([^\r\n]+)')
_TRIAL_READ = re.compile(r'(?:請)?只查正式結果[ \t]*#([1-9][0-9]{0,18})[ \t]*當時的一次試算。?')
_FIELD = r'(?:(\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}\])\s*的\s*)?「([\u3400-\u9fffA-Za-z0-9_]{1,24})」'
_NUMBER = r'(-?[0-9]{1,18}(?:\.[0-9]{1,8})?)'
_UNIT = r'([\u4e00-\u9fff]{1,8}|[A-Za-z]{1,8})'
_CHANGE = rf'\s*(?:正式改(?:為|用|成)|改(?:為|用|成)|更正為|為)\s*{_NUMBER}\s*{_UNIT}'
_FORMAL = re.compile(rf'正式(?:更新|更正|把|將)?\s*{_FIELD}{_CHANGE}')
_TRIAL = re.compile(rf'(?:假設|假如|如果|若)(?:把|將)?\s*{_FIELD}{_CHANGE}(?:[,;]\s*(?:只|僅)(?:做)?(?:一次)?試算)?')
_TRIAL_START = re.compile(r'假設|假如|如果|若')
_REJECTED_PROPOSAL = re.compile(r'(?:提案|群聊|有人(?:提議|建議|說))[^。]{1,300}(?:尚未核准|未採用|並未同意)')
_WITHDRAW = re.compile(rf'(?:正式)?撤回\s*{_FIELD}\s*(?:的)?正式值')
_CONFIRM = re.compile(rf'正式確認\s*{_FIELD}{_CHANGE}')
_PENDING_QUANTITY = re.compile(
    rf'(?:這個量|(?:剛才)?(?:還缺|缺少|待補|待確認)的(?:那筆|那欄|那個值))[ \t]*'
    rf'(?:補(?:上|成|為)?|填(?:上|為))[ \t]*{_NUMBER}[ \t]*{_UNIT}'
    r'(?:,[ \t]*(?:幫我|請)?(?:把(?:差額|合計|總額|結果))?(?:接著|繼續|再)?(?:算完|重算|計算))?')


def request(question):
    return _REQUEST.fullmatch(question) if isinstance(question, str) and len(question) <= 1800 else None


def followup(question):
    match = _FOLLOWUP.fullmatch(question) if isinstance(question, str) and len(question) <= 360 else None
    if match:
        return int(match[1] or match[2]), match[3]
    return None


def named_followup(question):
    match = _NAMED_FOLLOWUP.fullmatch(question) if isinstance(question, str) and len(question) <= 360 else None
    return match.groups() if match else None


def trial_read(question):
    match = _TRIAL_READ.fullmatch(question) if isinstance(question, str) and len(question) <= 64 else None
    return int(match[1]) if match else None


def operand_name(base, index):
    operands = base['operands']
    operand = operands[index]
    label = operand['label']
    name = f'「{label}」'
    if sum(row['label'] == label for row in operands) > 1:
        return f' {operand["citation"]} 的{name}'
    return name


def _resolve_operand(base, reference, field, pending=()):
    operands = base['operands']
    matches = [index for index, operand in enumerate(operands) if operand['label'] == field]
    if reference:
        matches = [index for index in matches if operands[index]['citation'] == reference]
        if not matches:
            raise ValueError('指定來源及欄位與保存算式中的欄位不符。請核對文件行號和欄名。')
    elif len(matches) > 1:
        candidates = [index for index in matches if index in pending]
        if len(candidates) == 1:
            return candidates[0]
        candidates = candidates or matches
        options = '或'.join(operand_name(base, index) for index in candidates)
        raise ValueError(f'「{field}」有多筆。請指定{options}。')
    if len(matches) != 1:
        raise ValueError('請指定保存算式中的唯一欄位。')
    return matches[0]


def pending_quantity(note):
    if not isinstance(note, str) or len(note) > 360 or '\n' in note or '\r' in note:
        return None
    clause = unicodedata.normalize('NFKC', note).strip().removesuffix('。')
    parsed = _PENDING_QUANTITY.fullmatch(clause)
    return parsed.groups() if parsed else None


def followup_action(note, base, values):
    pending = [index for index, value in enumerate(values) if value is None]
    if quantity := pending_quantity(note):
        if not pending:
            raise ValueError('目前沒有待補的正式值。')
        if len(pending) > 1:
            options = '或'.join(operand_name(base, index) for index in pending)
            raise ValueError(f'有多筆正式值待補。請指定{options}。')
        value, unit = quantity
        return dict(kind='confirm', operand_index=pending[0], quote=note, value=value, unit=unit)

    clause = unicodedata.normalize('NFKC', note).strip().removesuffix('。')
    for kind, pattern in (('trial', _TRIAL), ('withdraw', _WITHDRAW), ('confirm', _CONFIRM)):
        parsed = pattern.fullmatch(clause)
        if parsed:
            reference, field, *quantity = parsed.groups()
            index = _resolve_operand(base, reference, field, pending if kind == 'confirm' else ())
            action = dict(kind=kind, operand_index=index, quote=note)
            if quantity:
                action.update(value=quantity[0], unit=quantity[1])
            return action
    raise ValueError('請明寫一個試算值、撤回一個正式值，或確認一個待確認值。')


def updates(note, base):
    result = {'formal': [], 'trial': []}
    clauses = standalone_clauses(note)
    if not clauses:
        raise ValueError('請分開寫出正式更正及一次試算的原句。')
    for number, (offset, text, is_question) in enumerate(clauses, 1):
        normalized = unicodedata.normalize('NFKC', text)
        if not is_question and _REJECTED_PROPOSAL.fullmatch(normalized):
            continue
        trial = _TRIAL_START.match(normalized) is not None
        parsed = (_TRIAL if trial else _FORMAL).fullmatch(normalized) if not is_question else None
        if parsed is None:
            hint = '請確認一次試算的唯一數值及原算式中的完整欄位。' if trial else '請確認正式更正的欄位及唯一核定數值。'
            raise ValueError(f'第 {number} 句無法核對。{hint}')
        reference, field, value, unit = parsed.groups()
        try:
            index = _resolve_operand(base, reference, field)
        except ValueError as error:
            raise ValueError(f'第 {number} 句無法核對。{error}') from None
        result['trial' if trial else 'formal'].append({
            'operand_index': index, 'value': value, 'unit': unit,
            'clause': number, 'offset': offset, 'quote': text,
        })
    for role, label in (('formal', '正式更正'), ('trial', '一次試算')):
        matches = result[role]
        if not matches:
            raise ValueError(f'請確認{label}的欄位及唯一數值。')
        if len(matches) > 1:
            numbers = '、'.join(str(row['clause']) for row in matches)
            raise ValueError(f'{label}有多筆（第 {numbers} 句）。請保留唯一要採用的原句。')
    return {role: rows[0] for role, rows in result.items()}


def _quantity_value(quantity, converted):
    return quantity['converted']['exact'] if converted else quantity['value']


def formal_values(plan):
    from . import document_calculation

    base = plan['base']
    converted = base['schema'] == document_calculation.CONVERSION_PLAN
    values = [_quantity_value(row, converted) for row in plan['original']['observations']]
    change = plan['updates']['formal']
    values[change['operand_index']] = _quantity_value(document_calculation._scenario_quantity(base, change), converted)
    return values


def evaluate_followup(plan, cancel):
    named = plan['schema'] == NAMED_FOLLOWUP_PLAN
    if named:
        parsed = named_followup(plan['request'])
        directive = (plan['formal_source']['answer_id'], parsed[1]) if parsed else None
    else:
        directive = followup(plan['request'])
        if directive is None and pending_quantity(plan['request']):
            directive = plan['formal_source']['answer_id'], plan['request']
    base, action = plan['base'], plan['action']
    if (set(plan) != {'schema', 'request', 'base', 'documents', 'formal_source', 'root_answer_id', 'values', 'action'}
            or directive is None or directive[0] != plan['formal_source']['answer_id']
            or action != followup_action(directive[1], base, plan['values'])):
        raise ValueError('正式結果的接續原句與保存來源不符。')
    schema = NAMED_FOLLOWUP_RECEIPT if named else FOLLOWUP_RECEIPT
    return apply_followup(plan, cancel, schema)


def apply_followup(plan, cancel, schema):
    from . import document_calculation

    base, action = plan['base'], plan['action']
    values = plan['values'].copy()
    fields = [operand_name(base, index) for index in range(len(base['operands']))]
    if len(values) != len(fields) or len(fields) != 2:
        raise ValueError('正式結果與保存算式的欄位數不符。')
    unit = base['unit']
    index, kind = action['operand_index'], action['kind']
    pending = [field for field, value in zip(fields, values) if value is None]
    if kind == 'trial' and pending:
        raise ValueError(f'請先確認{"、".join(pending)}的正式值。')
    if kind == 'confirm' and values[index] is not None:
        raise ValueError(f'請提供待確認欄位{"、".join(pending)}的正式值。' if pending else '目前沒有待確認的正式值。')
    if kind == 'withdraw' and values[index] is None:
        raise ValueError(f'{fields[index]}已待確認。請提供正式值。')

    trial_result = None
    if kind == 'withdraw':
        values[index] = None
    else:
        quantity = document_calculation._scenario_quantity(base, action)
        if quantity['status'] != 'confirmed':
            raise ValueError(f'指定單位無法換算為「{unit}」。')
        amount = _quantity_value(quantity, base['schema'] == document_calculation.CONVERSION_PLAN)
        if kind == 'trial':
            trial_values = values.copy()
            trial_values[index] = amount
            trial_result = exact_math.calculate(dict(operation=base['operation'], values=trial_values))
        else:
            values[index] = amount

    result = None
    lines = [f'依本次原句「{action["quote"]}」。']
    if None in values:
        for field, value in zip(fields, values):
            if value is None:
                lines.append(f'請確認{field}的正式值。')
            else:
                quantity = exact_math.calculate(dict(operation='sum', values=[value]))
                lines.append(f'仍確認{field}為 {document_calculation._display_exact(quantity)} {unit}。')
    else:
        result = exact_math.calculate(dict(operation=base['operation'], values=values))
        lines.append(f'正式結果為 {document_calculation._display_exact(result)} {unit}。')
        if trial_result:
            lines.append(f'本次試算為 {document_calculation._display_exact(trial_result)} {unit}。')
    check_cancel(cancel)
    answer = '\n'.join(lines)
    return answer, dict(schema=schema, plan=plan, model_called=False, formal_values=values,
                        formal_result=result, trial_result=trial_result, output=answer, output_sha256=digest(answer))


def evaluate_trial_read(plan, cancel):
    from . import document_calculation

    selected = trial_read(plan['request'])
    if (set(plan) != {'schema', 'request', 'base', 'documents', 'formal_source', 'root_answer_id', 'values', 'saved_trial'}
            or selected is None or plan['formal_source']['answer_id'] != selected or not plan['saved_trial']):
        raise ValueError('一次試算查閱與保存來源不符。')
    amount = document_calculation._display_exact(plan['saved_trial'])
    answer = f'正式結果 #{selected} 當時的一次試算為 {amount} {plan["base"]["unit"]}。'
    check_cancel(cancel)
    return answer, dict(schema=TRIAL_READ_RECEIPT, plan=plan, model_called=False, output=answer,
                        output_sha256=digest(answer))


def evaluate(plan, cancel):
    from . import document_calculation

    directive = request(plan['request'])
    if (directive is None or set(plan) != {'schema', 'request', 'base', 'documents', 'original', 'scenario_source', 'updates'}
            or plan['scenario_source']['answer_id'] != int(directive[1])
            or set(plan['original']) != {'text', 'observations', 'result'}
            or plan['updates'] != updates(directive[2], plan['base'])):
        raise ValueError('正式更正與一次試算的保存來源不符。')
    base, original = plan['base'], plan['original']
    observations = original['observations']
    if not original['result'] or len(observations) != 2 or any(row['status'] != 'confirmed' for row in observations):
        raise ValueError('原先試算的文件值還有待核對欄位。請先完成原值核對。')
    converted = base['schema'] == document_calculation.CONVERSION_PLAN
    values = [row['converted']['exact'] if converted else row['value'] for row in observations]
    lines = ['依原試算保存的文件原值', original['text']]
    results = {}
    for role, label in (('formal', '正式更正'), ('trial', '一次試算')):
        change = plan['updates'][role]
        quantity = document_calculation._scenario_quantity(base, change)
        if quantity['status'] != 'confirmed':
            raise ValueError(f'第 {change["clause"]} 句的單位無法換算為「{base["unit"]}」。')
        values[change['operand_index']] = quantity['converted']['exact'] if converted else quantity['value']
        results[role] = exact_math.calculate({'operation': base['operation'], 'values': values.copy()})
        result = document_calculation._display_exact(results[role])
        lines.extend((f'{label}結果為 {result} {base["unit"]}。',
                      f'依據第 {change["clause"]} 句「{change["quote"]}」。'))
    check_cancel(cancel)
    answer = '\n'.join(lines)
    return answer, {'schema': RECEIPT, 'plan': plan, 'model_called': False, 'result': original['result'],
                    'formal_result': results['formal'], 'trial_result': results['trial'],
                    'output': answer, 'output_sha256': digest(answer)}
