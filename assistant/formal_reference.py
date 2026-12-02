"""Parse and render explicitly confirmed references within a formal calculation."""

import re
import unicodedata

from . import exact_math
from .expression_math import check_cancel
from .response_delivery import digest


PLAN = 'document_calculation_formal_reference_plan_v1'
RECEIPT = 'document_calculation_formal_reference_receipt_v1'
BINDINGS = ('bind_formal', 'bind_trial', 'clear', 'cancel_trial')
_ALIAS = r'(?:『那筆』|「那筆」)'
_REFERENCE = r'(\[D[1-9][0-9]{0,11}:L[1-9][0-9]{0,11}\])'
_FIELD = r'「([\u3400-\u9fffA-Za-z0-9_]{1,24})」'
_FORMAL = re.compile(rf'我確認{_ALIAS}(?:改)?指[ \t]+{_REFERENCE}[ \t]*的[ \t]*{_FIELD}[ \t]*正式值。?')
_TRIAL = re.compile(rf'我確認{_ALIAS}(?:改)?指[ \t]*一次試算[ \t]*#([1-9][0-9]{{0,18}})。?')
_CLEAR = re.compile(rf'我撤回{_ALIAS}的指代。?')
_CANCEL = re.compile(r'那筆(?:先|暫時)?取消,[ \t]*現在(?:還)?可以(?:交單|交件)嗎\?')


def request(question):
    from . import mixed_trial

    if not isinstance(question, str) or not 1 <= len(question) <= 360:
        return None
    selector, note = mixed_trial.followup(question) or mixed_trial.named_followup(question) or (None, question)
    text = unicodedata.normalize('NFKC', note).strip()
    if match := _FORMAL.fullmatch(text):
        return selector, note, 'bind_formal', match.groups()
    if match := _TRIAL.fullmatch(text):
        return selector, note, 'bind_trial', int(match[1])
    if _CLEAR.fullmatch(text):
        return selector, note, 'clear', None
    if _CANCEL.fullmatch(text):
        return selector, note, 'cancel', None
    return None


def evaluate(plan, cancel):
    from . import document_calculation, mixed_trial

    directive = request(plan['request'])
    action = plan['action']
    kind = action['kind']
    if (set(plan) != {'schema', 'request', 'base', 'documents', 'formal_source', 'root_answer_id',
                     'values', 'action', 'alias_source'} or not directive or action['quote'] != directive[1]):
        raise ValueError('保存的指代與本次原話不符。')
    command_kind = 'cancel' if kind in ('withdraw', 'cancel_trial', 'clarify_work', 'clarify_source') else kind
    if directive[2] != command_kind:
        raise ValueError('保存的指代動作與原話不符。')
    if kind in ('bind_formal', 'withdraw'):
        index = action.get('operand_index')
        if type(index) is not int or not 0 <= index < len(plan['base']['operands']):
            raise ValueError('保存的正式欄位無法核對。')
    if kind == 'withdraw':
        if plan['alias_source'] is None:
            raise ValueError('撤回正式值需要仍有效的指代。')
        return mixed_trial.apply_followup(plan, cancel, RECEIPT)
    if kind == 'bind_formal':
        operand = plan['base']['operands'][index]
        generation = action.get('generation')
        if ((operand['citation'], operand['label']) != directive[3] or plan['values'][index] is None
                or type(generation) is not int or generation <= 0):
            raise ValueError('指代需要可核對的正式欄位。')
        answer = f'已確認「那筆」指 {operand["citation"]} 的「{operand["label"]}」正式值。'
    elif kind == 'bind_trial':
        if action['trial_id'] != directive[3]:
            raise ValueError('保存的一次試算與原話不符。')
        answer = f'已確認「那筆」指一次試算 #{action["trial_id"]}。'
    elif kind == 'clear':
        answer = '已清除這份工作的「那筆」指代。'
    elif kind == 'cancel_trial':
        answer = f'已取消將試算 #{action["trial_id"]} 用於本次交單。原試算仍可查閱。'
        if None in plan['values']:
            missing = [mixed_trial.operand_name(plan['base'], i) for i, value in enumerate(plan['values'])
                       if value is None]
            answer += f'交單前請確認{"、".join(missing)}的正式值。'
        else:
            formal = exact_math.calculate(dict(operation=plan['base']['operation'], values=plan['values']))
            answer += f'目前正式結果為 {document_calculation._display_exact(formal)} {plan["base"]["unit"]}。'
    elif kind == 'clarify_work':
        answer = '請指出要接續的文件名稱或正式結果 #編號。'
    elif kind == 'clarify_source':
        answer = f'請確認「那筆」是正式結果 #{plan["formal_source"]["answer_id"]} 的哪個欄位，或哪一則一次試算。'
    else:
        raise ValueError('無法核對保存的指代處理。')
    check_cancel(cancel)
    return answer, dict(schema=RECEIPT, plan=plan, model_called=False, output=answer, output_sha256=digest(answer))
