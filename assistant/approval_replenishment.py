"""Continue a decision lookup with a newly supplied, authorized code source."""
import re

from . import approval_ledger as ledger, document_line_copy, local_answer_receipts


SCHEMA = 'approval_ledger_replenish_v5'
_REQUEST = re.compile(rf'接續決議核對[ \t]*#(?P<parent>[1-9][0-9]{{0,18}})[，,][ \t]*'
                      rf'(?:依台帳[ \t]*(?P<authority>{ledger._REFERENCE})[ \t]*)?'
                      rf'補件[ \t]*(?P<replacement>{ledger._REFERENCE})[。.]?', re.I)
_PARENT = '請指定本對話內原先缺少有效代碼來源的決議核對答覆。'
_INVALID = '決議補件與保存的原文、來源或結果不符。'


def matches(question):
    return isinstance(question, str) and _REQUEST.fullmatch(question) is not None


def pending(receipt):
    if not isinstance(receipt, dict) or not isinstance(plan := receipt.get('plan'), dict):
        return False
    if plan.get('schema') != ledger.FALLBACK_SCHEMA or not isinstance(result := receipt.get('result'), dict):
        return False
    return result.get('status') == 'fallback_missing' or (
        result.get('status') == 'fallback_not_authorized' and result.get('role') == 'backup' and bool(result.get('unavailable')))


def _parent(db, sid, parent, before):
    if not 0 < parent < min(before, 2**63):
        raise ValueError(_PARENT)
    row = db.execute("""SELECT c.payload FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id=? AND m.role='assistant'""", (sid, parent)).fetchone()
    context = local_answer_receipts.load_context(row[0]) if row else None
    if (not isinstance(context, dict) or context.get('response_mode') != ledger.MODE
            or not pending(context.get(ledger.FIELD))):
        raise ValueError(_PARENT)
    return local_answer_receipts.checked_row(
        db, parent, context, ledger.MODE, ledger.FIELD, ledger.validate, 'literal')['plan']


def validate_reference(db, sid, question, before):
    _parent(db, sid, int(_REQUEST.fullmatch(question)['parent']), before)


def _request(selected, previous):
    if selected is None or not isinstance(previous, dict) or previous.get('schema') != ledger.FALLBACK_SCHEMA:
        raise ValueError(_INVALID)
    _, checked = ledger.evaluate(previous)
    if not pending(checked):
        raise ValueError(_PARENT)
    original, inputs = ledger._fallback_request(previous['request'])
    authority = '逐字讀取 ' + selected['authority'].upper() if selected['authority'] else inputs['authority']
    lookups = {'authority': authority, 'replacement': '逐字讀取 ' + selected['replacement'].upper()}
    ledger._check_lookup_ranges(lookups.values())
    return original, lookups


def _older_authorization(previous, current):
    if not previous or not current:
        return False
    old_order = max(row[0] for row in previous)
    new_order = max(row[0] for row in current)
    return new_order < old_order or (new_order == old_order and
                                     ledger._authorization(previous)[0] != ledger._authorization(current)[0])


def _resolve(parsed, previous, selected, read):
    authority = read('authority')
    if authority['status'] != 'provided':
        return {'status': 'authority_missing', 'range': authority['selection']}
    older = previous['reads']['authority']
    if not selected['authority'] and authority != older:
        return {'status': 'authority_scope_changed', 'range': authority['selection']}
    old_permissions, permissions = {}, {}
    old_decisions, _, _ = ledger._records([older], parsed, authorizations=old_permissions)
    decisions, _, invalid = ledger._records([authority], parsed, authorizations=permissions)
    if invalid:
        return {'status': 'invalid_row', 'row': invalid}
    former, state = ledger._decision(old_decisions, []), ledger._decision(decisions, [])
    if state['status'] != 'missing_code':
        return state
    if state['order'] < former['order'] or (state['order'] == former['order'] and state['state'] != former['state']):
        return {**state, 'status': 'stale_authority', 'range': authority['selection']}

    selection = document_line_copy.parse('逐字讀取 ' + selected['replacement'].upper())[0]
    previous_rows = old_permissions.get(selection['document_id'], [])
    rows = permissions.get(selection['document_id'], [])
    authorization, lines = ledger._authorization(rows)
    evidence = {**state, 'authorization_lines': lines}
    if _older_authorization(previous_rows, rows):
        return {**evidence, 'status': 'stale_authorization', 'range': selection}
    if authorization != 'approved':
        return {**evidence, 'status': 'fallback_not_authorized', 'role': 'replacement',
                'range': selection, 'authorization': authorization}
    source = read('replacement')
    if source['status'] != 'provided':
        return {**evidence, 'status': 'fallback_missing', 'unavailable': [source['selection']]}
    _, mappings, invalid = ledger._records([source], parsed, mappings_only=True)
    if invalid:
        return {**evidence, 'status': 'invalid_row', 'row': invalid}
    return {**ledger._decision(decisions, mappings), 'authorization_lines': lines}


def capture(db, sid, question, *, before):
    selected = _REQUEST.fullmatch(question)
    parent = int(selected['parent'])
    previous = _parent(db, sid, parent, before)
    parsed, lookups = _request(selected, previous)
    return {'schema': SCHEMA, 'request': question, 'parent': parent, 'previous': previous,
            **ledger._capture_reads(db, sid, before, lookups, lambda read: _resolve(parsed, previous, selected, read))}


def evaluate(plan):
    if (set(plan) != {'schema', 'request', 'parent', 'previous', 'reads', 'documents'}
            or type(plan['parent']) is not int or not 0 < plan['parent'] < 2**63):
        raise ValueError(_INVALID)
    selected = _REQUEST.fullmatch(plan['request']) if isinstance(plan['request'], str) else None
    if selected is None or plan['parent'] != int(selected['parent']):
        raise ValueError(_INVALID)
    previous = plan['previous']
    parsed, lookups = _request(selected, previous)
    result = ledger._evaluate_reads(plan, lookups, lambda read: _resolve(parsed, previous, selected, read))
    status = result['status']
    if status in ('stale_authority', 'authority_scope_changed'):
        answer = '台帳範圍已改變或未涵蓋原決議。請指定現行台帳的完整決議與來源核准行。'
    elif status == 'stale_authorization':
        answer = '補件的來源核准紀錄早於或牴觸原台帳。請補上現行有效的來源核准紀錄。'
    else:
        answer = ledger._fallback_reply(parsed, result)
    return answer, {'plan': plan, 'result': result}


def validate_parent(db, sid, uid, plan):
    if _parent(db, sid, plan['parent'], uid) != plan['previous']:
        raise ValueError(_INVALID)
