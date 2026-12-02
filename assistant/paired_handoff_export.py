"""Export verified rows from a saved two-work handoff."""
import csv
import hashlib
import io
import re

from . import current_handoff_context, current_handoff_reply


POLICY = 'historical_two_work_handoff_csv_v1'
PARTIAL_POLICY = 'historical_two_work_confirmed_csv_v1'
POLICIES = (POLICY, PARTIAL_POLICY)
ERROR = '找不到這段對話已完成的指定交接。請核對答覆編號與待補欄位。'
PARTIAL_ERROR = '這段對話找不到指定交接，或該交接沒有已確認的工作可匯出。'
HEADERS = ('工作', '欄位', '交付值', '來源訊息編號')
_REQUEST = re.compile(
    r'(?:請)?(?:把|將)交接[ \t]+#([1-9][0-9]{0,18})([ \t]*的已確認工作)?[ \t]*(?:匯出成|匯出為|下載成|下載為)[ \t]*CSV'
    r'[。.，,；;][ \t]*(?:依序|按順序)(?:保留|列出)工作、欄位、交付值、來源訊息編號[。.]?', re.I)


def _target(request):
    match = _REQUEST.fullmatch(request) if isinstance(request, str) and len(request) <= 180 else None
    return (int(match[1]), PARTIAL_POLICY if match[2] else POLICY) if match else (None, None)


def source(request):
    return _target(request)[0]


def error(request):
    return PARTIAL_ERROR if _target(request)[1] == PARTIAL_POLICY else ERROR


def csv_text(plan):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(HEADERS)
    writer.writerows(plan['rows'])
    return stream.getvalue()


def _fingerprint(plan):
    return hashlib.sha256(csv_text(plan).encode('utf-8')).hexdigest()


def capture(db, sid, request, before, *, verified_selections=None):
    mid, policy = _target(request)
    if mid is None or not 0 < mid < min(before, 2**63):
        return None
    evidence = current_handoff_reply.saved_evidence(db, sid, mid, verified_selections=verified_selections)
    if evidence is None:
        return None
    pending = current_handoff_context.pending_work(evidence)
    rows = [[row['名稱'], evidence['欄位'], row['值'], row['訊息']]
            for row in evidence['工作'] if row['值'] is not None]
    if not rows or (pending is not None and policy == POLICY):
        return None
    plan = {'policy': policy, 'request': request, 'source': mid, 'rows': rows}
    if policy == PARTIAL_POLICY:
        plan['pending'] = pending
    plan['sha256'] = _fingerprint(plan)
    return plan


def output(plan):
    if plan['policy'] == PARTIAL_POLICY:
        text = f'交接 #{plan["source"]} 的已確認工作 CSV 可下載。'
        if plan['pending'] is not None:
            text += f'\n原交接待補「{plan["pending"]}」的「{plan["rows"][0][1]}」。'
        return text
    return f'交接 #{plan["source"]} 的原版 CSV 可下載。'


def validate(plan, delivered, request):
    mid, policy = _target(request)
    keys = {'policy', 'request', 'source', 'rows', 'sha256'}
    if policy == PARTIAL_POLICY:
        keys.add('pending')
    pending = plan.get('pending')
    count = 1 if pending is not None else 2
    if (mid is None or set(plan) != keys or plan['policy'] != policy
            or plan['request'] != request or type(plan['source']) is not int
            or mid != plan['source'] or not 0 < mid < 2**63
            or (pending is not None and (not isinstance(pending, str) or not pending.strip()))
            or not isinstance(plan['rows'], list) or len(plan['rows']) != count
            or any(not isinstance(row, list) or len(row) != 4
                   or any(not isinstance(value, str) or not value.strip() for value in row[:3])
                   or type(row[3]) is not int or not 0 < row[3] < mid for row in plan['rows'])
            or len({row[0] for row in plan['rows']}) != count or len({row[1] for row in plan['rows']}) != 1
            or any(row[0] == pending for row in plan['rows'])
            or plan['sha256'] != _fingerprint(plan) or delivered != output(plan)):
        raise ValueError(error(request))


def validate_origin(db, sid, before, plan, *, verified_selections=None):
    if capture(db, sid, plan['request'], before, verified_selections=verified_selections) != plan:
        raise ValueError(error(plan['request']))
