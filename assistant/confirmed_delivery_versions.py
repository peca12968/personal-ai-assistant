"""Compare a saved work-order download with later verified receipts for its work."""
from . import confirmed_json_delivery as delivery, local_answer_receipts as receipts


_REVIEW_LIMIT = 32


def _latest(db, sid, root, request, known_id, known_plan):
    rows = db.execute('''SELECT m.id,c.payload FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id>? AND m.role='assistant'
        AND CASE WHEN instr(c.payload, ?) AND length(CAST(c.payload AS BLOB))<=? AND json_valid(c.payload)
            THEN json_extract(c.payload, '$.response_mode')=? AND json_extract(c.payload, ?) = ? ELSE 0 END
        ORDER BY m.id DESC LIMIT ?''', (sid, root, '"' + delivery.FIELD + '"', receipts.MAX_JSON_BYTES,
                                       delivery.MODE, '$.' + delivery.FIELD + '.plan.root', root, _REVIEW_LIMIT))
    pending = None
    for mid, raw in rows:
        if mid == known_id:
            return mid, known_plan, pending
        try:
            context = receipts.load_context(raw)
            plan = receipts.checked_row(db, mid, context, delivery.MODE, delivery.FIELD,
                                        delivery.validate, 'literal', delivery.validate_origin)['plan']
            if plan['root'] != root or plan['root_request'] != request:
                return None, None, pending or mid
        except (ValueError, KeyError, TypeError, AttributeError):
            return None, None, pending or mid
        if delivery.verified_rows(plan) is not None:
            return mid, plan, pending
        pending = pending or mid
    return None, None, pending


def _entries(plan):
    rows = delivery.verified_rows(plan)
    if rows is None:
        return {}
    fields, totals = rows
    digests = {doc['id']: doc['sha256'] for doc in plan['source_docs']}
    entries = {}
    for field in fields:
        if plan['schema'] < 8 and delivery._replacement_code_issues(
                [change for change in plan.get('changes', ()) if change['label'] == field['label']]):
            continue
        doc, line = field['reference']
        source = (doc, digests[doc])
        entries[field['key']] = {'label': field['label'], 'kind': 'field', 'value': field['value'],
                                 'proof': (field['code'], source, line), 'documents': {source}}
    for total in totals:
        if any(op['field'] not in entries for op in total['operands']):
            continue
        operands = [(op['number'], entries[op['field']]) for op in total['operands']]
        evidence = tuple((number, field['proof']) for number, field in operands)
        sources = {source for _, field in operands for source in field['documents']}
        entries[total['key']] = {'label': total['key'], 'kind': 'total', 'value': total['value'],
                                 'proof': evidence, 'documents': sources}
    return entries


def review(db, sid, mid, context, cache):
    """The original download must have already passed the saved receipt checks."""
    original = context[delivery.FIELD]['plan']
    key = original['root'], original['root_request']
    if key not in cache:
        cache[key] = _latest(db, sid, *key, mid, original)
    compared, latest, pending = cache[key]
    # If recent receipts were blocked by an unverified attachment, still check
    # the held file's own sources. The pending answer is shown separately.
    live_plan = latest if compared is not None and compared >= mid else original
    old, current = _entries(original), _entries(live_plan)
    available = {}
    states = []
    for key, original_entry in old.items():
        if (entry := current.get(key)) is None:
            state = 'pending'
        else:
            for doc, _ in entry['documents']:
                if doc not in available:
                    row = db.execute('SELECT sha256 FROM documents WHERE id=? AND session_id=?', (doc, sid)).fetchone()
                    available[doc] = row[0] if row else None
            if any(available[doc] != digest for doc, digest in entry['documents']):
                state = 'source_missing'
            elif compared is None and pending is not None and pending > mid:
                state = 'review_pending'
            elif entry['value'] != original_entry['value']:
                state = 'value_changed'
            elif entry['proof'] != original_entry['proof']:
                state = 'source_changed'
            else:
                state = 'unchanged'
        states.append({'key': key, 'label': original_entry['label'], 'kind': original_entry['kind'], 'state': state})
    newer = compared is not None and compared > mid
    blocked = pending is not None and pending > mid
    if newer or blocked or any(item['state'] != 'unchanged' for item in states):
        return {'compared_answer': str(compared) if newer else None,
                'pending_answer': str(pending) if blocked else None, 'rows': states}
    return None


def download(db, sid, mid, context, content, cache):
    if format_name := delivery.saved_file_format(db, mid, context):
        payload = {'format': format_name, 'content': content, 'partial': False}
    elif partial := delivery.saved_partial_file(db, mid, context):
        payload = {**partial, 'partial': True}
    else:
        return None
    return {**payload, 'review': review(db, sid, mid, context, cache)}
