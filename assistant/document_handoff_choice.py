"""Continue a verified document handoff from an explicit choice in the same chat."""
import re

from . import document_handoff, local_answer_receipts


MODE = 'local_document_handoff_choice'
FIELD = 'document_handoff_choice'
SCHEMA = 'document_handoff_choice_v1'
SCOPED_V2 = 'document_handoff_choice_scoped_v2'
SCOPED_V3 = 'document_handoff_choice_scoped_v3'
SCOPED_SCHEMA = 'document_handoff_choice_scoped_v4'
SUPPLEMENT_V1 = 'document_handoff_choice_scoped_supplement_v1'
SUPPLEMENT_SCHEMA = 'document_handoff_choice_scoped_supplement_v2'
SUPPLEMENT_SCHEMAS = (SUPPLEMENT_V1, SUPPLEMENT_SCHEMA)
_RESUMABLE_SCHEMAS = (SCOPED_SCHEMA, *SUPPLEMENT_SCHEMAS)
_CONFIRMATION_SCHEMAS = (SCOPED_V3, *_RESUMABLE_SCHEMAS)
_SCOPED = (SCOPED_V2, *_CONFIRMATION_SCHEMAS)
_SCHEMAS = (SCHEMA, *_SCOPED)
MAX_ID = 2**63 - 1
PARENT_CHANGED = '要接續的附檔交件已變更，請重新載入對話。'
REFERENCE_MISSING = '這段對話沒有這個可接續的附檔交件回答，請核對回答編號。'
SOURCES_CHANGED = '附件有新增或變更，請重新送出原來的「附檔交件」問題，讓助理重新核對。'
_INVALID = '附檔續交的原始選項、來源或保存結果不符。'
_PICK = re.compile(r'(?:(?:接續|回到)附檔交件[ \t]+#(?P<answer>[1-9][0-9]{0,18})[，,][ \t]*)?'
                   r'(?:我(?:確認|決定))?(?:「(?P<label>[^「」\r\n]{1,64})」(?:的)?)?'
                   r'(?:選用|採用)單號[ \t]+(?P<code>[A-Z]{2,8}-[0-9]{1,12})[。.]?')


_CONFIRM = re.compile(
    r'(?:(?:接續|回到)附檔交件[ \t]+#(?P<answer>[1-9][0-9]{0,18})[，,][ \t]*)?'
    r'確認撤回紀錄[ \t]+\[D(?P<note>[1-9][0-9]{0,18})\][ \t]+單號[ \t]+'
    r'(?P<withdrawal_code>[A-Z]{2,8}-[0-9]{1,12})[ \t]+指向[ \t]+\[D(?P<target>[1-9][0-9]{0,18})\][。.]?'
)
_SUPPLEMENT = re.compile(
    r'(?:(?:接續|回到)附檔交件[ \t]+#(?P<answer>[1-9][0-9]{0,18})[，,][ \t]*)?'
    r'「(?P<field>[^「」\r\n]{1,64})」[ \t]*採用補件[ \t]+'
    r'\[D(?P<document>[1-9][0-9]{0,18}):L(?P<line>[1-9][0-9]{0,8})\]'
    r'(?:[，,][ \t]*補件欄名(?:是|為)「(?P<source_label>[^「」\r\n]{1,64})」)?[。.]?'
)
_SUPPLEMENT_CONFIRMATION = re.compile(
    r'(?:(?:接續|回到)附檔交件[ \t]+#(?P<answer>[1-9][0-9]{0,18})[，,][ \t]*)?'
    r'確認補件欄名(?:是|為)「(?P<source_label>[^「」\r\n]{1,64})」[。.]?'
)
_UNAVAILABLE_SOURCE = re.compile(r'草案|提案|試算|預估|待核|暫定|作廢|撤回|僅供參考|僅供查閱')
_UNAVAILABLE_VALUE = re.compile(r'^(?:草案|提案|擬定|預計|暫定|待|未核定|未提供|未知|無資料|N/?A\b|[-—–]+$)', re.I)


def request(question):
    return (_PICK.fullmatch(question) or _CONFIRM.fullmatch(question)
            or _SUPPLEMENT.fullmatch(question) or _SUPPLEMENT_CONFIRMATION.fullmatch(question))


def conflicted_fields(receipt):
    candidates = receipt['accepted'] + receipt.get('held', [])
    return {key for key, _ in receipt['plan']['fields']
            if key not in receipt['uncertain'] and sum(row['key'] == key for row in candidates) > 1}


def pending_withdrawal_documents(receipt):
    return {row['document'] for row in receipt.get('held', ())} | {doc for _, doc in receipt.get('pending_review', ())}


def _root_uncertain_fields(receipt):
    return set(receipt['uncertain']) | {row['key'] for row in receipt.get('held', ())} | {
        key for key, _ in receipt.get('pending_review', ())}


def missing_fields(receipt):
    if receipt['plan']['schema'] != document_handoff.SCOPED_SCHEMA:
        return set()
    accepted = {row['key'] for row in receipt['accepted']}
    return _root_uncertain_fields(receipt) | {key for key, _ in receipt['plan']['fields'] if key not in accepted}


def _root_can_continue(context):
    if context.get('response_mode') != document_handoff.MODE:
        return False
    receipt = context[document_handoff.FIELD]
    return bool(conflicted_fields(receipt) or pending_withdrawal_documents(receipt) or missing_fields(receipt))


def _context(raw):
    context = local_answer_receipts.load_context(raw)
    if not isinstance(context, dict):
        raise ValueError(_INVALID)
    return context


def anchor(db, sid, before=MAX_ID):
    row = db.execute('''SELECT m.id,m.role,c.payload FROM messages m
        LEFT JOIN answer_contexts c ON c.message_id=m.id WHERE m.session_id=? AND m.id<?
        ORDER BY m.id DESC LIMIT 1''', (sid, before)).fetchone()
    if row is None or row[1] != 'assistant' or row[2] is None:
        return None
    context = _context(row[2])
    mode = context.get('response_mode')
    if mode == MODE or _root_can_continue(context):
        return row[0], context
    return None


def _referenced_context(db, sid, answer, before):
    row = db.execute("""SELECT c.payload FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id=? AND m.id<? AND m.role='assistant'""", (sid, answer, before)).fetchone()
    return _context(row[0]) if row else None


def resolve(db, sid, question, before=MAX_ID):
    pick = request(question)
    if pick is None:
        return None
    if not pick['answer']:
        return anchor(db, sid, before)
    reference = int(pick['answer'])
    context = _referenced_context(db, sid, reference, before) if reference < MAX_ID else None
    if context is None:
        raise ValueError(REFERENCE_MISSING)
    mode = context.get('response_mode')
    if _root_can_continue(context):
        root = reference
        original = context
    elif mode == MODE:
        prior = local_answer_receipts.checked_row(db, reference, context, MODE, FIELD, validate, 'literal')['plan']
        root = prior['root']
        original = _referenced_context(db, sid, root, reference)
        if original is None or original.get('response_mode') != document_handoff.MODE:
            raise ValueError(REFERENCE_MISSING)
    else:
        raise ValueError(REFERENCE_MISSING)

    # The explicit ID names the work. Its most recent decision before this turn controls.
    row = db.execute("""SELECT m.id,c.payload FROM messages m JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.role='assistant' AND m.id>? AND m.id<?
          AND CASE WHEN json_valid(c.payload) THEN
            json_extract(c.payload,'$.response_mode')=? AND json_extract(c.payload,?)=?
          END
        ORDER BY m.id DESC LIMIT 1""", (sid, root, before, MODE, f'$.{FIELD}.plan.root', root)).fetchone()
    return (row[0], _context(row[1])) if row else (root, original)


def _root(db, sid, mid):
    context = _referenced_context(db, sid, mid, MAX_ID)
    if context is None or context.get('response_mode') != document_handoff.MODE:
        raise ValueError(_INVALID)
    document_handoff.validate_saved(db, mid, context)
    return context[document_handoff.FIELD]


def _revocation_notes(sources, previous):
    if sources[:len(previous)] != previous:
        raise ValueError(SOURCES_CHANGED)
    added = sources[len(previous):]
    for entry in added:
        if not document_handoff.revocation_note_codes(entry['lines']):
            raise ValueError(SOURCES_CHANGED)
    return added


def confirmed_withdrawals(db, sid, before):
    rows = db.execute("""SELECT m.id,u.id,u.content,c.payload FROM messages m
        JOIN answer_runs r ON r.answer_message_id=m.id AND r.session_id=m.session_id
        JOIN messages u ON r.user_message_id=u.id AND u.session_id=m.session_id
        JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND m.id<? AND u.id<m.id AND m.role='assistant' AND u.role='user'
          AND r.status='succeeded' AND CASE WHEN json_valid(c.payload)
              THEN json_extract(c.payload,'$.response_mode')=? AND json_type(c.payload,?)='object'
          END
        ORDER BY m.id""", (sid, before, MODE, f'$.{FIELD}.plan.confirmation'))
    result = {}
    for mid, uid, question, raw in rows:
        plan = local_answer_receipts.checked_row(db, mid, _context(raw), MODE, FIELD, validate, 'literal')['plan']
        proof = plan['confirmation']
        match = _CONFIRM.fullmatch(question)
        if (plan['schema'] not in _CONFIRMATION_SCHEMAS or plan['request'] != question or match is None
                or proof['note'] != int(match['note']) or proof['target'] != int(match['target'])
                or proof['code'] != match['withdrawal_code'] or proof['user_message_id'] != uid):
            raise ValueError(_INVALID)
        key = (proof['note'], proof['code'])
        if result.setdefault(key, proof) != proof:
            raise ValueError(_INVALID)
    return result


def _confirmation(db, sid, match, parent_state, baseline, current, before):
    note_id, target_id, code = int(match['note']), int(match['target']), match['withdrawal_code']
    if (note_id, code) in confirmed_withdrawals(db, sid, before):
        raise ValueError('這筆撤回紀錄及單號已確認所指原件。')
    contested = set(parent_state.get('ambiguous', ())) & set(current['ambiguous'])
    if not any(row['code'] == code for row in document_handoff.withdrawal_questions(current, contested)):
        raise ValueError('這項交件沒有仍待確認的撤回原件。')
    previous_notes = document_handoff.snapshots(baseline) + parent_state['added']
    note = next((row for row in document_handoff.snapshots(current) if row['id'] == note_id and row in previous_notes and
                 (None, code) in document_handoff._note_entries(row['lines'])), None)
    if note is None:
        raise ValueError('請確認追問中的撤回文件及單號。')
    candidates = current['sources'] + current.get('supplement_sources', []) + current['code_witnesses']
    target = next((row for row in candidates if row['id'] == target_id), None)
    prior_sources = parent_state['documents']['catalog']
    if (target is None or target_id >= note_id or not any(
            row['document_id'] == target_id and row['sha256'] == target['sha256'] for row in prior_sources)):
        raise ValueError('請指定追問中已核對、且早於撤回紀錄匯入的原件。')
    title = target['header'] if 'header' in target else target['lines'][0]
    if document_handoff._CODE.findall(title) != [code]:
        raise ValueError('撤回紀錄的文件編號與原單號不符，請確認所指的原件。')
    return {'note': note_id, 'note_sha256': note['sha256'], 'target': target_id, 'target_sha256': target['sha256'],
            'code': code, 'user_message_id': before}


def _pick_candidate(pick, offered, conflicts, labels):
    matches = [p for p in offered if p['key'] in conflicts and p['code'] == pick['code']
               and (pick['label'] is None or labels[p['key']] == pick['label'])]
    if len(matches) != 1:
        raise ValueError('請選用這項附檔交件列出的單號。若同一單號用於多欄，請在前面加上「欄位名稱」。')
    return matches[0]


def _supplement_line(sources, labels, key, doc, line, *, allow_alias=False):
    source = sources[doc]
    lines = source['lines']
    title = lines[0] if lines else ''
    status = [text for text in lines[1:] if re.match(r'^(?:文件|單據|來源)?狀態[ \t]*[：:]', text.strip())]
    codes = document_handoff._CODE.findall(title)
    if (len(codes) != 1 or any(_UNAVAILABLE_SOURCE.search(text) for text in [title, *status])
            or document_handoff._note_entries(lines) or any(document_handoff._VOID.fullmatch(text.strip()) for text in lines)):
        raise ValueError('補件需要仍有效的原單，請核對文件標題和狀態。')
    if not 1 < line <= len(lines):
        raise ValueError('找不到補件的資料行，請核對文件及行號。')
    raw = lines[line - 1]
    parts = [part.strip() for part in re.split(r'[：:]', raw, maxsplit=1)]
    if len(parts) != 2 or not parts[1] or _UNAVAILABLE_VALUE.match(parts[1]):
        raise ValueError(f'補件該行須有已填的「{labels[key]}：欄值」。')
    label = parts[0]
    if label != labels[key] and (not allow_alias or not label or len(label) > 64 or re.search(r'[「」\x00-\x1f\x7f]', label)):
        raise ValueError(f'補件該行須有已填的「{labels[key]}：欄值」。')
    if label != labels[key] and label in labels.values():
        raise ValueError(f'補件該行填的是原交件的另一個欄位「{label}」，請核對指定行。')
    result = {'row': document_handoff._proposal(key, source, line, parts[1], codes[0]),
              'line_text': raw, 'sha256': source['sha256']}
    if label != labels[key]:
        result['source_label'] = label
    return result


def capture(db, sid, question, *, before=MAX_ID, expected_parent=None, documents=None, schema=None):
    pick = request(question)
    previous = resolve(db, sid, question, before) if pick else None
    if previous is None or (expected_parent is not None and previous[0] != expected_parent):
        raise ValueError(PARENT_CHANGED)
    parent, context = previous
    prior = None
    if context['response_mode'] == MODE:
        prior = local_answer_receipts.checked_row(db, parent, context, MODE, FIELD, validate, 'literal')['plan']
    root_id = prior['root'] if prior else parent
    original = _root(db, sid, root_id)
    baseline = original['plan']
    existing = baseline['sources']
    labels = dict(baseline['fields'])
    has_scope = baseline['schema'] in document_handoff.SCOPED_SCHEMAS
    initial_review = baseline['schema'] == document_handoff.SCOPED_SCHEMA
    confirms_label = pick.re is _SUPPLEMENT_CONFIRMATION
    is_supplement = pick.re is _SUPPLEMENT or confirms_label
    supplements = list(prior.get('supplements', [])) if prior else []
    pending_supplement = prior.get('pending_supplement') if prior else None
    if schema is None:
        schema = SCOPED_SCHEMA if initial_review else SCOPED_V3 if has_scope else SCHEMA
        if initial_review and (is_supplement or supplements or (prior and prior['schema'] == SUPPLEMENT_SCHEMA)):
            schema = SUPPLEMENT_SCHEMA
    if (schema not in _SCHEMAS or (schema in _SCOPED and not has_scope)
            or ((schema in _RESUMABLE_SCHEMAS) != initial_review)):
        raise ValueError(_INVALID)
    if (is_supplement or supplements) and schema not in SUPPLEMENT_SCHEMAS:
        raise ValueError('補件須接續有指定文件範圍的交件。')
    if is_supplement and schema == SUPPLEMENT_V1 and (confirms_label or pick['source_label']):
        raise ValueError(_INVALID)
    source_schema = {SCOPED_V3: document_handoff.SCOPED_V3, SCOPED_V2: document_handoff.SCOPED_V2}.get(
        schema, baseline['schema'])
    options = {'documents': documents, 'schema': source_schema, 'before': before}
    supplement_ids = {row['row']['document'] for row in supplements}
    if prior and schema == SUPPLEMENT_SCHEMA:
        supplement_ids.update(prior.get('checked_supplement_documents', []))
    if is_supplement:
        if confirms_label:
            if not pending_supplement or pending_supplement['source_label'] != pick['source_label']:
                raise ValueError('請回覆待確認補件原行上的欄名。')
            saved = pending_supplement['row']
            key, doc, line = saved['key'], saved['document'], saved['line']
        else:
            key = next((key for key, label in labels.items() if label == pick['field']), None)
            if key is None:
                raise ValueError('補件請指定原交件中的完整欄位名稱。')
            doc, line = int(pick['document']), int(pick['line'])
        if doc in {item['id'] for item in existing}:
            raise ValueError('請指定這項交件範圍外已匯入的補件。')
        supplement_ids.add(doc)
        if len(supplements) >= 8 or len(supplement_ids) > 8:
            raise ValueError('這項交件已保存八筆補件，請重新送出整理後的附檔交件。')
    if supplement_ids:
        options['supplements'] = sorted(supplement_ids)
    current = document_handoff.capture(db, sid, baseline['request'], **options)
    confirmation = None
    supplement_sources = {item['id']: item for item in current.get('supplement_sources', [])}
    for record in supplements:
        row = record['row']
        if _supplement_line(supplement_sources, labels, row['key'], row['document'], row['line'],
                            allow_alias='source_label' in record) != record:
            raise ValueError(SOURCES_CHANGED)
    if is_supplement:
        unavailable = set(current['withdrawn']) | set(current['ambiguous'])
        incomplete = set(prior['uncertain']) if prior else _root_uncertain_fields(original)
        already_verified = any(row['key'] == key and row['document'] not in unavailable
                               for row in (prior or original)['accepted'])
        if already_verified and key not in incomplete:
            raise ValueError('這個欄位已有可核對的原件，請只為缺值或待核對的欄位指定補件。')
        if doc in unavailable:
            raise ValueError('補件已撤回或撤回範圍仍待確認，請先核對補件的有效性。')
        record = _supplement_line(supplement_sources, labels, key, doc, line, allow_alias=schema == SUPPLEMENT_SCHEMA)
        source_label = record.get('source_label', labels[key])
        if pick['source_label'] is not None and pick['source_label'] != source_label:
            raise ValueError('指定的補件欄名和原行不同，請核對原文。')
        if confirms_label and record != pending_supplement:
            raise ValueError(SOURCES_CHANGED)
        if 'source_label' in record and pick['source_label'] is None:
            pending_supplement = record
        else:
            supplements.append(record)
            if pending_supplement and pending_supplement['row']['key'] == key:
                pending_supplement = None
    if pick.re is _CONFIRM:
        if schema not in _CONFIRMATION_SCHEMAS:
            raise ValueError('撤回補答需要可重查文件範圍的附檔交件。')
        parent_state = prior or {'ambiguous': pending_withdrawal_documents(original), 'added': [],
                                 'documents': {'catalog': document_handoff.catalog(baseline)}}
        confirmation = _confirmation(db, sid, pick, parent_state, baseline, current, before)
        current = document_handoff.capture(db, sid, baseline['request'], confirmation=confirmation, **options)
    if has_scope:
        if current['sources'] != existing:
            raise ValueError(SOURCES_CHANGED)
        initial_notes = baseline['revocations']
        if any(item not in current['revocations'] for item in initial_notes):
            raise ValueError(SOURCES_CHANGED)
        added = [item for item in current['revocations'] if item not in initial_notes]
    else:
        added = _revocation_notes(current['sources'], existing)
    if prior and any(item not in added for item in prior['added']):
        raise ValueError(SOURCES_CHANGED)

    latest_supplements = {record['row']['key']: record['row'] for record in supplements}
    offered = [row for row in original['accepted'] + original.get('held', []) if row['key'] not in latest_supplements]
    offered.extend(latest_supplements.values())
    conflicts = conflicted_fields(original) - latest_supplements.keys()
    choice = None
    if pick.re is _PICK:
        choice = _pick_candidate(pick, offered, conflicts, labels)
    elif confirmation and prior and prior['schema'] == SCOPED_V2:
        earlier = _pick_candidate(_PICK.fullmatch(prior['request']), offered, conflicts, labels)
        if earlier['document'] in prior['ambiguous']:
            choice = earlier
    elif confirmation and prior:
        choice = prior.get('pending_choice')
    ambiguous = set(current.get('ambiguous', [])) if schema in _SCOPED else set()
    if schema in _SCOPED:
        withdrawn = [p for p in offered if p['document'] in current['withdrawn']]
    else:
        codes = document_handoff._withdrawn(added)
        withdrawn = [p for p in offered if p['code'] in codes]
    live = [p for p in offered if p not in withdrawn and p['document'] not in ambiguous]
    selections = {p['key']: p for p in prior['selections'] if p in live} if prior else {}
    if choice is not None:
        selections.pop(choice['key'], None)
        if choice in live:
            selections[choice['key']] = choice
    accepted_supplements = {key: row for key, row in latest_supplements.items() if row in live}
    selections.update(accepted_supplements)
    accepted = [row for row in live if row['key'] not in selections or selections[row['key']] == row]
    held = [p for p in offered if p['document'] in ambiguous and p['key'] not in selections]
    pending_review = original.get('pending_review', ())
    pending_fields = {key for key, doc in pending_review if doc not in current.get('withdrawn', ())}
    uncertain = [key for key in labels if key not in accepted_supplements and (
        key in original['uncertain'] or key in pending_fields or any(p['key'] == key for p in held))]
    requires_choice = {key for key in conflicts if key not in selections}
    if initial_review:
        # After the authority is known, use a single verified remaining source unless an explicit choice was withdrawn.
        requires_choice = set(prior['requires_choice']) - selections.keys() if prior else set()
        if choice in withdrawn:
            requires_choice.add(choice['key'])
    plan = {'schema': schema, 'request': question, 'parent': parent, 'root': root_id,
            'fields': baseline['fields'], 'format': baseline['format'], 'added': added,
            'documents': {'catalog': document_handoff.catalog(current), 'excerpts': []},
            'selections': list(selections.values()), 'accepted': accepted, 'uncertain': uncertain,
            'requires_choice': [key for key in labels if key in requires_choice],
            'withdrawn_choice': choice['code'] if choice in withdrawn else None}
    if schema in _SCOPED:
        pending_documents = {doc for key, doc in pending_review if doc in ambiguous and key not in accepted_supplements}
        plan['ambiguous'] = sorted({p['document'] for p in held} | pending_documents)
    if schema in _CONFIRMATION_SCHEMAS:
        plan['confirmation_ids'] = current['confirmation_ids']
        plan['withdrawal_questions'] = document_handoff.withdrawal_questions(current, set(plan['ambiguous']))
        if choice in held:
            plan['pending_choice'] = choice
        if confirmation:
            plan['confirmation'] = confirmation
    if schema in SUPPLEMENT_SCHEMAS:
        plan['supplements'] = supplements
    if schema == SUPPLEMENT_SCHEMA:
        plan['checked_supplement_documents'] = sorted(supplement_ids)
        if pending_supplement:
            waiting = pending_supplement['row']
            if (waiting['document'] not in set(current['withdrawn']).union(ambiguous)
                    and (waiting['key'] in uncertain or not any(row['key'] == waiting['key'] for row in accepted))):
                plan['pending_supplement'] = pending_supplement
    return plan


def output(plan):
    field_questions = None
    if pending := plan.get('pending_supplement'):
        row = pending['row']
        label = dict(plan['fields'])[row['key']]
        alias = pending['source_label']
        question = (f'補件 [D{row["document"]}:L{row["line"]}] 的欄名是「{alias}」。'
                    f'若要用於「{label}」，請回覆 確認補件欄名為「{alias}」。')
        field_questions = {row['key']: question}
    answer = document_handoff.output(plan, plan['accepted'], plan['uncertain'],
                                     requires_choice=plan['requires_choice'], field_questions=field_questions)
    answer = document_handoff.render_withdrawal_questions(answer, plan.get('withdrawal_questions'))
    if code := plan['withdrawn_choice']:
        return f'單號 {code} 已撤回。\n' + answer
    return answer


def validate(receipt, answer, question):
    try:
        plan = receipt['plan']
        if (set(receipt) != {'plan'} or plan['schema'] not in _SCHEMAS or plan['request'] != question
                or not request(question) or output(plan) != answer):
            raise ValueError(_INVALID)
        return receipt
    except (TypeError, KeyError, AttributeError):
        raise ValueError(_INVALID) from None


def validate_origin(db, sid, uid, plan, *, current=False):
    # Historical receipts pin their own catalogue. Later imports never rewrite a past answer.
    pinned = None if current else [{'id': row['document_id']} for row in plan['documents']['catalog']]
    if capture(db, sid, plan['request'], before=uid, expected_parent=plan['parent'], documents=pinned, schema=plan['schema']) != plan:
        raise ValueError(SOURCES_CHANGED)
