"""Bind an unqualified approval withdrawal to the answer to its own question."""

import re

from . import goal_draft_gates, goal_guidance_sources


QUESTION_MARK = 'document_prerequisite_scope_question_v1'
RESOLUTION_MARK = 'document_prerequisite_scope_resolution_v1'
AUTO_MARK = 'document_prerequisite_scope_unique_source_v1'
TIMELINE_MARK = 'document_prerequisite_scope_timeline_v1'
VALUE_QUESTION_MARK = 'document_prerequisite_scope_value_question_v1'
QUESTION_NOTE = '確認撤回的完整對象，保留其他有來源的核定值。'
_WITHDRAW = re.compile(rf'^\s*(?:先\s*)?撤回\s*(?:「(?P<quoted>{goal_draft_gates.LABEL})」|'
                       rf'(?P<plain>{goal_draft_gates.LABEL}))\s*的(?:正式)?(?:核定|確認)$')
_SUBJECT_PREFIX = re.compile(r'^(?:我指的是|我說的是|我要撤回的是|是)\s*')
_REFERENCE = re.compile(r'^(?:再|接著|隨後)[ \t]*(?:照|沿用)(?:剛才|原先)(?:確認|核定)的\s*[A-Za-z0-9._/-]+$')
_NAMED_RECORD = re.compile(
    rf'^\s*(?:本輪|本次|本批|當前|現在)?\s*「(?P<subject>{goal_draft_gates.LABEL})」\s*的\s*'
    rf'「(?P<field>{goal_draft_gates.LABEL})」')


def withdrawal_labels(clauses):
    for position, (offset, clause, inquiry) in enumerate(clauses):
        if not inquiry and (match := _WITHDRAW.fullmatch(clause)):
            yield position, offset, match['quoted'] or match['plain']


def document_records(evidence, fields):
    labels = {field.name for field in fields if field.subject}
    result = {}
    for text, citation in evidence:
        clauses = goal_guidance_sources.standalone_clauses(text)
        if len(clauses) != 1 or clauses[0][2]:
            continue
        if (record := _NAMED_RECORD.match(clauses[0][1])) and record['field'] in labels:
            field = goal_draft_gates.Field(record['field'], record['subject'])
            for value in field.records(text):
                result.setdefault(field, []).append((value, citation))
    return result


def _current_documents(records, prior, label, updates):
    current = {}
    for field, evidence in records.items():
        if field.name != label:
            continue
        known = evidence
        for _, citation, text, _ in prior:
            key = (citation, field)
            values = [updates[key]] if key in updates else list(field.records(text, user=True))
            if values:
                known = [(value, citation) for value in values]
        if goal_draft_gates._confirmed(known):
            current[field] = {'field': field.label, 'citations': list(dict.fromkeys(citation for _, citation in known))}
    return current


def _offer(source, offset, field, candidates):
    subjects = [candidate.subject for candidate in candidates]
    options = '或'.join(f'「{subject}」' for subject in subjects)
    question = f'你要撤回哪個對象的「{field}」核定？請回覆完整名稱{options}。'
    if len(question) > 800:
        examples = '或'.join(f'「{subject}」' for subject in subjects[:3])
        question = f'你要撤回哪個對象的「{field}」核定？請回覆完整對象名稱，例如{examples}。'
    return {'source': source['citation'], 'sha256': source['sha256'], 'offset': offset, 'field': field,
            'candidates': [candidate.label for candidate in candidates],
            'question': question}


def _answer(text, candidates):
    clauses = goal_guidance_sources.standalone_clauses(text)
    if len(clauses) != 1 or clauses[0][2]:
        return None
    statement = clauses[0][1]
    subject = _SUBJECT_PREFIX.sub('', statement)
    matches = []
    for field in candidates:
        if subject in (field.subject, f'「{field.subject}」', field.label):
            matches.append((field, None))
        else:
            records = tuple(field.records(statement, user=True))
            if len(records) == 1 and records[0] is not None:
                matches.append((field, records[0]))
    return matches[0] if len(matches) == 1 else None


def collect(goal, fields, changes, ordered_clauses, *, records, complete, timeline):
    sources = {item['citation']: item for item in (*goal.get('guidance_sources', ()), *goal.get('reply_sources', ()))}
    questions, frozen = {}, {}
    for step in goal['steps']:
        observation = step['observation']
        if step['action']['tool'] == 'ask' and QUESTION_MARK in observation:
            offer = observation[QUESTION_MARK]
            questions[step['sequence']] = offer
            frozen.setdefault((offer['source'], offer['offset']), (offer, observation.get(TIMELINE_MARK) is True))
    pending, resolutions, automatic, updates, recognized = [], [], [], {}, {}
    for index, (_, citation, text, question) in enumerate(changes):
        source = sources[citation]
        if pending and question == pending[0][0]['question'] and questions.get(source.get('ask_sequence')) == pending[0][0]:
            candidates = pending[0][1]
            if answer := _answer(text, candidates):
                recognized[citation] = None
                scope, _ = pending.pop(0)
                field, value = answer
                resolutions.append({'scope': scope, 'reply': citation, 'reply_sha256': source['sha256'],
                                    'ask_sequence': source['ask_sequence'], 'selected': field.label, 'value': value})
                updates[citation, field] = value
            else:
                short = text.strip().removesuffix('。').strip().removeprefix('「').removesuffix('」').strip()
                if short and any(short in candidate.subject for candidate in candidates):
                    recognized[citation] = None
            continue
        clauses = ordered_clauses(text)
        for position, offset, label in withdrawal_labels(clauses):
            candidates = [field for field in fields if field.name == label and field.subject]
            if not candidates:
                continue
            prior, use_timeline = frozen.get((citation, offset), (None, timeline))
            document = _current_documents(records, changes[:index], label, updates if use_timeline else {})
            if prior:
                allowed = {item['field'] for item in prior.get('document_candidates', ())}
                document = {field: item for field, item in document.items() if field.label in allowed}
            extra = [field for field in document if field not in candidates]
            candidates.extend(extra)
            if len(candidates) > 1:
                offer = _offer(source, offset, label, candidates)
                if extra:
                    offer['document_candidates'] = [document[field] for field in extra]
                pending.append((offer, candidates))
            elif complete and candidates[0] in document and not prior:
                field = candidates[0]
                updates[citation, field] = None
                automatic.append({'source': citation, 'sha256': source['sha256'], 'offset': offset,
                                  'selected': field.label, 'citations': document[field]['citations']})
            else:
                continue
            offsets = recognized.setdefault(citation, set())
            offsets.add(offset)
            if position + 1 < len(clauses):
                following, tail, tail_inquiry = clauses[position + 1]
                if not tail_inquiry and _REFERENCE.fullmatch(tail):
                    offsets.add(following)
    return [offer for offer, _ in pending], resolutions, automatic, updates, recognized


def _question(question, confirmed, note):
    args = {'question': question}
    partial = []
    size = 0
    for row in confirmed:
        line = f"{row['field']}已核定為 {row['value']}。 {row['citation']}"
        if size + len(line) + 1 > 4000:
            break
        size += len(line) + 1
        partial.append(line)
    if partial:
        args['partial_result'] = '\n'.join(partial)
    return {'tool': 'ask', 'args': args, 'note': note}


def question_action(prerequisites):
    if not prerequisites or not prerequisites.get('scope_pending'):
        return None
    first = prerequisites['scope_pending'][0]
    return _question(first['question'], prerequisites['confirmed'], QUESTION_NOTE)


def value_question(prerequisites):
    if (not prerequisites or prerequisites.get('scope_read') or prerequisites.get('scope_pending')
            or len(prerequisites['missing']) != 1):
        return None
    missing, = prerequisites['missing']
    withdrawal = prerequisites.get('scope_values', {}).get(missing['field'])
    if not withdrawal:
        return None
    note = f"{missing['field']}已依{withdrawal['source']}撤回，目前缺少核定值。"
    action = _question(missing['question'], prerequisites['confirmed'], note)
    return action, withdrawal
