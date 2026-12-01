"""Check explicit approval fields before publishing an ordinary document goal."""

from pathlib import PureWindowsPath
import re

from . import (document_ranges, goal_artifact_manifest, goal_chat_fields, goal_draft_gates,
               goal_guidance_sources, goal_prerequisite_scope, goal_required_reads, goal_source_draft)


_HOLD_WRITES = re.compile(
    r'\s*(?:(?:等|待)(?:兩項|各欄|所有欄位)(?:全數|都|皆)?(?:核定|確認)(?:後)?(?:再|才(?:可|能)?)|'
    r'(?:兩項|各欄|所有欄位)(?:全數|都|皆)?(?:核定|確認)後才(?:可|能)?)'
    r'(?:寫檔|建立檔案)')
_ALTERNATIVE = re.compile(
    rf'^(?:須等|需等|必須等|等|待)?(?P<targets>{goal_draft_gates._QUOTED}'
    rf'(?:[ \t]*或[ \t]*{goal_draft_gates._QUOTED})+)'
    r'[ \t]*(?:任一(?:項|欄)?[ \t]*)?(?:正式)?(?:核定|確認)(?:之後|完成後|後)才(?:可|能)(?:交件|交付|定稿)$')
_ALTERNATIVE_HOLD = re.compile(r'^(?:等|待)(?:上述|前述)條件(?:核定|確認)(?:完成)?(?:後)?(?:再|才可)(?:寫檔|建立檔案)$')
_CHECK_SOURCES = re.compile(r'^(?:請\s*)?(?:先\s*)?(?:核對|查讀|讀取)\s*(?P<names>.+)$')
_SOURCE_JOIN = re.compile(r'\s*(?:、|以及|與|和|及)\s*')
ORDERED_RECEIPT = 'document_prerequisite_ordered_updates_v1'
MULTI_ORDERED_RECEIPT = 'document_prerequisite_ordered_updates_v2'
CHOICE_OFFER = 'document_prerequisite_choice_offer_v1'
CHOICE_REPLIES = 'document_prerequisite_choice_replies_v1'
_CHOOSE = re.compile(r'^(?:我選|就選|選|請採用|採用|就用)[ \t]*')
_UNDECIDED = {'就照剛才', '照剛才', '照舊', '都可以', '還不確定', '不確定'}
_FIRST = re.compile(r'^先[ \t]*')
_AFTER = re.compile(r'[ \t]*(?:再|接著|隨後)[ \t]*')
_CONFIRM = re.compile(rf'^(?:正式)?(?:核定|確認)[ \t]*(?P<target>{goal_draft_gates._QUOTED})[ \t]*(?:為|是)[ \t]*(?P<value>.+)$')
_BARE_CODE = re.compile(r'(?=[A-Za-z0-9._/-]*[0-9])[A-Za-z0-9][A-Za-z0-9._/-]{0,39}')
_STAGE_CONFIRMATION = re.compile(
    r'^(?:本階段|本次)\s*(?P<fields>.+?)\s*(?:須|需)?(?:重新|另行)(?:正式)?(?:核定|確認)'
    r'(?:之後|完成後|後)才(?:可|能)(?:交件|交付|定稿)$')
_SCOPED_STAGE_WITHDRAWAL = re.compile(r'^撤回\s*(?:本階段|本次)\s*')

GUIDANCE = (
    'document_prerequisites 是依已查讀原文與保存原話核對的交付前提。'
    '依 confirmed 保留已有值與直接來源，missing 只表示仍缺的核定值。'
    '可先完成必要查讀。若只能由使用者補齊，採用第一個缺項的 question，保留已核對的暫表。'
    '未核定前不可交付；hold_writes 為真時亦不可寫檔。所有前提已核定後，依原目標完成指定檔案。')
CHOICE_GUIDANCE = '若缺項已有 choice_offers，請直接使用其 question，保持候選值的原順序。'
ALTERNATIVE_GUIDANCE = (
    'alternatives 每組只需任一欄已有可核對的核定值。已滿足的組不追問其餘選項。'
    '未滿足時按 missing 只問所缺的獨立欄位或其中一組的任一核定；兩個選項的原值與來源不可混用。')
STAGE_GUIDANCE = ('這些欄位明列須由本階段重新核定。上一階段的檔案、核定值及答覆只供回顧。'
                  '依目前的 confirmed 與 missing 判讀核定欄位。已撤回的舊值只留在歷史，不列入現行暫表。'
                  '其他欄位可依使用者要求沿用已查讀的歷史來源。'
                  '從舊檔取值時只引用本階段保存的上一階段檔案編號。舊檔內嵌的文件行號與補充編號是歷史引用，'
                  '請省略，不可當成本階段的查讀或核定。')


def stage_state(goal, *, scoped_withdrawals=True):
    clauses = goal_guidance_sources.standalone_clauses(goal['objective'])
    fields = tuple(dict.fromkeys(goal_draft_gates._fields(
        [match['fields'] + '核定後才可交付' for _, clause, inquiry in clauses
         if not inquiry and (match := _STAGE_CONFIRMATION.fullmatch(clause))])))
    if not fields:
        return None
    return _resolve(goal, fields, (), stage=True, scoped_withdrawals=scoped_withdrawals)


def _alternatives(objective):
    result = []
    for _, clause, inquiry in goal_guidance_sources.standalone_clauses(objective):
        if inquiry or not (clause := _ALTERNATIVE.fullmatch(clause)):
            continue
        fields = tuple(dict.fromkeys(goal_draft_gates.quoted_fields(clause['targets'])))
        if fields not in result:
            result.append(fields)
    return result


def named_source_ranges(objective, documents):
    aliases = {}
    for row in documents:
        for name in {row['name'], PureWindowsPath(row['name']).stem}:
            aliases.setdefault(name, []).append(row)
    if not aliases:
        return []

    names = '|'.join(re.escape(name) for name in sorted(aliases, key=len, reverse=True))
    target = re.compile(rf'(?:「(?P<quoted>{names})」|`(?P<code>{names})`|(?P<plain>{names}))')
    selected = {}
    for _, clause, inquiry in goal_guidance_sources.standalone_clauses(objective):
        instruction = _CHECK_SOURCES.fullmatch(clause)
        if inquiry or not instruction:
            continue
        text = instruction['names']
        matches = []
        offset = 0
        while match := target.match(text, offset):
            label = match['quoted'] or match['code'] or match['plain']
            if len(aliases[label]) != 1:
                break
            matches.append(aliases[label][0])
            if match.end() == len(text):
                selected.update((row['id'], row) for row in matches)
                break
            connector = _SOURCE_JOIN.match(text, match.end())
            if not connector:
                break
            offset = connector.end()

    # Let ordinary planning search larger sources rather than reading a collection
    # of whole files that would exceed one normal tool response.
    ranges = []
    chars = 0
    for did, row in selected.items():
        lines = row['content'].splitlines()
        if not 1 <= len(lines) <= document_ranges.MAX_LINES:
            return []
        ranges.append((did, 1, len(lines)))
        chars += sum(len(line) + len(f'L{number}: ') + 1 for number, line in enumerate(lines, 1))
    if len(ranges) > document_ranges.MAX_RANGES or chars > document_ranges.READ_CHAR_BUDGET:
        return []
    return ranges


def state(goal, documents, *, alternative_rules=True, ordered_updates=True, multiple_orders=True,
          choice_rules=True, scope_rules=True, document_scopes=True, scope_timeline=True):
    required = tuple(dict.fromkeys(goal_draft_gates._fields([goal['objective']])))
    groups = _alternatives(goal['objective']) if alternative_rules else []
    fields = tuple(dict.fromkeys([*required, *(item for group in groups for item in group)]))
    if not fields:
        return None
    excerpts = [row for step in goal['steps'] if not step['observation'].get('error')
                for row in step['observation'].get('excerpts', ())]
    verified = goal_source_draft._verified_excerpts(excerpts, documents)
    evidence = [(text, citation) for text, citation, complete in goal_source_draft._evidence(verified) if complete]
    document_scope = None
    if scope_rules and document_scopes:
        requested = {field.name for field in fields if field.subject}
        notes = [*(row['content'] for row in goal.get('guidance_sources', ())),
                 *(row['answer'] for row in goal.get('reply_sources', ()))]
        if any(name in requested for note in notes if '撤回' in note
               for _, _, name in goal_prerequisite_scope.withdrawal_labels(ordered_clauses(note))):
            ranges = named_source_ranges(goal['objective'], documents)
            unread = goal_required_reads.progress(goal, documents, required=ranges)
            ids = {did for did, _, _ in ranges}
            scoped = (row for row in verified if not ids or row['document_id'] in ids)
            records = goal_prerequisite_scope.document_records(
                ((text, cite) for text, cite, full in goal_source_draft._evidence(scoped) if full), fields)
            document_scope = (records, bool(ranges and not unread), unread and unread['next_read'])
    result = _resolve(goal, fields, evidence, ordered_updates=ordered_updates,
                      multiple_orders=multiple_orders, choice_rules=choice_rules, scope_rules=scope_rules,
                      document_scope=document_scope, scope_timeline=scope_timeline)
    if not groups:
        return result
    labels = {field.label for field in required}
    result['missing'] = [row for row in result['missing'] if row['field'] in labels]
    confirmed = {row['field']: row for row in result['confirmed']}
    result['alternatives'] = []
    for group in groups:
        choices = [field.label for field in group]
        matches = [confirmed[label] for label in choices if label in confirmed]
        result['alternatives'].append({'choices': choices, 'confirmed': matches})
        if not matches and not labels.intersection(choices):
            options = '或'.join(choices)
            if len(group) == 1:
                result['missing'].append({'field': options, 'question': group[0].question})
            else:
                result['missing'].append({'field': options + '任一項', 'question': f'請提供{options}任一項的核定值。'})
    if 'choice_offers' in result:
        result['choice_offers'] = [offer for offer in result['choice_offers'] if offer['field'] in labels]
        if not result['choice_offers']:
            del result['choice_offers']
    if any(not inquiry and _ALTERNATIVE_HOLD.fullmatch(clause)
           for _, clause, inquiry in goal_guidance_sources.standalone_clauses(goal['objective'])):
        result['hold_writes'] = True
    return result


def _stage_values(field, text, scoped_withdrawals):
    for _, clause, inquiry in goal_guidance_sources.standalone_clauses(text):
        if inquiry:
            continue
        clause = clause.removeprefix('本階段').lstrip()
        if scoped_withdrawals:
            clause = _SCOPED_STAGE_WITHDRAWAL.sub('撤回 ', clause)
        yield from field.records(clause, user=True)


def ordered_clauses(text):
    return goal_guidance_sources.standalone_clauses(text, comma_before=_AFTER)


def _order_pairs(clauses, fields):
    for index, (_, clause, _) in enumerate(clauses[:-1]):
        withdrawal = _FIRST.sub('', clause)
        _, next_clause, _ = clauses[index + 1]
        prefix = _AFTER.match(next_clause)
        if not withdrawal.startswith('撤回') or not prefix:
            continue
        replacement = next_clause[prefix.end():]
        if action := _CONFIRM.fullmatch(replacement):
            replacement = f"{action['target']}已核定為 {action['value']}"
        for field in fields:
            if tuple(field.records(withdrawal, user=True)) != (None,):
                continue
            values = tuple(field.records(replacement, user=True))
            if len(values) == 1 and values[0] is not None:
                yield index, field, values[0]


def _ordering(text, fields, *, multiple):
    if '撤回' not in text:
        return {}
    clauses = ordered_clauses(text)
    if any(inquiry for _, _, inquiry in clauses):
        return {}
    pairs = list(_order_pairs(clauses, fields))
    if not pairs:
        return {}
    if not multiple:
        pairs = pairs[:1]
    try:
        edits = {change['quote'] for change in goal_artifact_manifest._changes(text, '')}
    except ValueError:
        return {}
    paired = {position for index, _, _ in pairs for position in (index, index + 1)}
    standalone = [(pos, line) for pos, (_, line, _) in enumerate(clauses) if pos not in paired]
    if any(line not in edits and not any(tuple(field.records(line, user=True)) for field in fields)
           for _, line in standalone):
        return {}
    offsets_by_field = {}
    updates = {}
    for index, field, value in pairs:
        offsets = offsets_by_field.setdefault(field, [])
        offsets.extend((clauses[index][0], clauses[index + 1][0]))
        # A later ordered pair for this field supersedes its earlier records.
        after = [entry for pos, line in standalone if pos > index + 1 for entry in field.records(line, user=True)]
        updates[field] = (offsets, [value, *after])
    return updates


def _offer(field, known):
    options = {}
    for value, citation in known:
        if value is None:
            return None
        sources = options.setdefault(value, [])
        if citation not in sources:
            sources.append(citation)
    if len(options) != 2:
        return None
    first, second = options
    return {'field': field.label, 'generic_question': field.question,
            'question': f'{field.label}有兩筆核定。請選第一個「{first}」或第二個「{second}」。',
            'options': [{'value': value, 'sources': citations} for value, citations in options.items()]}


def selected_offer(prerequisites, action):
    if prerequisites and action['tool'] == 'ask':
        question = action['args']['question']
        return next((offer for offer in prerequisites.get('choice_offers', ())
                     if question in (offer['generic_question'], offer['question'])), None)
    return None


def _choice_reply(field, known, reply, asked):
    from .goal_comparison_current import choice_index

    step = asked.get(reply['ask_sequence'])
    if not step or step['action']['tool'] != 'ask':
        return None
    offer = step['observation'].get(CHOICE_OFFER)
    if not isinstance(offer, dict) or offer.get('field') != field.label:
        return None
    if not (reply['question'] == offer.get('question') == step['action']['args']['question']
            == step['observation'].get('question')):
        return None
    text = reply['answer'].strip().removesuffix('。').strip()
    forms = {text, _CHOOSE.sub('', text)}
    matches = {index for form in forms
               if (index := choice_index(goal_chat_fields._literal(form) or form, offer['options'])) is not None}
    index = next(iter(matches)) if len(matches) == 1 else None
    if index is None and text not in _UNDECIDED:
        return None
    expired = offer != _offer(field, known)
    option = offer['options'][index] if index is not None and not expired else None
    return {'field': field.label, 'ask_sequence': reply['ask_sequence'], 'citation': reply['citation'],
            'answer_sha256': reply['sha256'], 'choice': option, **({'expired': True} if expired else {})}


def _resolve(goal, fields, evidence, *, stage=False, scoped_withdrawals=False, ordered_updates=False,
             multiple_orders=False, choice_rules=False, scope_rules=False, document_scope=None, scope_timeline=False):
    changes = [(source['notes_start'], source['citation'], source['content'], None)
               for source in goal.get('guidance_sources', ())]
    changes.extend((source['notes_start'], source['citation'], source['answer'], source['question'])
                   for source in goal.get('reply_sources', ()))
    changes.sort()
    records, complete, read = document_scope or ({}, False, None)
    scopes, scope_replies, automatic, scoped_updates, recognized = (
        goal_prerequisite_scope.collect(goal, fields, changes, ordered_clauses, records=records, complete=complete,
                                        timeline=scope_timeline)
        if scope_rules else ([], [], [], {}, {})
    )
    disputed = {label for scope in scopes for label in scope['candidates']}
    automatic_sources = {(row['selected'], row['source']): row for row in automatic}
    scope_values = {}
    orders = {citation: order for _, citation, text, _ in changes
              if ordered_updates and (order := _ordering(text, fields, multiple=multiple_orders))}
    confirmed, missing, active, retired = [], [], [], []
    offers, decisions = [], []
    asked = {step['sequence']: step for step in goal.get('steps', ())
             if choice_rules and CHOICE_OFFER in step['observation']}
    replies = {reply['citation']: reply for reply in goal.get('reply_sources', ())} if asked else {}
    for field in fields:
        known = [(value, citation) for text, citation in evidence for value in field.records(text)]
        for _, citation, text, question in changes:
            order = orders.get(citation, {}).get(field)
            scoped = (citation, field)
            replaces = order is not None or scoped in scoped_updates
            if scoped in scoped_updates:
                values = [scoped_updates[scoped]]
            elif order is not None:
                values = order[1]
            elif stage:
                values = list(_stage_values(field, text, scoped_withdrawals))
            else:
                values = list(field.records(text, user=True))
            if not values and citation in replies:
                decision = _choice_reply(field, known, replies[citation], asked)
                if decision:
                    decisions.append(decision)
                    if decision['choice'] is not None:
                        values = [decision['choice']['value']]
            if not values and question == field.question:
                clauses = goal_guidance_sources.standalone_clauses(text)
                if len(clauses) == 1 and not clauses[0][2]:
                    value = goal_chat_fields._literal(clauses[0][1])
                    if value and _BARE_CODE.fullmatch(value):
                        values = [value]
            if values:
                current = goal_draft_gates._confirmed(known)
                updated = [(value, citation) for value in values]
                replacement = goal_draft_gates._confirmed(updated)
                if not replaces and current and replacement and current[0] == replacement[0]:
                    updated.extend(known)
                elif current:
                    retired.extend((field, value, origin) for value, origin in known)
                known = updated
        if field.label in disputed:
            continue
        if record := goal_draft_gates._confirmed(known):
            value, citation = record
            confirmed.append({'field': field.label, 'value': value, 'citation': citation})
            active.extend((field, value, origin) for _, origin in known)
        else:
            missing.append({'field': field.label, 'question': field.question})
            if len(known) == 1 and known[0][0] is None:
                if withdrawal := automatic_sources.get((field.label, known[0][1])):
                    scope_values[field.label] = withdrawal
            if choice_rules and (offer := _offer(field, known)):
                offers.append(offer)
    clauses = goal_guidance_sources.standalone_clauses(goal['objective'], comma_before=_HOLD_WRITES)
    hold_writes = any(not inquiry and _HOLD_WRITES.fullmatch(clause) for _, clause, inquiry in clauses)
    result = {'confirmed': confirmed, 'missing': missing, 'hold_writes': hold_writes,
              'fields': fields, 'active': tuple(dict.fromkeys(active)), 'retired': tuple(dict.fromkeys(retired))}
    if offers:
        result['choice_offers'] = offers
    if decisions:
        result['choice_replies'] = decisions
    if scopes:
        result['scope_pending'] = scopes
    if read:
        result['scope_read'] = read
    if scope_replies:
        result['scope_replies'] = scope_replies
    if automatic:
        result['scope_automatic'] = automatic
    if scope_values:
        result['scope_values'] = scope_values
    if scope_replies or automatic:
        result['scope_clauses'] = recognized
    if orders:
        result['ordered_updates'] = [
            {'citation': citation, 'field': field.label, 'offsets': list(offsets), 'values': values}
            for citation, updates in orders.items() for field, (offsets, values) in updates.items()
        ]
        result['ordered_multi'] = any(sum(len(offsets) for offsets, _ in updates.values()) > 2
                                      for updates in orders.values())
    return result


def public_state(prerequisites):
    if not prerequisites:
        return None
    keys = ('confirmed', 'missing', 'hold_writes', 'alternatives', 'choice_offers')
    state = {key: prerequisites[key] for key in keys if key in prerequisites}
    if scopes := prerequisites.get('scope_pending'):
        state['missing'] = [{'field': row['field'], 'question': row['question']} for row in scopes] + state['missing']
    state['hold_writes'] = bool(scopes or prerequisites['hold_writes'] and prerequisites['missing'])
    return state


def check_action(prerequisites, action):
    if not prerequisites:
        return
    tool = action['tool']
    if prerequisites.get('scope_read') and tool in ('write_artifact', 'deliver', 'finish'):
        raise ValueError('先核對指定附件的同名核定紀錄，再決定撤回範圍。')
    if prerequisites.get('scope_pending') and tool in ('write_artifact', 'deliver', 'finish'):
        raise ValueError(prerequisites['scope_pending'][0]['question'])
    if not prerequisites['missing']:
        return
    if tool == 'deliver' or (tool == 'write_artifact' and prerequisites['hold_writes']):
        fields = '、'.join(row['field'] for row in prerequisites['missing'])
        raise ValueError(f'交付前仍需核定{fields}。請保留已核對資料，只詢問必要缺項。')
