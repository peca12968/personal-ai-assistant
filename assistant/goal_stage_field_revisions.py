"""Publish verified field and type changes as a separate, replayable delivery."""
from decimal import Decimal
import hashlib
import json
import uuid

from . import artifacts, goal_stage_field_sources as fields, goal_stage_files as stage, goal_stages
from . import json_documents, json_statistics
from .acceptance import strict_json
from .answer_runs import lease
from .chat_history import assert_active
from .tasks import parse_csv

PREPARE = 'prepare_stage_field_revision'
REPLACE = 'replace_stage_field_revision'
REPLACEMENT = 'stage_field_revision_replacement_v1'
REQUEST = 'stage_field_revision_request_v1'
BATCH_REQUEST = 'stage_field_revision_request_v2'
MULTI_SOURCE_REQUEST = 'stage_field_revision_request_v3'
TYPE_REQUEST = 'stage_field_type_revision_request_v1'
RESULT = 'stage_field_revision_result_v1'
ERROR = '修正版與原交付、選定欄位或新版來源不符，請重新核對。'
STALE = '待交付的修訂草稿已變更，請重新查看目前版本。'


def _steps(db, gid):
    return db.execute('SELECT sequence,action_json,observation_json FROM autonomous_steps WHERE goal_id=? ORDER BY sequence',
                      (gid,)).fetchall()


def _hash(content):
    return hashlib.sha256(content.encode('utf-8')).hexdigest()


def _original(db, sid, gid, *, verify=False):
    last = db.execute('''SELECT sequence,observation_json FROM autonomous_steps WHERE goal_id=?
        ORDER BY sequence DESC LIMIT 1''', (gid,)).fetchone()
    if last is None:
        return None
    sequence, observation = last
    observed = strict_json(observation)
    if not observed.keys() & {fields.RECEIPT, RESULT}:
        return None
    receipt, content = artifacts.saved_delivery(db, sid, gid, None)
    if content is None:
        return None
    if fields.RECEIPT in observed:
        if verify:
            _verify_original_sources(db, gid)
        proof = observed[fields.RECEIPT]
        sources = [{**row, 'goal': gid} for row in proof['fields']]
    else:
        if verify:
            _verify_lineage(db, sid, gid)
        proof = observed[RESULT]
        sources = proof['fields']
    if {key: proof[key] for key in ('filename', 'sha256')} != {
            'filename': receipt['name'], 'sha256': receipt['sha256']}:
        raise ValueError(ERROR)
    layout = {'filename': receipt['name'], 'fields': [row['field'] for row in sources]}
    if types := proof.get('types'):
        layout['types'] = types
    fields.check(content, {'layout': layout, 'missing': [], 'verified': sources})
    return {'goal': gid, 'sequence': sequence, 'file': receipt, 'content': content, 'fields': sources, 'layout': layout}


def _verify_original_sources(db, gid):
    stage.validate_saved(db, handoffs_present=True, artifacts_present=True, replies_present=True,
                         guidance_present=True, only_goal=gid)


def _verify_lineage(db, sid, gid):
    while is_revision(db, gid):
        objective, status = db.execute('SELECT objective,status FROM autonomous_goals WHERE id=? AND session_id=?',
                                       (gid, sid)).fetchone()
        if status != 'report_ready':
            raise ValueError(ERROR)
        gid = _verify_revision(db, gid, sid, objective, status)['comparison']['parent']
    _verify_original_sources(db, gid)


def _successor(db, gid):
    children = db.execute('''SELECT h.goal_id FROM autonomous_handoffs h
        JOIN autonomous_steps s ON s.goal_id=h.goal_id AND s.sequence=1
        WHERE h.parent_goal_id=? AND json_extract(s.action_json,'$.tool')=?''', (gid, PREPARE)).fetchall()
    if len(children) > 1:
        raise ValueError(ERROR)
    return children[0][0] if children else None


def _replace(content, field, value):
    # The verified input is a flat object. Preserve all bytes outside the selected value.
    decoder = json.JSONDecoder(parse_float=Decimal)
    position = len(content) - len(content.lstrip()) + 1
    while position < len(content):
        position = len(content) - len(content[position:].lstrip())
        key, end = decoder.raw_decode(content, position)
        position = content.index(':', end) + 1
        start = len(content) - len(content[position:].lstrip())
        old, end = decoder.raw_decode(content, start)
        if key == field:
            if isinstance(old, str):
                token = json.dumps(value, ensure_ascii=False)
            else:
                try:
                    new = strict_json(value, parse_float=Decimal)
                except ValueError:
                    raise ValueError('新版欄位須保留原 JSON 的數字或布林型別。') from None
                types = (int, Decimal) if type(old) in (int, Decimal) else (bool,)
                if type(new) not in types:
                    raise ValueError('新版欄位須保留原 JSON 的數字或布林型別。')
                token = value
            return content[:start] + token + content[end:]
        position = content.index(',', end) + 1
    raise ValueError(ERROR)


def _csv_row(filename, content):
    if not artifacts.filename(filename).lower().endswith('.csv'):
        raise ValueError('請選擇新版 CSV 來源。')
    size = len(artifacts.payload(filename, content))
    header, rows = parse_csv(content.removeprefix('\ufeff'))
    if len(rows) != 1:
        raise ValueError('新版 CSV 須有一列有效資料，且包含選定的欄位。')
    return dict(zip(header, rows[0], strict=True)), size


def _field_names(requested):
    if (not isinstance(requested, list) or not requested
            or any(not isinstance(name, str) or not 1 <= len(name) <= 80 for name in requested)
            or len(set(requested)) != len(requested)):
        raise ValueError('請選擇要修正的欄位，每個欄位只選一次。')
    return requested


def _documents(base, requested, filename, content, sources):
    if sources is None:
        return [{'fields': _field_names(requested), 'filename': filename, 'content': content}]
    if not isinstance(sources, list) or not 2 <= len(sources) <= 8:
        raise ValueError('請指定兩到八份新版 CSV 來源。')
    layout = {row['field']: index for index, row in enumerate(base['fields'])}
    assigned = set()
    filenames = set()
    documents = []
    for source in sources:
        if not isinstance(source, dict) or set(source) != {'fields', 'filename', 'content'}:
            raise ValueError('新版 CSV 的欄位、檔名或內容不符。')
        name = artifacts.filename(source['filename'])
        if name.casefold() in filenames:
            raise ValueError('多份來源需使用不同的檔名。')
        filenames.add(name.casefold())
        value = source['content']
        selected = _field_names(source['fields'])
        if any(field not in layout for field in selected):
            raise ValueError('請選擇原交付已有來源可核對的欄位。')
        if assigned.intersection(selected):
            raise ValueError('每個修正欄位只能指定一份新版來源。')
        assigned.update(selected)
        documents.append({'fields': sorted(selected, key=layout.__getitem__), 'filename': name, 'content': value})
    return sorted(documents, key=lambda item: layout[item['fields'][0]])


def _check_output(base, output):
    if not artifacts.filename(output).lower().endswith('.json') or output.casefold() == base['file']['name'].casefold():
        raise ValueError('請為修正版指定與原交付不同的 JSON 檔名。')


def _type_plan(base, output, requested):
    labels = {'number': '數字', 'string': '字串'}
    if (not isinstance(requested, dict) or not requested
            or any(not isinstance(kind, str) or kind not in labels for kind in requested.values())):
        raise ValueError('請為選定欄位指定 JSON 數字或字串。')
    original_rows = {row['field']: row for row in base['fields']}
    if requested.keys() - original_rows.keys():
        raise ValueError('請選擇原交付已有來源可核對的欄位。')

    updated = base['content']
    parsed = json_documents.Parser(updated, None).parse()
    changes, replacements = [], []
    for field, node in parsed.children:
        if field not in requested:
            continue
        target = requested[field]
        if node.kind not in labels or node.kind == target:
            raise ValueError(f'「{field}」須在 JSON 數字與字串之間更改型別。')
        source = original_rows[field]
        value = source['value']
        if target == 'number' and not json_statistics.NUMBER.fullmatch(value):
            raise ValueError(f'「{field}」的原值不是有效的 JSON 數字，請先核對來源值。')
        token = value if target == 'number' else json.dumps(value, ensure_ascii=False)
        replacements.append((node.start, node.end, token))
        changes.append({'field': field, 'before': source, 'after': source,
                        'before_type': node.kind, 'after_type': target})
    for start, end, token in reversed(replacements):
        updated = updated[:start] + token + updated[end:]

    types = {change['field']: change['after_type'] for change in changes}
    retained = [field for field in original_rows if field not in types]
    current_types = {**base['layout'].get('types', {}), **types}
    layout = {**base['layout'], 'filename': output, 'types': current_types}
    fields.check(updated, {'layout': layout, 'missing': [], 'verified': base['fields']})
    artifacts.payload(output, updated)

    original = base['file']
    params = {'types': types, 'output': output}
    request = {**params, 'parent': {**original, 'goal': base['goal'], 'sequence': base['sequence']}}
    action = {'tool': PREPARE, 'args': params, 'note': '保存使用者指定的 JSON 型別更正。'}
    proof = {'filename': output, 'sha256': _hash(updated), 'fields': base['fields'], 'types': current_types}
    comparison = {'parent': base['goal'], 'original': original, 'output': output, 'changes': changes, 'retained': retained}
    selected = '、'.join(f'「{name}」' for name in types)
    objective = f'更正「{original["name"]}」的{selected} JSON 型別，交付「{output}」'
    lines = [f'已交付「{output}」。', f'原版「{original["name"]}」。']
    for change in changes:
        row = change['after']
        before, after = labels[change['before_type']], labels[change['after_type']]
        lines.append(f'「{row["field"]}」由 JSON {before}改為{after} · 原值 {fields._value_text(row["value"])} · 「{row["filename"]}」。')
    if retained:
        lines.append('沿用原版欄位與原始來源 ' + '、'.join(f'「{name}」' for name in retained))
    return {'comparison': comparison, 'request': request, 'request_type': TYPE_REQUEST, 'action': action,
            'proof': proof, 'objective': objective, 'report': '\n'.join(lines), 'content': updated}


def _plan(base, gid, field, filename, content, output, *, sources=None, types=None):
    _check_output(base, output)
    if types is not None:
        return _type_plan(base, output, types)
    batch = sources is not None or isinstance(field, list)
    requested = field if isinstance(field, list) else [field]
    if sources is None and (batch and len(requested) < 2):
        raise ValueError('請選擇要修正的欄位，每個欄位只選一次。')
    documents = _documents(base, requested, filename, content, sources)

    inputs = {}
    total = 0
    for index, document in enumerate(documents, 1):
        name, data = document['filename'], document['content']
        row, size = _csv_row(name, data)
        total += size
        if sources is not None and total > 48000:
            raise ValueError('新版 CSV 來源合計不可超過 48,000 位元組。')
        digest = _hash(data)
        for selected in document['fields']:
            inputs[selected] = {'field': selected, 'value': row.get(selected, ''), 'filename': name,
                                'sha256': digest, 'citation': f'[修正版來源#{index}]', 'goal': gid}
    selected = [row for row in base['fields'] if row['field'] in inputs]
    if len(selected) != len(inputs):
        raise ValueError('請選擇原交付已有來源可核對的欄位。')
    missing = [row['field'] for row in selected if not inputs[row['field']]['value'].strip()]
    if missing:
        labels = '、'.join(f'「{name}」' for name in missing)
        raise ValueError(f'新版 CSV 還缺 {labels} 的有效值。請補上後重新核對。')

    changes = []
    updated = base['content']
    for original in selected:
        name = original['field']
        after = inputs[name]
        value = after['value']
        if (after['filename'], after['sha256']) == (original['filename'], original['sha256']):
            raise ValueError(f'「{name}」已採用同一份來源。')
        if value != original['value']:
            try:
                updated = _replace(updated, name, value)
            except ValueError as exc:
                raise ValueError(f'「{name}」的新版值無法採用。{exc}') from exc
        changes.append({'field': name, 'before': original, 'after': after})

    revised = {change['field']: change['after'] for change in changes}
    used = [revised.get(row['field'], row) for row in base['fields']]
    retained = [row['field'] for row in used if row['field'] not in revised]
    layout = {**base['layout'], 'filename': output}
    fields.check(updated, {'layout': layout, 'missing': [], 'verified': used})
    artifacts.payload(output, updated)
    selection = {'fields': list(revised)} if batch else {'field': field}
    original_ref = {**base['file'], 'goal': base['goal'], 'sequence': base['sequence']}
    request = {'parent': original_ref, **selection, 'output': output}
    args = {**selection, 'output': output}
    if sources is None:
        request.update(filename=filename, content=content)
        args['filename'] = filename
        request_type = BATCH_REQUEST if batch else REQUEST
    else:
        request['sources'] = documents
        args['sources'] = [{'fields': item['fields'], 'filename': item['filename'],
                            'sha256': _hash(item['content'])} for item in documents]
        request_type = MULTI_SOURCE_REQUEST
    action = {'tool': PREPARE, 'args': args, 'note': '保存使用者選定的新版來源。'}
    proof = {'filename': output, 'sha256': _hash(updated), 'fields': used}
    if types := layout.get('types'):
        proof['types'] = types
    comparison = {'parent': base['goal'], 'original': base['file'], 'output': output, 'retained': retained}
    if batch:
        comparison['changes'] = changes
        labels = '、'.join(f'「{name}」' for name in revised)
        objective = f'修正「{base["file"]["name"]}」的{labels}，交付「{output}」'
        lines = [f'已交付「{output}」。', f'原版「{base["file"]["name"]}」']
        for change in changes:
            before, after = change['before'], change['after']
            lines.extend((f'欄位「{change["field"]}」',
                          f'原值 {fields._value_text(before["value"])} · 「{before["filename"]}」',
                          f'新版 {fields._value_text(after["value"])} · 「{after["filename"]}」 {after["citation"]}'))
        if retained:
            lines.append('沿用原版欄位與原始來源 ' + '、'.join(f'「{name}」' for name in retained))
        report = '\n'.join(lines)
    else:
        change, = changes
        comparison.update(change)
        original, value = change['before'], change['after']['value']
        objective = f'修正「{base["file"]["name"]}」的「{field}」，交付「{output}」'
        report = (f'已交付「{output}」。\n原版「{base["file"]["name"]}」 · 欄位「{field}」\n'
                  f'原值 {fields._value_text(original["value"])} · 「{original["filename"]}」\n'
                  f'新版 {fields._value_text(value)} · 「{filename}」 [修正版來源#1]\n'
                  '沿用原版欄位與原始來源 ' + '、'.join(f'「{name}」' for name in retained))
    return {'comparison': comparison, 'request': request, 'request_type': request_type,
            'action': action, 'proof': proof, 'objective': objective, 'report': report, 'content': updated}


def _encode(data):
    return json.dumps(data, ensure_ascii=False)


def _insert(db, gid, sequence, action, observed):
    db.execute('INSERT INTO autonomous_steps(goal_id,sequence,action_json,observation_json) VALUES(?,?,?,?)',
               (gid, sequence, _encode(action), _encode(observed)))


def prepare(store, sid, parent, fingerprint, field, filename, content, output, *, sources=None, types=None):
    from .goal_guidance import _snapshot

    with lease(store, parent), store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        assert_active(db, sid)
        checked = _snapshot(db, sid, parent)
        if not checked['sources_match'] or checked['fingerprint'] != fingerprint:
            raise ValueError('原交付或參考文件已變更，請重新查看。')
        base = _original(db, sid, parent, verify=True)
        if base is None:
            raise ValueError('此交付沒有可核對的逐欄來源。')
        successor = _successor(db, parent)
        gid = successor or uuid.uuid4().hex
        plan = _plan(base, gid, field, filename, content, output, sources=sources, types=types)
        if successor:
            if _load(db, sid, gid, _steps(db, gid))['request'] == plan['request']:
                return gid
            raise ValueError('此交付已有修正版，請打開修正版後再更新。')
        previous = goal_stages.capture(db, sid, parent)
        db.execute('''INSERT INTO autonomous_goals(id,session_id,objective,status,sources_json) VALUES(?,?,?,?,?)''',
                   (gid, sid, plan['objective'], 'pending', checked['goal']['sources_json']))
        db.execute('INSERT INTO autonomous_delivery(goal_id,enabled) VALUES(?,1)', (gid,))
        db.execute('INSERT INTO autonomous_handoffs(goal_id,parent_goal_id,context_json) VALUES(?,?,?)',
                   (gid, parent, _encode(previous)))
        _insert(db, gid, 1, plan['action'], {plan['request_type']: plan['request']})
    return gid


def _intent(plan):
    return plan['proof']['filename'], plan['content']


def _event(plan, prior=None, *, preserved=False):
    observation = {plan['request_type']: plan['request']}
    if prior is None:
        return plan['action'], observation
    anchor = {'sequence': prior['sequence'], 'request_sha256': goal_stages.digest(prior['request'])}
    observation[REPLACEMENT] = {**anchor, 'preserved_file': preserved}
    action = {'tool': REPLACE, 'args': {**plan['action']['args'], **anchor},
              'note': '更換待交付草稿的來源。'}
    return action, observation


def _load(db, sid, gid, rows, *, verify=False):
    from .autonomy import MAX_STEPS

    try:
        previous = goal_stages.read(db, gid)
        parent = previous['parent_goal_id']
        base = _original(db, sid, parent, verify=verify)
        order = db.execute('SELECT child.rowid > parent.rowid FROM autonomous_goals child JOIN autonomous_goals parent '
                           'ON parent.id=? WHERE child.id=? AND child.session_id=parent.session_id', (parent, gid)).fetchone()
        successor = _successor(db, parent)
        if (previous['report'] != db.execute('SELECT result FROM autonomous_goals WHERE id=?', (parent,)).fetchone()[0]
                or not order or not order[0] or successor != gid):
            raise ValueError(ERROR)

        current = None
        historical_files = set()
        for index, (sequence, saved_action, observed) in enumerate(rows, 1):
            action = strict_json(saved_action)
            if index > 1 and action.get('tool') != REPLACE:
                break
            snapshot = strict_json(observed)
            if TYPE_REQUEST in snapshot:
                recorded = snapshot[TYPE_REQUEST]
                plan = _plan(base, gid, None, None, None, recorded['output'], types=recorded['types'])
            elif MULTI_SOURCE_REQUEST in snapshot:
                recorded = snapshot[MULTI_SOURCE_REQUEST]
                plan = _plan(base, gid, None, None, None, recorded['output'], sources=recorded['sources'])
            else:
                request_type = BATCH_REQUEST if BATCH_REQUEST in snapshot else REQUEST
                recorded = snapshot[request_type]
                selection = recorded['fields' if request_type == BATCH_REQUEST else 'field']
                plan = _plan(base, gid, selection, recorded['filename'], recorded['content'], recorded['output'])
            preserved = snapshot[REPLACEMENT]['preserved_file'] if current else False
            expected_action, expected_snapshot = _event(plan, current, preserved=preserved)
            if (sequence != index or sequence + 2 > MAX_STEPS or type(preserved) is not bool
                    or action != expected_action or snapshot != expected_snapshot
                    or (current and current['request'] == plan['request'])):
                raise ValueError(ERROR)
            if preserved:
                historical_files.add(_intent(current))
            current = {**plan, 'sequence': sequence}
        if current is None:
            raise ValueError(ERROR)
        return {**current, 'historical_files': historical_files}
    except (IndexError, KeyError, TypeError, ValueError, AttributeError):
        raise ValueError(ERROR) from None


def _check_files(db, gid, plan, *, delivered=False):
    actual = {tuple(row) for row in db.execute('SELECT name,content FROM autonomous_artifacts WHERE goal_id=?', (gid,))}
    historical = plan['historical_files']
    expected = historical | {_intent(plan)}
    if (delivered and actual != expected) or (not delivered and actual not in (historical, expected)):
        raise ValueError(ERROR)
    return actual


def replace_pending(store, sid, gid, fingerprint, field, filename, content, output, *, sources=None, types=None):
    from .autonomy import MAX_STEPS
    from .goal_guidance import _snapshot

    with lease(store, gid), store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        assert_active(db, sid)
        checked = _snapshot(db, sid, gid)
        if (checked['fingerprint'] != fingerprint or not checked['sources_match']
                or checked['goal']['status'] != 'pending' or not is_revision(db, gid)):
            raise ValueError(STALE)
        current = _load(db, sid, gid, _steps(db, gid), verify=True)
        if checked['step_count'] != current['sequence']:
            raise ValueError(ERROR)
        base = _original(db, sid, current['comparison']['parent'])
        plan = _plan(base, gid, field, filename, content, output, sources=sources, types=types)
        files = _check_files(db, gid, current)
        if plan['request'] == current['request']:
            return gid
        if current['sequence'] + 3 > MAX_STEPS:
            raise ValueError('此草稿的更換紀錄已達目標步數上限。')
        for saved in files:
            if saved[0].casefold() == output.casefold() and saved != _intent(plan):
                raise ValueError('此檔名已由先前的交付嘗試保留。請指定新的 JSON 檔名。')
        if len(files) >= artifacts.MAX_FILES and _intent(plan) not in files:
            raise ValueError('此目標的檔案數量已達上限，請從原交付另建下一階段。')
        action, observation = _event(plan, current, preserved=_intent(current) in files)
        _insert(db, gid, current['sequence'] + 1, action, observation)
        db.execute('UPDATE autonomous_goals SET objective=?,updated_at=CURRENT_TIMESTAMP WHERE id=?',
                   (plan['objective'], gid))
    return gid


def is_revision(db, gid):
    return db.execute("""SELECT 1 FROM autonomous_steps WHERE goal_id=? AND sequence=1
        AND json_extract(action_json,'$.tool')=?""", (gid, PREPARE)).fetchone() is not None


def review(db, sid, gid, checked):
    plan = _load(db, sid, gid, _steps(db, gid)) if is_revision(db, gid) else None
    comparison = plan['comparison'] if plan else None
    options, child = None, None
    if plan and checked['goal']['status'] == 'pending' and checked['sources_match']:
        request = plan['request']
        options = {'filename': comparison['original']['name'], 'fields': [row['field'] for row in plan['proof']['fields']],
                   'pending': True, 'output': request['output']}
        if plan['request_type'] == TYPE_REQUEST:
            options.update(selected=list(request['types']), type_changes=request['types'])
        else:
            options['selected'] = request['fields'] if 'fields' in request else [request['field']]
    if checked['goal']['status'] == 'report_ready' and checked['sources_match']:
        if successor := _successor(db, gid):
            child = {'goal': successor}
        elif base := _original(db, sid, gid):
            options = {'filename': base['file']['name'], 'fields': base['layout']['fields']}
    return comparison, options, child


def _delivery_steps(plan, saved, receipts):
    name = plan['proof']['filename']
    write = {'tool': 'write_artifact', 'args': {'filename': name, 'content': plan['content']},
             'note': '只更新已選定的欄位。'}
    report = plan['report']
    delivery = {'tool': 'deliver', 'args': {'filenames': [name], 'report': report}, 'note': '交付獨立修正版。'}
    return ((write, {'artifact': saved}), (delivery, {'artifacts': receipts, 'report': report, RESULT: plan['proof']}))


def run(store, sid, gid, cancel, progress):
    """The caller owns the goal lease. An interrupted publication can be retried."""
    from .goal_guidance import _snapshot

    with store.connect() as db:
        db.execute('BEGIN')
        assert_active(db, sid)
        start = _snapshot(db, sid, gid)
        if not start['sources_match'] or start['goal']['status'] != 'pending':
            raise ValueError('修正版或參考文件已變更，請重新核對。')
        plan = _load(db, sid, gid, _steps(db, gid), verify=True)
        if start['step_count'] != plan['sequence']:
            raise ValueError(ERROR)
        _check_files(db, gid, plan)
    if cancel.is_set():
        return 'cancelled'
    name = plan['proof']['filename']
    saved = artifacts.write(store, gid, name, plan['content'])
    progress({'step': plan['sequence'] + 1, 'tool': 'write_artifact', 'note': '新版已寫入，正在核對。'})
    receipts = artifacts.deliver(store, gid, [name], expected={name.casefold(): plan['content']})
    with store.connect() as db:
        db.execute('BEGIN IMMEDIATE')
        assert_active(db, sid)
        current = _snapshot(db, sid, gid)
        if (current['goal'] != start['goal'] or not current['sources_match'] or current['step_count'] != plan['sequence']
                or _load(db, sid, gid, _steps(db, gid)) != plan):
            raise ValueError('修正版或參考文件已變更，請重新核對。')
        _check_files(db, gid, plan, delivered=True)
        if cancel.is_set():
            return 'cancelled'
        for sequence, (action, observed) in enumerate(_delivery_steps(plan, saved, receipts), plan['sequence'] + 1):
            _insert(db, gid, sequence, action, observed)
        db.execute("UPDATE autonomous_goals SET status='report_ready',result=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                   (plan['report'], gid))
    progress({'step': plan['sequence'] + 2, 'tool': 'deliver', 'note': '修正版已交付。'})
    return 'report_ready'


def validate_saved(db, *, dependencies_present):
    marked = db.execute("""SELECT DISTINCT g.id,g.session_id,g.objective,g.status FROM autonomous_goals g
        JOIN autonomous_steps s ON s.goal_id=g.id WHERE json_extract(s.action_json,'$.tool') IN (?,?)
        OR json_type(s.observation_json,?) IS NOT NULL OR json_type(s.observation_json,?) IS NOT NULL
        OR json_type(s.observation_json,?) IS NOT NULL OR json_type(s.observation_json,?) IS NOT NULL
        OR json_type(s.observation_json,?) IS NOT NULL OR json_type(s.observation_json,?) IS NOT NULL""",
        (PREPARE, REPLACE, '$.' + REQUEST, '$.' + BATCH_REQUEST, '$.' + RESULT, '$.' + REPLACEMENT,
         '$.' + MULTI_SOURCE_REQUEST, '$.' + TYPE_REQUEST)).fetchall()
    for gid, sid, objective, status in marked:
        if not dependencies_present:
            raise ValueError(ERROR)
        _verify_revision(db, gid, sid, objective, status)


def _verify_revision(db, gid, sid, objective, status):
    rows = _steps(db, gid)
    plan = _load(db, sid, gid, rows)
    prefix = plan['sequence']
    if not artifacts.enabled(db, gid) or objective != plan['objective'] or len(rows) != {
            'pending': prefix, 'report_ready': prefix + 2}.get(status):
        raise ValueError(ERROR)
    _check_files(db, gid, plan, delivered=status == 'report_ready')
    if status == 'report_ready':
        receipt, content = artifacts.saved_delivery(db, sid, gid, None)
        if (receipt != {'name': plan['proof']['filename'], 'sha256': plan['proof']['sha256']} or content != plan['content']):
            raise ValueError(ERROR)
        try:
            actual_steps = [(sequence, strict_json(action), strict_json(observed)) for sequence, action, observed in rows[prefix:]]
            written = actual_steps[0][2]['artifact']
            receipts = actual_steps[1][2]['artifacts']
            expected_steps = [(sequence, action, observed) for sequence, (action, observed)
                              in enumerate(_delivery_steps(plan, written, receipts), prefix + 1)]
            if actual_steps != expected_steps or any(written[key] != receipts[0][key]
                                                     for key in ('name', 'sha256', 'size_bytes')):
                raise ValueError(ERROR)
        except (TypeError, ValueError, KeyError, IndexError, AttributeError):
            raise ValueError(ERROR) from None
    return plan
