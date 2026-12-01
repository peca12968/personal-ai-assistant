"""Bind an explicitly carried chat comparison to the two original delivery receipts."""
import hashlib
import re
from pathlib import Path

from . import artifacts, autonomy_status, goal_comparison_handoff, goal_conversation
from . import goal_guidance_sources, goal_reply_sources
from .acceptance import strict_json
from .tasks import parse_csv

KEY = 'delivery_comparison_reference'
MARK = 'delivery_comparison_check'
PAYLOAD = 'verified_delivery_comparison'
GUIDANCE = ('verified_delivery_comparison 是依原回答選定的原工作與交付版本，本步重新核對的資料。'
            'files 的順序對應 fields 的 left、right 和 recorded_reasons。以各來源自己的 title、name、sha256 交接，'
            '原始交付表的指紋就是該來源的 sha256，照指定欄序填入，disk 是目前副本狀態。'
            '只有數字不能推定原因；有單方註記須標明出處。'
            '已確認的部分直接完成，不要重問或要求匯入。無法重新核對的部分留待確認，不從舊聊天或步驟補值。'
            'conversation_context.delivery_comparison_reference 若有 format_edits，依時間順序套用使用者的格式更正。'
            'work_order 是輸出時的工作編號順序，請按編號搬移整組數值、名稱及收據，原 files 中左右兩方的身分不變。'
            'unknown_reason 指原因未知時原因欄的指定原文。目標當次指示及後續正式更正優先。')


def _requested(objective, proof):
    clauses = [clause for _, clause, inquiry in goal_guidance_sources.standalone_clauses(objective) if not inquiry]
    if any(goal_comparison_handoff._CANCEL.match(c) or re.search(
            r'(?:^|[，,])(?:請)?(?:不要|不用|不必|別|先別)(?:帶入|沿用|使用|採用|核對|依照|照|用)'
            r'[^。；;]{0,60}(?:比較|表|收據|指紋)', c) for c in clauses):
        return False
    if goal_comparison_handoff._intent(objective):
        return True
    if any(re.match(r'^(?:請)?(?:把|將)(?:剛才|剛剛|上一輪)的?比較(?:結果|表)?(?:依|照|按)'
                    r'(?:照)?(?:我|剛才|上述|剛剛)?(?:更正|指定|說|調整)?的?(?:順序|格式|欄序)'
                    r'(?:整理|做成|製作|輸出|匯出|交付)', clause) for clause in clauses):
        return True
    row = proof.get('row')
    if not row:
        return False
    # Resolve a reference to the shared filename against the actual compared
    # deliveries. A different item or another table cannot authorize this row.
    names = {s['name'] for s in proof['files']}
    if len(names) == 1:
        name = names.pop()
        table = '|'.join(re.escape(n) for n in (name, Path(name).stem))
        use_source = re.compile(rf'^(?:請)?(?:{re.escape(row)}(?:的數量)?)?(?:依照|根據|按照|照|用)'
                                rf'(?:剛才|剛剛|前面)(?:的)?(?:那|這)?(?:兩|2)(?:張|份)(?:{table})'
                                r'(?:來)?(?:計算|算|核對|製作|整理)(?=[，,。；;\s]|$)')
        if any(use_source.match(c) for c in clauses):
            return True
    fields = '|'.join(re.escape(f['field']) for f in proof['fields'])
    subject = r'(?:兩館|兩站|兩邊|兩份表(?:中|裡)?|兩件工作)?(?:的)?'
    request = re.compile(rf'^(?:請)?(?:把|將|依照|使用|沿用)(?:剛才|剛剛|上一輪)(?:的)?{subject}'
                         rf'{re.escape(row)}(?:那列)?的(?:{fields})(?:的)?(?:比較|差異)(?:整理|做成|製作|輸出|匯出|交付)')
    return any(request.match(c) for c in clauses)


def _format_edit(text, files):
    labels = {}
    for source in files:
        for name in (source['work'], source.get('title', source['work'])):
            labels.setdefault(name, set()).add(source['goal_id'])
    ids = {name: next(iter(matches)) for name, matches in labels.items() if len(matches) == 1}
    names = '|'.join(re.escape(n) for n in sorted(ids, key=len, reverse=True))
    if not names or len(text) > 500:
        return None
    text = re.sub(r'^(?:請)?(?:交接表|差異表|比較表|輸出|CSV)?(?:的)?(?:順序|格式|欄序)'
                  r'(?:再)?(?:改一下|調整一下|改成|改為)?[：:]\s*', '', text.strip(), flags=re.I)
    first, second = f'(?P<a>{names})', f'(?P<b>{names})'
    result = {}
    for clause in re.split(r'[；;。\n]+|[，,]\s*(?=(?:若|如果)?(?:差異)?原因)', text.rstrip('。').strip()):
        part = clause.strip().removeprefix('請')
        relative = re.fullmatch(first + r'(?:改)?(?:放在|放|排在|排|列在|列|移到|在)' + second
                                + r'(?P<position>前|後)(?:面|頭)?', part)
        ordered = (relative or re.fullmatch(r'先(?:放|列|寫)?' + first + r'[，,、 ]*(?:再|然後)(?:放|列|寫)?' + second, part)
                   or re.fullmatch(r'(?:欄序|順序)(?:改成|改為|用|是)' + first + r'\s*[、，,]\s*' + second, part)
                   or re.fullmatch(first + r'在前[，,、 ]+' + second + r'在後', part))
        if ordered:
            a, b = ids[ordered['a']], ids[ordered['b']]
            if a == b:
                return None
            result['work_order'] = [b, a] if relative and relative['position'] == '後' else [a, b]
            continue
        if single := re.fullmatch(first + r'(?:改)?(?:放|排|列|擺|移到)?(?:在|到)?(?P<position>前|後)(?:面)?', part):
            chosen = ids[single['a']]
            other = next(s['goal_id'] for s in files if s['goal_id'] != chosen)
            result['work_order'] = [chosen, other] if single['position'] == '前' else [other, chosen]
            continue
        unknown = re.fullmatch(r'(?:如果|若)?(?:差異)?原因(?:欄)?(?:不明|未知|未確認|未記載|沒有記載)'
                               r'(?:的話|時)?[，, ]*(?:就|請)?(?:統一)?(?:填寫|標示|填|寫|標)(?:為|成|上)?'
                               r'\s*(?:「([\w -]{1,32})」|([\w-]{1,32}))', part)
        if not unknown:
            return None
        result['unknown_reason'] = unknown[1] or unknown[2]
    return result or None


def _paired(db, sid, user, reply, before):
    result = autonomy_status._latest_completed_answer(db, sid, before)
    if not result:
        return None
    answer, context = result
    for saved, role, message_id, text in (
            (user, 'user', answer['user_id'], answer['request']),
            (reply, 'assistant', answer['id'], answer['content'])):
        if (saved['content_truncated'] or saved['role'] != role or saved['message_id'] != message_id
                or saved['content'] != text):
            return None
    return context


def _origin(db, sid, objective, messages, *, creating=False):
    if len(messages) < 2 or not re.search(r'比較|差異|(?:兩|2)(?:份|張)', objective):
        return None
    before = None if creating else messages[-1]['message_id'] + 1
    later = []
    for i in range(len(messages) - 2, -1, -2):
        user, reply = messages[i:i + 2]
        context = _paired(db, sid, user, reply, before)
        if context is None:
            return None
        proof = context.get('autonomous_goals', {}).get('delivery_comparison')
        if proof:
            files = proof.get('files', [])
            if (proof.get('status') != 'compared' or not proof.get('fields') or len(files) != 2
                    or not all(s.get('goal_id') and s.get('work') and s.get('status') == 'record' and s.get('sha256') for s in files)
                    or files[0]['goal_id'] == files[1]['goal_id']
                    or not _requested(objective, proof)):
                return None
            reference = {'answer_id': reply['message_id'], 'sha256': goal_conversation.digest(proof)}
            edits = []
            for message, answer_id in reversed(later):
                edit = _format_edit(message['content'], files)
                if not edit:
                    return None
                edits.append({'user_id': message['message_id'], 'answer_id': answer_id, **edit})
            if edits:
                reference['format_edits'] = edits
            return proof, reference
        if (context.get('image_inputs') or not re.search(r'原因|順序|前|後|先|欄序', user['content'])
                or db.execute('SELECT 1 FROM messages WHERE session_id=? AND id>? AND id<? LIMIT 1',
                              (sid, user['message_id'], reply['message_id'])).fetchone()):
            return None
        later.append((user, reply['message_id']))
        before = user['message_id']
    return None


def capture(db, sid, objective, messages):
    if result := _origin(db, sid, objective, messages, creating=True):
        return result[1]


def original(db, sid, objective, messages, reference):
    result = _origin(db, sid, objective, messages)
    if not result or reference != result[1]:
        raise ValueError('交付比較交接與原對話或回答來源不符。')
    return result[0]


def _project(proof, disks):
    if (not isinstance(disks, list) or len(disks) != 2 or
            any(d not in (None, 'matches', 'changed', 'missing', 'unverified') for d in disks)):
        raise ValueError('交付比較缺少兩份來源的核對狀態。')
    files = []
    for source, disk in zip(proof['files'], disks):
        entry = {key: source[key] for key in ('goal_id', 'title', 'work', 'name') if key in source}
        if disk is None:
            entry['status'] = 'original_unverified'
        else:
            entry.update(status='record', sha256=source['sha256'], disk=disk)
        files.append(entry)
    fields = [dict(f) for f in proof['fields']]
    for side, disk in zip(('left', 'right'), disks):
        if disk is None:
            for f in fields:
                f.pop(side, None)
                f['status'] = 'unknown'
    result = {'status': 'compared' if all(disks) else 'incomplete', 'row': proof['row'], 'files': files, 'fields': fields}
    if 'recorded_reasons' in proof:
        result['recorded_reasons'] = [r if d is not None else {} for r, d in zip(proof['recorded_reasons'], disks)]
    return result


def evidence(store, sid, proof):
    with store.connect() as db:
        db.execute('BEGIN')
        return evidence_in(db, store, sid, proof)


def evidence_in(db, store, sid, proof):
    return _project(proof, input_disks(db, store, sid, proof))


def input_disks(db, store, sid, proof, *, projected=False):
    disks = []
    for index, source in enumerate(proof['files']):
        if projected and source['status'] != 'record':
            disks.append(None)
            continue
        receipt, body = artifacts.read_delivery(store, db, sid, source['goal_id'], source['name'])
        matches = receipt.get('sha256') == source['sha256'] and receipt.get('name') == source['name']
        if matches:
            info, record = artifacts.delivery_record(receipt['name'], body, proof['row'])
            side = ('left', 'right')[index]
            values = {f['field']: f[side] for f in proof['fields'] if side in f}
            if 'recorded_reasons' in proof:
                values.update(proof['recorded_reasons'][index])
            # Chat projections retain the row label and file digest, but omit the row-key header.
            matches = (record is not None and (projected or info.get('row_key') == source.get('row_key'))
                       and all(k in record and type(record[k]) is type(v) and record[k] == v
                               for k, v in values.items()))
        disks.append(receipt['disk'] if matches else None)
    return disks


def sources(proof):
    return proof['files']


def replay(proof, mark):
    return _project(proof, mark.get('disks') if isinstance(mark, dict) else None)


def stamp(value):
    return {'disks': [s.get('disk') for s in value['files']], 'sha256': goal_conversation.digest(value)}


def layout_request(objective, guidance, replies, sequence):
    # A later user instruction can replace the initial output order. Only apply a
    # positional check when the active instruction itself names both columns.
    notes = [(s['notes_start'], s['content']) for s in guidance if s['steps_seen'] < sequence]
    notes.extend((s['notes_start'], s['answer']) for s in replies if s['ask_sequence'] < sequence)
    for _, note in sorted(notes, reverse=True):
        if re.search(r'欄|順序|指紋|SHA[- ]?256', note, re.I):
            return ' '.join(re.findall(r'[\w.-]+\.csv', objective, re.I)) + '\n' + note
    return objective


def check_csv(objective, args, current):
    if not args['filename'].lower().endswith('.csv') or args['filename'].casefold() not in objective.casefold():
        return
    spec = re.search(r'(?:最後|末)(?:兩|2)欄([^。；;！？!?\n]{1,160})', objective)
    if (not spec or not re.search(r'SHA[- ]?256|指紋', spec[1], re.I)
            or re.search(r'不(?:要|必|用)|無須', spec[1])):
        return
    positions = []
    for source in current['files']:
        aliases = {source['work'], source.get('title', source['work'])}
        found = [spec[1].find(alias) for alias in aliases if alias in spec[1]]
        if not found:
            return
        positions.append(min(found))
    if positions[0] == positions[1]:
        return
    ordered = sorted(zip(positions, current['files']), key=lambda pair: pair[0])
    hashes = [s.get('sha256') for _, s in ordered]
    header, rows = parse_csv(args['content'].removeprefix('\ufeff'))
    for i, column in enumerate(header[-2:]):
        other = ordered[1-i][1]
        own = ordered[i][1]
        if (any(name in column for name in (other['work'], other.get('title', other['work'])))
                and not any(name in column for name in (own['work'], own.get('title', own['work'])))):
            raise ValueError('最後兩欄的來源名稱與指定順序不符。')
    relevant = [r for r in rows if current['row'] in r] or rows
    if not relevant or any(len(r) < 2 or any(
            (cell != digest if digest else re.search(r'(?i)[a-f0-9]{64}', cell))
            for cell, digest in zip(r[-2:], hashes)) for r in relevant):
        raise ValueError('請按目標點名的順序，把可核對的原始交付表 SHA-256 填入最後兩欄；缺少來源的一方標為待確認。')


def check_action(objective, action, steps, current):
    return check_file_action(objective, action, steps, current, check_csv, MARK, stamp(current))


def check_file_action(objective, action, steps, current, validate_csv, mark, receipt):
    if action['tool'] == 'write_artifact':
        validate_csv(objective, action['args'], current)
    if action['tool'] != 'deliver':
        return None
    writes = {step['action']['args']['filename'].casefold(): step for step in steps
              if step['action']['tool'] == 'write_artifact'}
    expected = {}
    for name in action['args']['filenames']:
        step = writes.get(name.casefold())
        if not step or step['observation'].get(mark) != receipt:
            raise ValueError('檔案尚未依目前的交付來源核對，請重新製作要交付的版本。')
        validate_csv(objective, step['action']['args'], current)
        expected[name.casefold()] = step['action']['args']['content']
    return expected


def validate_steps(db, gid, objective, proof):
    validate_file_steps(db, gid, objective, proof, MARK, replay, stamp, check_action)


def validate_file_steps(db, gid, objective, proof, mark_key, restore_evidence, make_stamp, validate_action):
    prior = []
    notes, count = db.execute('SELECT notes,(SELECT COUNT(*) FROM autonomous_steps WHERE goal_id=g.id) '
                              'FROM autonomous_goals g WHERE id=?', (gid,)).fetchone()
    guidance = goal_guidance_sources.read(db, gid, notes, count)
    replies = goal_reply_sources.read(db, gid, notes, include_positions=True)
    for raw_action, raw_obs in db.execute('SELECT action_json,observation_json FROM autonomous_steps '
                                          'WHERE goal_id=? ORDER BY sequence', (gid,)):
        action, obs = strict_json(raw_action), strict_json(raw_obs)
        if action['tool'] in ('finish', 'write_artifact', 'deliver'):
            mark = obs.get(mark_key)
            current = restore_evidence(proof, mark)
            if mark != make_stamp(current):
                raise ValueError('交付來源的步驟指紋與原回答不符。')
            layout = layout_request(objective, guidance, replies, len(prior) + 1)
            expected = validate_action(layout, action, prior, current)
            if action['tool'] == 'write_artifact':
                args = action['args']
                digest = hashlib.sha256(artifacts.payload(args['filename'], args['content'])).hexdigest()
                if obs.get('artifact', {}).get('sha256') != digest:
                    raise ValueError('交付比較檔案的寫入內容與收據不符。')
            elif expected is not None:
                actual = {r['name'].casefold(): r['sha256'] for r in obs.get('artifacts', [])}
                if actual != {name: hashlib.sha256(text.encode('utf-8')).hexdigest() for name, text in expected.items()}:
                    raise ValueError('交付比較的最終檔案與核對過的寫入紀錄不符。')
        elif mark_key in obs:
            raise ValueError('非交付步驟含交付比較核對紀錄。')
        prior.append({'action': action, 'observation': obs})
