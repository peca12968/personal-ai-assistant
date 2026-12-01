"""Resolve a recent CSV by its delivered name and carry its receipt into a goal."""
import re
import unicodedata
from pathlib import Path

from . import artifacts, delivery_followup, goal_conversation, goal_delivery_handoff, issued_rows
from .acceptance import strict_json
from .context import _instruction_text
from .tasks import parse_csv

CHAT = 'issued_table'
KEY = 'issued_table_reference'
MARK = 'issued_table_check'
PAYLOAD = 'verified_issued_table'
GUIDANCE = ('verified_issued_table 依原工作與步驟重新核對。fields 的字串是上版已交付值；'
            'user_report 是使用者本輪原話，套用明確的新回報及保留的條件。若有 previous_request，'
            '它是同一次查表的首問；使用其中的訂量或條件，user_report 補齊要使用的列。'
            'sha256 是原表的完整指紋。disk 是本步磁碟副本狀態。'
            '原表無法核對時，不得從歷史回答取回它的欄位或指紋。'
            'group.rows 各列獨立：unique 的 values 是已保存原值，missing、duplicate 或空白欄位保留未知。'
            '依 table_request 或 user_report 的條件逐列處理；cell_updates 按順序只更新點名列的指定欄位。'
            '完成其餘有依據的欄位，按使用者指定順序交付。')
_PREFIX = re.compile(r'(?:剛才|剛剛|上一輪|最近)(?:所)?(?:交付|核對|查過|產出)?的?(?:那[份張])?')
_NAME = re.compile(r'(?:「([^」\n]{1,80}\.csv)」|《([^》\n]{1,80}\.csv)》|([\w.-]{1,80}\.csv)(?![\w.]|/)|'
                   r'([\w-]{1,64}?表)(?=[\s，,。；;？?、與和及中上的]|以及|交付|製作|整理|輸出|計算|核對|$))', re.I)
_NEGATED = re.compile(r'(?:不要|不用|不必|無須|先別|別再|取消|撤回)[^。！？!?；;\n]{0,80}(?:表|\.csv)', re.I)
_TIME = re.compile(r'(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?!\d)')
_INTENT = re.compile(r'查|核對|依|沿用|參考|根據|使用|取用|請用|製作|交接|交付|整理|'
                     r'指紋|SHA[- ]?256|多少|幾[件份分鐘天箱]', re.I)
_HASH_ONLY = re.compile(r'(?:只|僅)(?:需|要|查|附|回覆|回|核對|提供|列出)[^，,。；;\n]{0,24}(?:指紋|SHA[- ]?256)', re.I)


def reference(text):
    if len(text) > 2000:
        return None
    visible = _instruction_text(text, mask_unclosed=True)
    if not _INTENT.search(visible) or _NEGATED.search(visible):
        return None
    names = []
    for prefix in _PREFIX.finditer(text):
        offset = len(unicodedata.normalize('NFKC', text[:prefix.start()]))
        if not visible.startswith(prefix[0], offset):
            continue
        match = _NAME.match(text, prefix.end())
        if match and not re.search(r'(?:不要|不用|不必|無須|別|撤回|取消)[^。；;！？!?\n]{0,64}$',
                                   visible[:offset]):
            names.append(next(v for v in match.groups() if v))
    return names[0] if len(names) == 1 else None


def matches(name, label):
    stem = Path(name).stem
    return name.lower().endswith('.csv') and label.casefold() in {
        name.casefold(), stem.casefold(), (stem + '表').casefold()}


def _project_row(question, header, row):
    if _HASH_ONLY.search(question):
        return {}
    clock = _TIME.search(question)
    fields = {k: v for k, v in zip(header[1:], row[1:]) if artifacts.bounded_scalar(v)
              and (k in question or (clock and _TIME.fullmatch(v)))}
    if not fields or len(fields) > 16 or not artifacts.bounded_scalar(row[0]):
        return {}
    return {header[0]: row[0], **fields}


def _fields(question, header, rows):
    # The first column identifies a record. Only supply explicitly named fields
    # or clock values when the request includes a clock reading.
    def mentioned(value):
        if not value or not artifacts.bounded_scalar(value):
            return False
        if value.isdecimal():
            key = re.escape(header[0])
            return re.search(rf'(?:首欄|列名|{key})\s*(?:是|為|[：:=])?\s*[「"]?'
                             + re.escape(value) + r'(?![\d.])', question)
        return re.search(r'(?<![a-zA-Z0-9_.-])' + re.escape(value) + r'(?![a-zA-Z0-9_.-])', question)

    selected = [r for r in rows if mentioned(r[0])]
    return _project_row(question, header, selected[0]) if len(selected) == 1 else {}


def _choice_names(text):
    if len(text) > 160 or '\n' in text:
        return set()
    value = text.strip().removesuffix('。').strip()
    match = re.fullmatch(r'(?:「([^「」\n]{1,120})」|([\w .()（）/-]{1,120}?))\s*(?:那一?列|這一?列)?', value)
    if not match:
        return set()
    # A literal row name could itself end in 那列. Such a collision needs clarification.
    return {value, (match[1] or match[2]).strip()}


def _pending(db, sid, before):
    from .autonomy_status import _latest_completed_answer
    source = _latest_completed_answer(db, sid, before)
    if not source:
        return None
    latest = source[0]
    latest_table = source[1].get('autonomous_goals', {}).get(CHAT, {})
    attempted = []
    while source:
        answer, context = source
        table = context.get('autonomous_goals', {}).get(CHAT, {})
        if context.get('image_inputs'):
            return None
        if table.get('status') == 'file_only':
            if (_HASH_ONLY.search(answer['request']) or reference(answer['request']) != table['requested']
                    or not matches(table['name'], table['requested'])):
                return None
            duplicate = None
            for selection, attempt in reversed(attempted):
                if (attempt.get('previous_answer_id') != answer['id'] or attempt.get('previous_request') != answer['request']
                        or any(attempt.get(k) != table[k] for k in ('goal_id', 'name', 'delivery_step_id', 'sha256'))):
                    return None
                if attempt.get('row_status') == 'duplicate' and attempt.get('duplicate_row') not in _choice_names(selection):
                    return None
                if attempt.get('row_status') == 'attribute_not_unique' and attempt.get('duplicate_row') != duplicate:
                    return None
                duplicate = attempt.get('duplicate_row')
            return answer, table, latest, latest_table
        if table.get('status') != 'select_row' or len(attempted) >= 4:
            return None
        attempted.append((answer['request'], table))
        source = _latest_completed_answer(db, sid, answer['user_id'])
        if not source or source[0]['id'] != table.get('responding_to'):
            return None


def _pinned_file(db, store, sid, proof):
    step = db.execute('SELECT MAX(id) FROM autonomous_steps WHERE goal_id=?', (proof['goal_id'],)).fetchone()[0]
    if step == proof['delivery_step_id']:
        receipt, body = artifacts.read_delivery(store, db, sid, proof['goal_id'], proof['name'])
        if body is not None and receipt['sha256'] == proof.get('sha256'):
            return receipt, parse_csv(body.removeprefix('\ufeff'))


def _attribute_selection(question, header, rows, item):
    """Match a complete field assignment within the already named duplicate group."""
    text = question.strip().removesuffix('。').strip()
    found = []
    named_field = False
    for i, key in enumerate(header[1:], 1):
        label = re.escape(key)
        assignment = re.fullmatch(rf'(?:我要|我選|請選|選擇)?\s*(?:{label}|「{label}」)\s*(?:是|為|[：:=])\s*'
                                  r'((?:「[^「」\n]{1,120}」|[\w .()（）/%+-]{1,120})(?:的「[^「」\n]{1,120}」|的[\w .()（）/%+-]{1,120})?)', text)
        if not assignment:
            continue
        named_field = True
        literal = assignment[1].strip()
        values = {literal}
        for suffix in ('的' + item, '的「' + item + '」'):
            if literal.endswith(suffix):
                values.add(literal.removesuffix(suffix).strip())
        values.update(v[1:-1] for v in tuple(values) if v.startswith('「') and v.endswith('」'))
        for row in rows:
            if row[0] == item and row[i] and artifacts.bounded_scalar(row[i]) and row[i] in values:
                found.append((row, key, row[i]))
    if len(found) == 1:
        row, key, value = found[0]
        return row, {'row': item, 'field': key, 'value': value}
    if named_field:
        return None, None


def row_choice(db, store, sid, question, before):
    names = _choice_names(question)
    assignment = len(question) <= 360 and '\n' not in question and re.search(r'是|為|[：:=]', question)
    if not (names or assignment) or not (source := _pending(db, sid, before)):
        return None
    answer, prior, latest, latest_table = source
    explicit = bool(re.search(r'[那這]一?列[。\s]*$', question))
    duplicate = latest_table.get('duplicate_row') if assignment else None
    if not explicit and not duplicate and not re.search(r'哪一?列|(?:哪|請|提供|指定|告訴|確認).{0,40}(?:品項|列名|首欄|第一欄|材料|名稱)',
                                      latest['content']):
        return None
    result = {k: prior[k] for k in ('requested', 'goal_id', 'delivery_step_id', 'name')}
    result.update(previous_answer_id=answer['id'], previous_request=answer['request'], responding_to=latest['id'])
    pinned = _pinned_file(db, store, sid, prior)
    if not pinned:
        named_group = duplicate and question.strip().rstrip('。').endswith(('的' + duplicate, '的「' + duplicate + '」'))
        return {**result, 'status': 'original_unverified'} if explicit or named_group else None
    receipt, (headers, rows) = pinned
    if duplicate and (selection := _attribute_selection(question, headers, rows, duplicate)):
        row, selector = selection
        if selector is None:
            return {**result, **receipt, 'status': 'select_row', 'row_status': 'attribute_not_unique',
                    'duplicate_row': duplicate}
        fields = _project_row(answer['request'], headers, row)
        if fields:
            fields[selector['field']] = selector['value']
            return {**result, **receipt, 'fields': fields, 'selected_by': selector, 'status': 'verified'}
    selected = [row for row in rows if row[0] in names]
    if len(selected) != 1:
        if explicit or selected:
            reason = 'not_found'
            if selected:
                reason = 'duplicate' if len({r[0] for r in selected}) == 1 else 'ambiguous'
            if reason == 'duplicate':
                result['duplicate_row'] = selected[0][0]
            return {**result, **receipt, 'status': 'select_row', 'row_status': reason}
        return None
    fields = _project_row(answer['request'], headers, selected[0])
    if fields:
        return {**result, **receipt, 'fields': fields, 'status': 'verified'}


def lookup(db, store, sid, question, label):
    step = db.execute("""SELECT g.id,s.id,s.action_json FROM autonomous_goals g
        JOIN autonomous_steps s ON s.goal_id=g.id WHERE g.session_id=? AND
        CASE WHEN json_valid(s.action_json) THEN json_extract(s.action_json,'$.tool') END='deliver'
        ORDER BY s.id DESC LIMIT 1""", (sid,)).fetchone()
    if step is None:
        return {'requested': label, 'status': 'no_delivery'}
    gid, seq, raw = step
    result = {'requested': label, 'goal_id': gid, 'delivery_step_id': seq}
    try:
        names = artifacts.validate_names(strict_json(raw)['args']['filenames'])
    except (ValueError, TypeError, KeyError):
        return {**result, 'status': 'unverified'}
    candidates = [n for n in names if matches(n, label)]
    if len(candidates) != 1:
        return {**result, 'status': 'select_file' if candidates else 'not_in_latest', 'candidates': candidates}
    name, = candidates
    receipt, body = artifacts.read_delivery(store, db, sid, gid, name)
    if body is None:
        return {**result, 'name': name, **receipt}
    header, rows = parse_csv(body.removeprefix('\ufeff'))
    if any(delivery_followup._TRANSFER.fullmatch(k) or delivery_followup._AFTER.fullmatch(k) for k in header):
        return None
    if not _HASH_ONLY.search(question):
        group = issued_rows.project(question, header, rows)
        if group is not None:
            if not group:
                return {**result, **receipt, 'status': 'scope_unconfirmed', 'fields': {}}
            return {**result, **receipt, 'status': 'verified', 'group': group}
    fields = _fields(question, header, rows)
    return {**result, **receipt, 'fields': fields, 'status': 'verified' if fields else 'file_only'}


def _amended(answer, prior, edit, disk):
    result = {k: prior[k] for k in ('requested', 'goal_id', 'delivery_step_id', 'name')}
    result.update(previous_answer_id=answer['id'], table_request=prior.get('table_request', answer['request']),
                  cell_updates=[*prior.get('cell_updates', []), edit])
    if disk is None:
        return {**result, 'status': 'original_unverified'}
    return {**result, 'status': 'verified', 'group': prior['group'], 'sha256': prior['sha256'], 'disk': disk}


def _update_source(db, sid, before, question):
    from .autonomy_status import _latest_completed_answer
    source = _latest_completed_answer(db, sid, before)
    if source:
        answer, context = source
        prior = context.get('autonomous_goals', {}).get(CHAT, {})
        if (prior.get('group') and prior['status'] == 'verified' and not context.get('image_inputs')
                and len(prior.get('cell_updates', [])) < goal_conversation.MAX_MESSAGES // 2 - 1):
            if edit := issued_rows.correction(question, prior['group']):
                return answer, prior, edit


def update_rows(db, store, sid, question, before):
    if not question.lstrip().startswith(('更正', '更新')):
        return None
    if source := _update_source(db, sid, before, question):
        answer, prior, edit = source
        disk = None
        if pinned := _pinned_file(db, store, sid, prior):
            receipt, (header, rows) = pinned
            if issued_rows.project(prior.get('table_request', answer['request']), header, rows) == prior['group']:
                disk = receipt['disk']
        return _amended(answer, prior, edit, disk)


def _origin(db, sid, objective, messages, creating=False):
    label = reference(objective)
    if not label or len(messages) < 2:
        return None
    user, reply = messages[-2:]
    context = goal_delivery_handoff._paired(db, sid, user, reply, None if creating else reply['message_id'] + 1)
    if not context or context.get('image_inputs'):
        return None
    proof = context.get('autonomous_goals', {}).get(CHAT, {})
    if 'cell_updates' in proof:
        current, request, before = proof, user['content'], user['message_id']
        while 'cell_updates' in current:
            source = _update_source(db, sid, before, request)
            if not source or _amended(*source, current.get('disk')) != current:
                return None
            answer, current, _ = source
            request, before = answer['request'], answer['user_id']
    elif 'previous_answer_id' in proof:
        source = _pending(db, sid, user['message_id'])
        if not source:
            return None
        answer, prior, latest, latest_table = source
        if (latest['id'] != proof.get('responding_to') or answer['id'] != proof['previous_answer_id']
                or answer['request'] != proof.get('previous_request')
                or any(prior.get(k) != proof.get(k) for k in ('goal_id', 'delivery_step_id', 'name', 'requested'))
                or (proof.get('sha256') and prior['sha256'] != proof['sha256'])):
            return None
        if proof.get('selected_by') and latest_table.get('duplicate_row') != proof['selected_by']['row']:
            return None
    if proof.get('status') in ('verified', 'file_only', 'scope_unconfirmed', 'original_unverified') and matches(proof['name'], label):
        return {**proof, 'user_report': user['content']}, {
            'answer_id': reply['message_id'], 'sha256': goal_conversation.digest(proof)}


def capture(db, sid, objective, messages):
    if result := _origin(db, sid, objective, messages, creating=True):
        return result[1]


def original(db, sid, objective, messages, ref):
    result = _origin(db, sid, objective, messages)
    if not result or ref != result[1]:
        raise ValueError('表格交接與原回答不符。')
    return result[0]


def sources(proof):
    return [proof]


def _project(proof, disk):
    if disk not in (None, 'matches', 'changed', 'missing', 'unverified'):
        raise ValueError('表格副本狀態無法核對。')
    value = {k: proof[k] for k in ('goal_id', 'delivery_step_id', 'name', 'user_report')}
    if 'cell_updates' in proof:
        value.update(table_request=proof['table_request'], cell_updates=proof['cell_updates'])
    elif 'previous_answer_id' in proof:
        value.update(previous_answer_id=proof['previous_answer_id'], previous_request=proof['previous_request'])
    if disk is None:
        return {**value, 'status': 'original_unverified'}
    if selector := proof.get('selected_by'):
        value['selected_by'] = selector
    if proof.get('status') not in ('verified', 'file_only', 'scope_unconfirmed'):
        raise ValueError('查表回答未能核對原表，無法重現此核對紀錄。')
    data = 'group' if 'group' in proof else 'fields'
    return {**value, 'status': proof['status'], 'disk': disk, 'sha256': proof['sha256'], data: proof[data]}


def evidence(store, sid, proof):
    with store.connect() as db:
        db.execute('BEGIN')
        if pinned := _pinned_file(db, store, sid, proof):
            receipt, (headers, rows) = pinned
            if 'group' in proof or proof['status'] == 'scope_unconfirmed':
                group = issued_rows.project(proof.get('table_request', proof['user_report']), headers, rows)
                return _project(proof, receipt['disk'] if group == proof.get('group', {}) else None)
            if selector := proof.get('selected_by'):
                selection = _attribute_selection(proof['user_report'], headers, rows, selector['row'])
                if not selection or selection[1] != selector:
                    return _project(proof, None)
                fields = _project_row(proof['previous_request'], headers, selection[0])
                fields[selector['field']] = selector['value']
            elif 'previous_answer_id' in proof:
                names = _choice_names(proof['user_report'])
                selected = [row for row in rows if row[0] in names]
                fields = _project_row(proof['previous_request'], headers, selected[0]) if len(selected) == 1 else {}
            else:
                fields = _fields(proof['user_report'], headers, rows)
            if fields == proof['fields']:
                return _project(proof, receipt['disk'])
    return _project(proof, None)


def stamp(current):
    return {'disk': current.get('disk'), 'sha256': goal_conversation.digest(current)}


def replay(proof, mark):
    if not isinstance(mark, dict):
        raise ValueError('表格交接缺少核對紀錄。')
    return _project(proof, mark.get('disk'))


def _check_output(objective, args, current):
    stem = re.escape(Path(current['name']).stem)
    label = re.compile(rf'(?:原(?:始)?(?:表格?|{stem}(?:表)?)|{stem}(?:表)?)(?:的)?[ _]*(?:指紋|SHA[- ]?256)', re.I)
    required = set()
    columns = re.search(r'欄位(?:為|依序為)\s*((?:「[^」\n]{1,80}」[、，,\s]*)+)(?=[。；;\n]|$)', objective)
    if (columns and args['filename'].casefold() in objective.casefold()
            and not re.search(r'不要|不含|排除|省略|取消|移除', objective)):
        required = {k for k in re.findall(r'「([^」]+)」', columns[1]) if label.fullmatch(k)}
    suffix = Path(args['filename']).suffix.lower()
    if suffix == '.csv':
        header, rows = parse_csv(args['content'].removeprefix('\ufeff'))
        cells = ((key, row[i]) for i, key in enumerate(header) if label.fullmatch(key) for row in rows)
    elif suffix == '.json':
        obj = strict_json(args['content'])
        def fingerprint_cells():
            pending = [obj]
            while pending:
                record = pending.pop()
                if isinstance(record, list):
                    pending.extend(record)
                elif isinstance(record, dict):
                    for key, value in record.items():
                        if label.fullmatch(key):
                            yield key, value
                        elif isinstance(value, (list, dict)):
                            pending.append(value)
        cells = fingerprint_cells()
    else:
        return
    digest = current.get('sha256')
    for key, v in cells:
        required.discard(key)
        if (v != digest if digest else re.search('[0-9a-fA-F]{64}', str(v))):
            raise ValueError('原表指紋欄須填已核對的完整 SHA-256；來源缺失時填待確認。')
    if required:
        raise ValueError('交付檔缺少指定的原表指紋欄：' + '、'.join(sorted(required)))


def check_action(objective, action, steps, current):
    return goal_delivery_handoff.check_file_action(objective, action, steps, current, _check_output, MARK, stamp(current))


def validate_steps(db, gid, objective, proof):
    goal_delivery_handoff.validate_file_steps(db, gid, objective, proof, MARK, replay, stamp, check_action)


def describe(proof):
    lines = [proof.get('name', proof['requested'])]
    if 'delivery_step_id' in proof:
        lines.append(f"工作 {proof['goal_id']}　交付步驟 #{proof['delivery_step_id']}")
    if 'cell_updates' in proof:
        lines.append('首問　' + proof['table_request'])
        lines.extend(f"使用者更正　{edit['row']}　{edit['field']}：{edit['value']}" for edit in proof['cell_updates'])
    elif 'previous_answer_id' in proof:
        lines.append(f"接續查表回答 #{proof['previous_answer_id']}　首問：{proof['previous_request']}")
    if selector := proof.get('selected_by'):
        lines.append(f"同名列核對　{selector['row']}　{selector['field']}：{selector['value']}")
    if 'sha256' in proof:
        lines += ['SHA-256　' + proof['sha256'], {'matches': '磁碟副本相符', 'missing': '磁碟副本缺失',
                  'changed': '磁碟副本已變動'}.get(proof['disk'], '磁碟副本未核對')]
    lines.extend(f'{k}　{v}' for k, v in proof.get('fields', {}).items())
    if group := proof.get('group'):
        for row in group['rows']:
            lines.append(f"{group['row_key']}　{row['name']}")
            if row['match'] == 'unique':
                lines.extend(f"　{k}　{row['values'].get(k) or '待確認'}" for k in group['columns'])
            else:
                lines.append('　原表有同名列' if row['match'] == 'duplicate' else '　原表找不到此列')
    if proof['status'] != 'verified':
        lines.append({'file_only': '已核對檔案。若需欄值，請指定首欄的列名和要查的欄位。',
                      'scope_unconfirmed': '已核對原表。請分別列出要查的列名與欄名，名稱內含連接詞時可用「」括起。',
                      'select_row': ('首欄有同名列，此名稱無法唯一定位。' if proof.get('row_status') == 'duplicate'
                                     else '請提供能唯一辨認該列的完整首欄名稱。'),
                      'select_file': '請指定完整檔名。', 'not_in_latest': '最近一次交付沒有這份檔案。',
                      'no_delivery': '此對話尚無交付檔案。'}.get(proof['status'], '無法核對原表。'))
    return '\n'.join(lines + proof.get('candidates', []))
