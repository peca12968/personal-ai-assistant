"""Look up the last issued transfer sheet without treating issuance as execution."""
import re
import unicodedata
from pathlib import Path

from . import artifacts
from .acceptance import strict_json
from .context import _instruction_text
from .tasks import parse_csv

KEY = 'issued_transfer'
_REFERENCE = re.compile(
    r'(?:剛才|剛剛|最近|上一)(?:所)?(?:交付|製作|產出)?的?(?:那一?)?[張份]?'
    r'(?:[「《](?P<filename>[\w .-]{1,60}\.csv)[」》]|(?P<label>調撥單|轉運清單|轉運單|移動單))', re.I)
_ITEM = {'品項', '品名', '物品', '貨品', '項目'}
_TRANSFER = re.compile(r'(?:(?:調出|調入|轉出|轉入)(?:館別|站別|場別|倉別|地點|館|站|場|庫|倉)?|'
                       r'(?:調撥|移動|搬動|轉運|搬運)(?:數量|件數|把數|箱數|數)|最少趟數|剩餘差距)')
_AFTER = re.compile(r'.{1,40}?(?:調撥後|轉運後|搬運後|移動後|完成後)(?:數量|件數|箱數|把數|餘量)?')
_RELATIVE = re.compile(r'這張單|同一張單|該單')


def planned_fields(header, row):
    return {key: value for key, value in zip(header, row)
            if (key in _ITEM or _TRANSFER.fullmatch(key) or _AFTER.fullmatch(key))
            and artifacts.bounded_scalar(value)}


def lookup(db, store, sid, question, before):
    if len(question) > 1500 or not (_RELATIVE.search(question) or _REFERENCE.search(question)):
        return None
    visible = _instruction_text(question, mask_unclosed=True)
    if not re.search(r'請查|幫我查|查看|回報|核對|多少|幾[把箱件趟]|SHA[- ]?256', visible, re.I):
        return None
    # The reference prefix must be outside a quotation, while the filename
    # itself can be quoted. Keep its original spelling for file resolution.
    refs = set()
    for match in _REFERENCE.finditer(question):
        start = len(unicodedata.normalize('NFKC', question[:match.start()]))
        if visible.startswith(match[0][:2], start):
            refs.add((match['filename'], match['label']))
    if len(refs) > 1:
        return None
    prior = None
    query = '''SELECT g.id,s.id,s.action_json FROM autonomous_goals g
               JOIN autonomous_steps s ON s.goal_id=g.id WHERE g.session_id=? '''
    if refs:
        filename, label = refs.pop()
        result = {'requested': filename or label}
        # Step IDs give issuance order across goals, even if the most recently
        # issued sheet belongs to an older goal.
        row = db.execute(query + """AND CASE WHEN json_valid(s.action_json)
            THEN json_extract(s.action_json,'$.tool') END='deliver' ORDER BY s.id DESC LIMIT 1""", (sid,)).fetchone()
    elif _RELATIVE.search(visible):
        from .autonomy_status import _latest_completed_answer
        source = _latest_completed_answer(db, sid, before)
        if not source:
            return None
        answer, context = source
        prior = context.get('autonomous_goals', {}).get(KEY)
        if not isinstance(prior, dict) or prior.get('status') != 'verified':
            return None
        filename, label = prior['name'], None
        result = {'requested': filename, 'previous_answer_id': answer['id']}
        row = db.execute(query + 'AND g.id=? ORDER BY s.sequence DESC LIMIT 1',
                         (sid, prior['goal_id'])).fetchone()
        if row is None or row[1] != prior['delivery_step_id']:
            return {**result, 'status': 'original_unverified'}
    else:
        return None
    if row is None:
        return {**result, 'status': 'no_delivery'}
    gid, step, action = row
    result.update(goal_id=gid, delivery_step_id=step)
    try:
        saved = strict_json(action)
        if saved['tool'] != 'deliver':
            return {**result, 'status': 'unverified'}
        names = artifacts.validate_names(saved['args']['filenames'])
    except (KeyError, ValueError, TypeError):
        return {**result, 'status': 'unverified'}
    if filename:
        matches = [n for n in names if n.casefold() == filename.casefold()]
    else:
        stems = {label, label.removesuffix('清單') if label.endswith('清單') else label.removesuffix('單')}
        matches = [n for n in names if n.lower().endswith('.csv') and Path(n).stem in stems]
    if len(matches) != 1:
        return {**result, 'status': 'select_file' if matches else 'not_in_latest', 'candidates': matches}
    receipt, body = artifacts.read_delivery(store, db, sid, gid, matches[0])
    if prior and receipt.get('sha256') != prior['sha256']:
        return {**result, 'status': 'original_unverified'}
    result.update({'name': matches[0], **receipt})
    if body is None:
        return result
    try:
        header, rows = parse_csv(body.removeprefix('\ufeff'))
    except ValueError:
        return {**result, 'status': 'unreadable_table'}
    item_cols = [i for i, key in enumerate(header) if key in _ITEM]
    if len(item_cols) == 1 and len(rows) > 1:
        item_col = item_cols[0]
        mentioned = [r for r in rows if r[item_col] and r[item_col] in question]
        if not mentioned and prior and re.search(r'同一(?:個)?品項|同一種物品', visible):
            previous_item = prior['planned_fields'].get(header[item_col])
            mentioned = [r for r in rows if r[item_col] == previous_item]
        rows = mentioned
    if len(rows) != 1:
        return {**result, 'status': 'select_row'}
    cells = planned_fields(header, rows[0])
    if not any(_TRANSFER.fullmatch(k) or _AFTER.fullmatch(k) for k in cells):
        return {**result, 'status': 'no_transfer_fields'}
    result.update(status='verified', planned_fields=cells)
    if prior and prior['planned_fields'] == cells and len(answer['request']) <= 1500:
        result['previous_user_report'] = answer['request']
    from . import goal_conversation, goal_delivery_handoff
    try:
        conversation = goal_conversation.read(db, gid)
        if not conversation or not (ref := conversation.get(goal_delivery_handoff.KEY)):
            return result
        objective = db.execute('SELECT objective FROM autonomous_goals WHERE id=? AND session_id=?', (gid, sid)).fetchone()[0]
        original = goal_delivery_handoff.original(db, sid, objective, conversation['messages'], ref)
    except ValueError:
        # Damage to the input comparison does not invalidate the separate output receipt.
        return result
    if not item_cols or (len(item_cols) == 1 and rows[0][item_cols[0]] == original['row']):
        source = goal_delivery_handoff.evidence_in(db, store, sid, original)
        result['input_comparison'] = {k: source[k] for k in ('row', 'files', 'fields', 'status')}
    return result


def describe(value):
    lines = ['查詢的單據　' + value['requested']]
    if 'previous_answer_id' in value:
        lines.append(f"接續回答　#{value['previous_answer_id']}")
    if 'sha256' in value:
        lines.extend([value['name'], value['sha256'], {'matches': '磁碟副本相符', 'changed': '磁碟副本已變動',
                      'missing': '磁碟副本缺失'}.get(value['disk'], '磁碟副本未核對')])
    for k, v in value.get('planned_fields', {}).items():
        lines.append(f'{k}　{v}')
    if before := value.get('input_comparison'):
        from .delivery_comparison import describe as comparison_description
        lines.append('原工作使用的點收資料\n' + comparison_description(before))
    if value['status'] != 'verified':
        status = {'select_file': '請指定完整檔名。', 'select_row': '需要能唯一辨認品項的資料列。',
                  'no_delivery': '此對話尚無交付單據。', 'not_delivered': '這項工作目前沒有已完成的交付。',
                  'not_in_latest': '最近一次交付沒有這份單據。', 'no_transfer_fields': '單據沒有可辨認的調撥欄位。',
                  'original_unverified': '無法核對上次引用的原單。'}
        lines.append(status.get(value['status'], '無法核對指定資料。'))
        lines.extend(value.get('candidates', []))
    return '\n'.join(lines)
