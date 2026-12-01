"""Carry an explicitly requested, already identified sheet into a new goal."""
import hashlib
import re

from . import artifacts, delivery_followup, goal_conversation, goal_delivery_handoff
from .acceptance import strict_json
from .context import _instruction_text
from .tasks import parse_csv

KEY = 'issued_transfer_reference'
MARK = 'issued_transfer_check'
PAYLOAD = 'verified_issued_transfer'
GUIDANCE = ('verified_issued_transfer 已按原工作編號和交付版本重新核對。sheet 是原單，'
            'disk 是本步副本狀態：matches 相符、changed 已變更、missing 缺失、unverified 未能查驗。'
            'sheet.sha256 是原始交付單的指紋。input_comparison 是兩份點收表，各有自己的指紋。'
            'planned_fields 是計畫。user_report 是查單時原話，later_user_reports 是其後同一路線的使用者原話，'
            '由舊至新套用明確回報和更正。'
            '區分累計、新增、撤回和假設。缺少收據或回報時保留未知，其餘可核對的欄位仍可交付。')
_SHEET = r'(?:(?:同一張|這張|該|(?:剛才|剛剛)(?:查過|核對|交付)?的?(?:那張)?)(?:調撥單|轉運清單|轉運單|移動單|單據|單)|原單)'
_USE = re.compile(r'(?:依|照|用|根據|按|把|將|查|核對|帶入|接續)[^。！？!?；;\n]{0,80}?' + _SHEET
                  + r'|^\s*' + _SHEET + r'[^。！？!?；;\n]{0,60}(?:整理|交班|交接|製作|交付)')
_EXCLUDE = re.compile(r'(?:(?:不要|不用|不必|無須|別)(?:再)?(?:沿用|使用|用|依據|參考|查|核對|帶入|接續)|撤回|取消)'
                      r'[^。！？!?；;，,\n]{0,32}(?:原單|移動單|調撥單|轉運單|轉運清單|單據|這張單|同一張單|該單)')


def _route_report(text, plan):
    """An unqualified correction must name the same two endpoints and a definite movement."""
    origins = [v for k, v in plan.items() if k.startswith(('調出', '轉出')) and v]
    destinations = [v for k, v in plan.items() if k.startswith(('調入', '轉入')) and v]
    if len(origins) != 1 or len(destinations) != 1 or origins == destinations:
        return False
    route = r'(?:從|由)' + re.escape(origins[0]) + r'(?:到|至|往)' + re.escape(destinations[0])
    number = r'(?:\d{1,6}|[零一二兩三四五六七八九十百千]{1,8})'
    return bool(re.fullmatch(
        r'\s*(?:(?:再)?更正(?:一下)?|補充(?:一下)?|更新(?:一下)?)?[，,：:\s]*'
        r'(?:(?:現場|倉管|值班人員)(?:已)?(?:確認|回報)[，,：:\s]*)?' + route +
        r'(?:已經|已|又|再|累計|總共|實際|只|另外|一共)*(?:搬|移交|轉移|移動)(?:了|完)?\s*' + number +
        r'\s*(?:箱|件|把|份|個|台|組|本|套)(?:[，,]\s*(?:期間)?(?:沒有|無)其他(?:進出|變動|異動))?[。.!！\s]*', text))


def _unique_route(db, sid, proof):
    # The issued file may have several items taking the same route. An update
    # naming only the endpoints cannot choose between those rows. Replay the
    # original write so later changes to the disk copy do not change this binding.
    plan = proof['planned_fields']
    route = {k: v for k, v in plan.items() if k.startswith(('調出', '轉出', '調入', '轉入'))}
    for raw, in db.execute('''SELECT s.action_json FROM autonomous_steps s JOIN autonomous_goals g ON g.id=s.goal_id
            WHERE g.session_id=? AND g.id=? AND s.id<? ORDER BY s.sequence DESC''',
            (sid, proof['goal_id'], proof['delivery_step_id'])):
        action = strict_json(raw)
        args = action.get('args', {})
        if action.get('tool') != 'write_artifact' or args.get('filename', '').casefold() != proof['name'].casefold():
            continue
        body = args['content']
        if hashlib.sha256(body.encode('utf-8')).hexdigest() != proof['sha256']:
            return False
        header, rows = parse_csv(body.removeprefix('\ufeff'))
        if not route.keys() <= set(header):
            return False
        positions = [(header.index(k), v) for k, v in route.items()]
        return sum(all(row[i] == value for i, value in positions) for row in rows) == 1
    return False


def _origin(db, sid, objective, messages, *, creating=False):
    instruction = _instruction_text(objective, mask_unclosed=True)
    if len(messages) < 2 or not _USE.search(instruction) or _EXCLUDE.search(instruction):
        return None
    before = None if creating else messages[-1]['message_id'] + 1
    later = []
    for index in range(len(messages) - 2, -1, -2):
        user, reply = messages[index:index + 2]
        context = goal_delivery_handoff._paired(db, sid, user, reply, before)
        if not context or context.get('image_inputs'):
            return None
        proof = context.get('autonomous_goals', {}).get(delivery_followup.KEY)
        if proof:
            if proof.get('status') != 'verified':
                return None
            original = {**proof, 'user_report': user['content']}
            reference = {'answer_id': reply['message_id'], 'sha256': goal_conversation.digest(proof)}
            if later:
                if (not all(_route_report(u['content'], proof['planned_fields']) for u, _ in later)
                        or not _unique_route(db, sid, proof)):
                    return None
                original['later_user_reports'] = [u['content'] for u, _ in reversed(later)]
                reference['report_edits'] = [{'user_id': u['message_id'], 'answer_id': a['message_id']}
                                             for u, a in reversed(later)]
            return original, reference
        if (not re.search(r'回報|更正|補充', instruction) or len(user['content']) > 200
                or not re.search(r'搬|移交|轉移|移動', user['content'])
                or db.execute('SELECT 1 FROM messages WHERE session_id=? AND id>? AND id<? LIMIT 1',
                              (sid, user['message_id'], reply['message_id'])).fetchone()):
            return None
        later.append((user, reply))
        before = user['message_id']


def capture(db, sid, objective, messages):
    if result := _origin(db, sid, objective, messages, creating=True):
        return result[1]


def original(db, sid, objective, messages, reference):
    result = _origin(db, sid, objective, messages)
    if not result or result[1] != reference:
        raise ValueError('原單交接與選取的對話或回答不符。')
    return result[0]


def sources(proof):
    return [proof, *proof.get('input_comparison', {}).get('files', [])]


def _project(proof, disk, disks):
    if disk not in (None, 'matches', 'missing', 'changed', 'unverified'):
        raise ValueError('原單副本核對狀態不符。')
    sheet = {k: proof[k] for k in ('goal_id', 'delivery_step_id', 'name')}
    sheet['status'] = 'original_unverified' if disk is None else 'verified'
    if disk is not None:
        sheet.update(sha256=proof['sha256'], disk=disk, planned_fields=proof['planned_fields'])
    result = {'sheet': sheet, 'user_report': proof['user_report']}
    if before := proof.get('previous_user_report'):
        result['previous_user_report'] = before
    if later := proof.get('later_user_reports'):
        result['later_user_reports'] = later
    if inputs := proof.get('input_comparison'):
        result['input_comparison'] = goal_delivery_handoff._project(inputs, disks)
    elif disks:
        raise ValueError('原單缺少對應的點收依據。')
    return result


def evidence(store, sid, proof):
    with store.connect() as db:
        db.execute('BEGIN')
        gid = proof['goal_id']
        step = db.execute('''SELECT s.id FROM autonomous_steps s JOIN autonomous_goals g ON g.id=s.goal_id
            WHERE g.session_id=? AND g.id=? ORDER BY s.sequence DESC LIMIT 1''', (sid, gid)).fetchone()
        disk = None
        if step and step[0] == proof['delivery_step_id']:
            receipt, body = artifacts.read_delivery(store, db, sid, gid, proof['name'])
            if body is not None and receipt['sha256'] == proof['sha256']:
                header, rows = parse_csv(body.removeprefix('\ufeff'))
                plan = proof['planned_fields']
                if sum(delivery_followup.planned_fields(header, row) == plan for row in rows) == 1:
                    disk = receipt['disk']
        disks = []
        if inputs := proof.get('input_comparison'):
            disks = goal_delivery_handoff.input_disks(db, store, sid, inputs, projected=True)
        return _project(proof, disk, disks)


def stamp(current):
    files = current.get('input_comparison', {}).get('files', [])
    return {'disk': current['sheet'].get('disk'), 'disks': [f.get('disk') for f in files],
            'sha256': goal_conversation.digest(current)}


def replay(proof, mark):
    if not isinstance(mark, dict) or not isinstance(mark.get('disks'), list):
        raise ValueError('原單交接缺少核對紀錄。')
    return _project(proof, mark.get('disk'), mark['disks'])


def check_csv(objective, args, current):
    if not args['filename'].lower().endswith('.csv'):
        return
    headers, rows = parse_csv(args['content'].removeprefix('\ufeff'))
    if len(rows) > 1:
        plan = current['sheet'].get('planned_fields', {})
        items = {v for k, v in plan.items() if k in delivery_followup._ITEM and v}
        if source_item := current.get('input_comparison', {}).get('row'):
            items.add(source_item)
        rows = [row for row in rows if items.intersection(row)]
    for i, header in enumerate(headers):
        if re.fullmatch(r'(?:原單|原單據|調撥單|移動單|轉運單)[\s_（(]*(?:SHA[- ]?256|指紋)[）)]?', header, re.I):
            digest = current['sheet'].get('sha256')
            if any((row[i] != digest if digest else re.search('[a-fA-F0-9]{64}', row[i])) for row in rows):
                raise ValueError('原單指紋欄需採用已核對的原始單據 SHA-256；無法核對時標示待確認。')


def check_action(objective, action, steps, current):
    return goal_delivery_handoff.check_file_action(objective, action, steps, current, check_csv, MARK, stamp(current))


def validate_steps(db, gid, objective, proof):
    goal_delivery_handoff.validate_file_steps(db, gid, objective, proof, MARK, replay, stamp, check_action)
