"""Read one person's explicitly recorded assistant setting from the current chat."""
import re

from . import goal_guidance_sources, local_answer_receipts


MODE = 'local_named_setting_read'
FIELD = 'named_setting_read'
_MAX_MESSAGES = 128
_NAME = r'[\u3400-\u9fff]{1,5}(?:先生|小姐|同學|老師|女士)'
_FIELDS = r'回覆語氣|說話風格|聊天口吻|對話風格|語氣|訓練起步方案|訓練起點'
_MISSING = '缺資料只回「未提供」'
_ASK = re.compile(
    rf'(?:請)?逐字查閱(?P<owner>{_NAME})的助理(?P<field>{_FIELDS})'
    rf'(?:[。；，]{_MISSING})?[。！]?'
)
_CARD = re.compile(
    rf'(?P<owner>{_NAME})預設的(?P<field>回覆語氣|說話風格|聊天口吻|對話風格)，'
    r'依(?:他|她)那張設定卡怎麼寫[？?]只貼(?:說話方式|設定原文)[。！]?'
)
_RECORD = re.compile(
    rf'(?P<prefix>先記|記錄|正式紀錄|更正[：:，]?)?(?P<owner>{_NAME})的(?:助理)?'
    rf'(?:預設|平常)?(?P<field>{_FIELDS})(?:設定)?'
    r'(?P<verb>是|為|設定為|選定為|改為|改成|換成)[：:]?「(?P<value>[^「」\r\n]{1,100})」'
)
_WITHDRAW = re.compile(
    rf'(?:請)?撤回(?P<owner>{_NAME})的(?:助理)?(?:預設)?(?P<field>{_FIELDS})(?:設定)?'
)
_OWNERSHIP_NOTE = re.compile(r'那是(?:他|她)的助理')


def _field(label):
    return '訓練起步方案' if label.startswith('訓練') else '回覆語氣'


def _request(question):
    if not isinstance(question, str) or not 0 < len(question) <= 100:
        return None
    return _ASK.fullmatch(question) or _CARD.fullmatch(question)


def lookup_matches(question):
    return _request(question) is not None


def matches(question):
    return lookup_matches(question) or _update(question) is not None


def _claims(text):
    clauses = goal_guidance_sources.standalone_clauses(text)
    found = []
    for offset, clause, is_question in clauses:
        if found and not is_question and _OWNERSHIP_NOTE.fullmatch(clause):
            continue
        record = _RECORD.fullmatch(clause)
        withdrawal = _WITHDRAW.fullmatch(clause)
        match = record or withdrawal
        if is_question or not match:
            # An unrecognized clause could qualify a quoted or proposed setting.
            return []
        if withdrawal:
            action, value = 'withdraw', None
        else:
            value = record['value']
            if value != value.strip() or not value.isprintable():
                return []
            updated = (record['prefix'] or '').startswith('更正') or record['verb'] in ('改為', '改成', '換成')
            action = 'change' if updated else 'record'
        found.append((match['owner'], _field(match['field']), offset, action, value))
    return found


def _update(question):
    if not isinstance(question, str) or not 1 <= len(question) <= 160:
        return None
    clause = question.removesuffix('。')
    record = _RECORD.fullmatch(clause)
    if not (_WITHDRAW.fullmatch(clause) or
            (record and (record['prefix'] or record['verb'] in ('改為', '改成', '換成')))):
        return None
    claims = _claims(question)
    if len(claims) != 1:
        return None
    owner, field, _, action, value = claims[0]
    return {'owner': owner, 'field': field, 'action': action, 'value': value}


def capture(db, sid, question, *, before):
    request = _request(question)
    if request is None:
        if update := _update(question):
            return {'request': question, 'update': update}
        raise ValueError('具名助理設定需使用單一明確的記錄、更正、撤回或查閱。')
    owner, field = request['owner'], _field(request['field'])
    messages = db.execute('''SELECT id,content FROM messages
                             WHERE session_id=? AND role='user' AND id<? AND instr(content,?)>0
                             ORDER BY id DESC LIMIT ?''', (sid, before, owner, _MAX_MESSAGES + 1)).fetchall()
    sources = None
    if len(messages) <= _MAX_MESSAGES:
        sources = [
            {'id': mid, 'offset': offset, 'action': action, 'value': value}
            for mid, text in reversed(messages)
            for who, record_field, offset, action, value in _claims(text)
            if (who, record_field) == (owner, field)
        ]
    return {'request': question, 'sources': sources}


def confirmed_value(plan):
    if not isinstance(plan, dict) or set(plan) != {'request', 'sources'} or not (request := _request(plan['request'])):
        raise ValueError('具名助理設定的查閱紀錄不符。')
    owner, field = request['owner'], _field(request['field'])
    sources = plan['sources']
    applied = set()
    order = (0, -1)
    if sources is None:
        state = 'overflow'
    elif isinstance(sources, list):
        for claim in sources:
            if (not isinstance(claim, dict) or set(claim) != {'id', 'offset', 'action', 'value'}
                    or type(claim['id']) is not int or claim['id'] < 1
                    or type(claim['offset']) is not int or claim['offset'] < 0
                    or (claim['id'], claim['offset']) <= order
                    or claim['action'] not in ('record', 'change', 'withdraw')):
                raise ValueError('具名助理設定的原始訊息不符。')
            order = (claim['id'], claim['offset'])
            action, value = claim['action'], claim['value']
            if action in ('change', 'withdraw'):
                applied.clear()
            if action == 'withdraw':
                if value is not None:
                    raise ValueError('撤回的具名設定含有欄位值。')
            elif (not isinstance(value, str) or not 1 <= len(value) <= 100 or value != value.strip()
                  or not value.isprintable() or '「' in value or '」' in value):
                raise ValueError('具名助理設定的欄位值不符。')
            else:
                applied.add(value)
        state = 'ambiguous' if len(applied) > 1 else 'found' if applied else 'missing'
    else:
        raise ValueError('具名助理設定的來源清單不符。')
    return owner, field, state, next(iter(applied)) if state == 'found' else None


def evaluate(plan):
    if isinstance(plan, dict) and set(plan) == {'request', 'update'}:
        update = _update(plan['request'])
        if update is None or update != plan['update']:
            raise ValueError('具名助理設定的更新內容與原話不符。')
        owner, field, action, value = (update[key] for key in ('owner', 'field', 'action', 'value'))
        if action == 'withdraw':
            output = f'已記下這段對話中{owner}的{field}撤回。'
        elif action == 'change':
            output = f'已將這段對話中{owner}的{field}改為「{value}」。'
        else:
            output = f'已在這段對話記錄{owner}的{field}「{value}」。'
        return output, {'plan': plan, 'output': output}
    owner, field, state, value = confirmed_value(plan)
    if state == 'found':
        output = value
    elif state == 'overflow':
        output = f'{owner}的相關訊息太多，請重新提供要採用的{field}原文。'
    elif state == 'ambiguous':
        output = f'{owner}有多筆不同的{field}，請確認要採用哪一項。'
    else:
        output = '未提供' if _MISSING in plan['request'] else f'這段對話沒有可核對的{owner}{field}原文。'
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('具名助理設定的回覆紀錄不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or question != expected['plan']['request']:
        raise ValueError('回覆與當時核對的具名設定不符。')
    return receipt


def validate_origin(db, sid, before, plan):
    if capture(db, sid, plan['request'], before=before) != plan:
        raise ValueError('具名助理設定的原文或對話來源已變更。')


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate, validate_origin=validate_origin)
