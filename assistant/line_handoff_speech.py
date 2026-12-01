"""Recognize fully scoped conversational statements for a one-line handoff."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Statement:
    item: str
    field: str
    action: str
    value: str | None
    quote: str
    options: tuple[str, str] | None = None


_NAME = r'[\u3400-\u9fff]{2,32}'
_POSSESSIVE = re.compile(rf'(?P<owner>{_NAME}?)的(?P<body>.+)')
_WITHDRAW = re.compile(r'(?:我)?(?:先)?(?:撤回|取消)(?P<scope>.+)')
_NAMED_WITHDRAW = re.compile(rf'(?P<owner>{_NAME}?)(?:先)?(?:撤回|取消)(?P<field>.+)')
_UNADOPTED = re.compile(r'有人(?:說|提|建議|想|提議)[^，,；;]{1,64}[，,]\s*(?:這個)?(?:提案|提議)?'
                        r'(?:沒有採用|未採用|尚未核准|尚未同意|還沒定案)')
_STATEMENT = re.compile(r'(?:(?P<change>(?:現在)?(?:正式)?(?:改成|改為|換成|改到))|(?:原先)?(?:是在|是|在))'
                        r'[ \t]*(?P<value>.+)')
_RETENTION = frozenset(('照舊', '照原', '維持原值'))
_REAFFIRM = re.compile(r'[ \t]*(?P<value>.+?)[ \t]*(?:仍照用|還是照用|照用|繼續使用)')
_VALUE = re.compile(r'[A-Za-z0-9\u3400-\u9fff][A-Za-z0-9\u3400-\u9fff :：+-]{0,79}')
_AMBIGUOUS = re.compile(r'如果|假設|建議|提案|提議|可能|暫[定時]|預計|原本|尚[未待]|還沒|'
                        r'未[核定採確知]|沒有|核准|核定|確認|例如|報告[稱說]|其實|改[成為到]|換成|'
                        r'還[是要有]|以及|並[且改要]|或|仍[待需]|不[過用能是確]|待|先別|[但請說]|'
                        r'備選|候選|備案|草稿|初步|撤回|取消|暫用|僅供|備註|而非|等[候確]')
_UNSCOPED = re.compile(r'據[說傳]|有人|之前|剛才|上次|引述|先|請|因為|改為|當成|交給|如果|不要|我想')
_RELATIVE_OWNER = re.compile(r'(?:(?:我們|你們|他們|她們|它們|雙方|兩組|兩件)|'
                             r'(?:這|那|該|此|另一|同一|前一|後一|上一|下一)(?:個|件|組|台|項|批)(?:的東西)?)')
_OTHER_FIELD = re.compile(r'[\u3400-\u9fff]{2,20}?(?=(?:現在)?(?:正式)?(?:改成|改為|換成|改到)|'
                          r'是在|是|在|照舊|照原|維持原值)')
_SENTENCES = re.compile(r'[^。！？；\r\n]+[。！？；\r\n]?')
_CODE_LABELS = ('標籤', '徽記', '識別碼', '代碼', '編號', '代號')
_CODE = r'[A-Za-z][A-Za-z0-9]{0,9}-[A-Za-z0-9]{1,16}'
_CODE_LABEL = r'[\u3400-\u9fff]{0,26}?(?:' + '|'.join(_CODE_LABELS) + ')'
_USE_CODE = re.compile(rf'用(?:(?P<label>{_CODE_LABEL})[ \t]+)?[ \t]*(?P<value>{_CODE})')
_DELIVERY_FIELD = re.compile(r'(?:送件|交件|送達|收件)(?:臺|台|點|處|位置|地點|櫃檯|窗口)')
_PLACEMENT_FIELD = re.compile(r'(?:放置|擺放|停放)(?:臺|台|點|處|位置|地點)')
_DELIVER = re.compile(r'(?:送到|送往|送去|送)(?P<value>.+)')
_PLACE = re.compile(r'(?:放在|放到|放)(?P<value>.+)')
_PLACE_END = re.compile(r'(?:臺|台|櫃|桌|點|處|站|旁|座|門|窗|廊|室|區|間|架|場|口|亭|樓|櫃檯)$')
_DISJOINT_ITEM = re.compile(r'是(?:另外的活動|另一件物品|另一個品項|另一組設備)')
_BARE_DISTINCT = re.compile(rf'(?P<owner>{_NAME}?)(?P<body>{_DISJOINT_ITEM.pattern})')
_EXACT_NAME = re.compile(_NAME)
_SEPARATE = re.compile(r'兩(?:件|組|邊(?:貨箱)?)分開(?:準備|處理|安排)?')
_OTHER_PLACE = re.compile(r'(?:放在|放到|放|到|(?:這次)?改到)(?P<value>.+)')
_WITHDRAW_VALUE = re.compile(r'(?P<value>.+)已撤回')
_OTHER_NAME_BLOCK = re.compile(r'^(?:如果|若|假如|有人|另外|另一|這是|我猜|據說|代替)')
_RETURN_FIELD = re.compile(r'(?:歸還|還件)(?:臺|台|點|處|位置|地點|格)')
_PLACE_APPROVAL = re.compile(rf'(?P<value>.+?)(?:現在)?已正式核定給(?P<owner>{_NAME})'
                             rf'(?:[，,][ \t]*(?P<retain>{_NAME})不變)?[。.]?')
_APPROVAL_QUALIFIER = re.compile(r'^(?:若|如同|假如|要是|只要|等到|等待|希望|想等|以為|誤以為|據傳|據聞|聽到)')


def _value(text):
    text = text.strip()
    if text.startswith('「') and text.endswith('」'):
        text = text[1:-1]
    return text if _VALUE.fullmatch(text) and not _AMBIGUOUS.search(text) else None


def _field_action(text, field):
    text = text.removeprefix('現在')
    if not text.startswith(field):
        return None
    rest = text[len(field):].strip()
    if rest in _RETENTION:
        return 'retain', None
    if match := _STATEMENT.fullmatch(rest):
        if value := _value(match['value']):
            return ('replace' if match['change'] else 'register'), value
    if match := _REAFFIRM.fullmatch(rest):
        if value := _value(match['value']):
            return 'reaffirm', value
    return None


def _owner(text, target, known, fields):
    if text.startswith(target + '的'):
        return target, text[len(target) + 1:]
    match = _POSSESSIVE.fullmatch(text)
    if not match:
        return None
    owner, body = match['owner'], match['body']
    if target in owner or owner in target or _UNSCOPED.search(owner) or _RELATIVE_OWNER.fullmatch(owner):
        return None
    if owner in known or any(_field_action(body, field) for field in fields):
        return owner, body
    return None


def _place_value(text):
    value = _value(text)
    if value and _PLACE_END.search(value) and not re.search(r'的|(?:貨|物品|箱)到|同時', value):
        return value
    return None


def _short_action(text, fields):
    if match := _USE_CODE.fullmatch(text):
        label = match['label']
        if label is None:
            return None
        options = [field for field in fields if field.endswith(_CODE_LABELS) and field.endswith(label)]
        if len(options) == 1:
            return options[0], ('register', match['value'])
        return None
    for pattern, role in ((_DELIVER, _DELIVERY_FIELD), (_PLACE, _PLACEMENT_FIELD)):
        if (match := pattern.fullmatch(text)) and (value := _place_value(match['value'])):
            options = [field for field in fields if role.fullmatch(field)]
            return (options[0], ('register', value)) if len(options) == 1 else None
    for label in _CODE_LABELS:
        if action := _field_action(text, label):
            options = [field for field in fields if field.endswith(label)]
            if len(options) == 1:
                return options[0], action
            return None
    return None


def _matching_fields(text, fields, shorthand):
    matches = [(field, result) for field in fields if (result := _field_action(text, field))]
    if not matches and shorthand and (short := _short_action(text, fields)):
        matches.append(short)
    return matches


def _short_owner(text, target, known, fields):
    if scoped := _owner(text, target, known, fields):
        return scoped
    for owner in sorted({target, *known}, key=lambda name: (-len(name), name)):
        if text.startswith(owner):
            return owner, text[len(owner):]
    distinct = _BARE_DISTINCT.fullmatch(text)
    if distinct:
        candidates = [(distinct['owner'], distinct['body'])]
    else:
        candidates = [(text[:index], text[index:]) for index, char in enumerate(text[:33])
                      if char == '用' and _EXACT_NAME.fullmatch(text[:index]) and _USE_CODE.fullmatch(text[index:])]
    if len(candidates) == 1:
        (owner, body), = candidates
        if not (target in owner or owner in target or _UNSCOPED.search(owner)
                or _OTHER_NAME_BLOCK.search(owner) or _RELATIVE_OWNER.fullmatch(owner)):
            return owner, body
    return None


def _other_operative(text):
    if _USE_CODE.fullmatch(text) or _DISJOINT_ITEM.fullmatch(text) or text in _RETENTION:
        return True
    match = _OTHER_PLACE.fullmatch(text)
    return bool(match and _place_value(match['value']))


def observed_fields(text, target):
    """Find explicit field names that may compete with a shorter spoken reference."""
    prefix = target + '的'
    fields = set()
    for sentence in _SENTENCES.finditer(text):
        line = sentence.group().strip().removesuffix('。')
        if line.startswith(prefix):
            for part in re.split(r'[，,][ \t]*', line[len(prefix):]):
                if match := _OTHER_FIELD.match(part):
                    action = _field_action(part, match[0])
                    if action and (match[0] not in _CODE_LABELS or action[0] == 'register'):
                        fields.add(match[0])
    return fields


def _withdrawal(text, target, known):
    if match := _WITHDRAW.fullmatch(text):
        if match['scope'].startswith(target + '的'):
            return target, match['scope'][len(target) + 1:]
        if scoped := _POSSESSIVE.fullmatch(match['scope']):
            if scoped['owner'] in known:
                return scoped['owner'], scoped['body']
    if match := _NAMED_WITHDRAW.fullmatch(text):
        if match['owner'] == target or match['owner'] in known:
            return match['owner'], match['field']
    return None


def _named_replacement(parts, fields, withdrawn):
    if len(parts) < 2 or not withdrawn.startswith('原') or withdrawn[1:] in fields:
        return None
    for field in fields:
        if field.endswith('時段') and field[:-2] + '時間' == withdrawn[1:]:
            if (action := _field_action(parts[1], field)) and action[0] == 'replace':
                return field
    return None


def _sentence(quote, target, known, fields, shorthand):
    text = quote.strip()
    if text.endswith('。'):
        text = text[:-1]
    if not text or any(mark in text for mark in '！？；;?!\r\n'):
        return None
    if _UNADOPTED.fullmatch(text) and not re.search(r'但|不過|我已|我確認|已核准|另有', text):
        return []
    if shorthand and _SEPARATE.fullmatch(text) and target in known and len(known) > 1:
        return []
    parts = re.split(r'[，,][ \t]*', text)
    if len(parts) > 6 or any(not part for part in parts):
        return None
    first = parts[0]
    statements = []
    owner_for = _short_owner if shorthand else _owner
    if scoped := _withdrawal(first, target, known):
        owner, field = scoped
        if field not in fields:
            if owner == target and (replacement := _named_replacement(parts, fields, field)):
                field = replacement
            elif shorthand and owner == target and (value := _value(field)):
                statements.append(Statement(owner, '', 'withdraw_value', value, quote))
            else:
                return None
        if not statements:
            statements.append(Statement(owner, field, 'withdraw', None, quote))
        parts = parts[1:]
    else:
        scoped = owner_for(first, target, known, fields)
        if scoped is None:
            return None
        owner, parts[0] = scoped
        if shorthand and owner == target and (match := _WITHDRAW_VALUE.fullmatch(parts[0])):
            if not (value := _value(match['value'])):
                return None
            statements.append(Statement(owner, '', 'withdraw_value', value, quote))
            parts = parts[1:]
    for part in parts:
        if other := owner_for(part, target, known, fields):
            owner, part = other
        matches = _matching_fields(part, fields, shorthand)
        if len(matches) > 1:
            return None
        if shorthand and owner != target and _other_operative(part):
            statements.append(Statement(owner, '', 'separate', None, quote))
        elif matches:
            (field, (action, value)), = matches
            statements.append(Statement(owner, field, action, value, quote))
        elif owner != target and owner in known:
            alias = _OTHER_FIELD.match(part)
            if alias and _field_action(part, alias[0]):
                continue
            if part.endswith('保留') and _value(part[:-2]):
                continue
            return None
        else:
            return None
    return statements


def _continues_fields(text, owner, fields, quote, shorthand):
    body = text.removesuffix('。')
    events = []
    for part in re.split(r'[，,][ \t]*', body):
        matches = _matching_fields(part, fields, shorthand)
        if len(matches) != 1:
            return None
        (field, (action, value)), = matches
        events.append(Statement(owner, field, action, value, quote))
    return events


def is_place_field(field):
    return any(pattern.fullmatch(field) for pattern in (_DELIVERY_FIELD, _PLACEMENT_FIELD, _RETURN_FIELD))


def _approve_place(text, previous, target, names, fields, quote, *, value_reapproval):
    if len(previous) != 1:
        return None
    withdrawn, = previous
    by_value = value_reapproval and withdrawn.action == 'withdraw_value'
    if not by_value and (withdrawn.action != 'withdraw' or not is_place_field(withdrawn.field)):
        return None
    match = _PLACE_APPROVAL.fullmatch(text)
    if not match or (value := _place_value(match['value'])) is None or _APPROVAL_QUALIFIER.match(value):
        return None
    owner, retain = match['owner'], match['retain']
    if owner != target and owner not in names:
        return None
    if retain is not None and (retain not in fields or retain == withdrawn.field or by_value and is_place_field(retain)):
        return None
    if owner != withdrawn.item:
        # This placement has no associated withdrawn field for its own item.
        return [Statement(owner, '', 'separate', None, quote)] if owner != target and retain is None else None
    action = 'reapprove_withdrawn_value' if by_value else 'replace'
    approved = [Statement(owner, withdrawn.field, action, value, quote)]
    if retain:
        approved.append(Statement(owner, retain, 'retain', None, quote))
    return approved


def statements(text, target, names, fields, *, shorthand=False, reapproval=False, value_reapproval=False):
    """Resolve the complete turn, retaining any adjacent sentence that establishes scope."""
    sentences = list(_SENTENCES.finditer(text))
    if not sentences or ''.join(match[0] for match in sentences) != text:
        return None
    next_names = set(names)
    events = []
    anchor = None
    previous = []
    for sentence in sentences:
        source = sentence.group().lstrip()
        entries = _sentence(source, target, next_names, fields, shorthand)
        if entries is None and (reapproval or value_reapproval) and anchor is not None:
            entries = _approve_place(source, previous, target, next_names, fields,
                                     text[anchor[1]:sentence.end()].lstrip(), value_reapproval=value_reapproval)
        if entries is None:
            if anchor is None:
                return None
            owner, start = anchor
            entries = _continues_fields(source, owner, fields, text[start:sentence.end()].lstrip(), shorthand)
            if entries is None:
                return None
        else:
            owners = {entry.item for entry in entries}
            anchor = (owners.pop(), sentence.start()) if len(owners) == 1 else None
        events.extend(entries)
        next_names.update(entry.item for entry in entries)
        previous = entries
    names.update(next_names)
    return events
