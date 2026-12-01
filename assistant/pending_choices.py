"""Read explicitly adopted and still-pending quoted choices from adjacent user turns."""
import re

from . import withdrawn_choice, work_delivery
from .context import REVISION_QUALIFIER


GUIDANCE = (
    '\n按 current_request 要求的格式抄寫 decision_sources 的「交件原文」。'
    '若本輪只收原文，直接寫該字串，寫完即停止。以本輪明確指示為準。'
)
_WORD = r'[\u3400-\u9fffA-Za-z0-9 ]'
_QUOTE = r'「(?P<value>[^「」\r\n\x00-\x1f]{1,100})」'
_ASSERTION = re.compile(
    rf'(?P<field>{_WORD}{{1,48}}?)(?:平常用|通常用|固定用|已經選了|已選定|確定改用|'
    rf'確定改成|確定換成|正式改為|使用|用|是) *{_QUOTE}')
_NONASSERTION = re.compile(r'不|別|未|否|想|曾|聽|還沒|還在|考慮|或者|以前|原來|打算|希望|'
                           r'表示|說|寫道|提案|提議|例如|範例|假如|除非|也可以|預計|聲稱|據稱|'
                           r'是否|候選|備選|草案|草稿|舊版|先前|過去|之前|原本|備案|本來|若是|'
                           r'提到|認為|轉述|討論|詢問|猜|暫|應該|傳聞')
_LIMITED = re.compile(r'僅限|只限|只有|這次|本次|今天|週[一二三四五六日天]|星期|禮拜')
_PENDING = re.compile(
    rf'(?P<prefix>{_WORD}{{0,42}}?)(?:也許(?:可以)?|或許(?:可以)?|要不要|考慮)?'
    rf'(?:改用|改成|換成|改為|用) *{_QUOTE}(?:也可以|也不錯|呢)?'
    r'[，,。？?] *(?:我)?(?:再想想|再考慮(?:一下)?|想再考慮一下|還沒決定|尚未決定)[。.]?')
_PART = re.compile(r'(?:「[^「」\r\n]+」|[^「」，,；;。\r\n])+')
_NAME = r'[\u3400-\u9fffA-Za-z0-9]{2,40}'
_FORM = (rf'(?:請|麻煩|幫我)?填(?:寫)?(?P<asked>{_NAME})[，,。] *'
         r'(?:請)?只(?:寫|填|交|回答|輸出)(?:代碼|編號|原文|名稱|色名)[。.]?')
_ONCE = re.compile(
    rf'(?P<directive>(?:只有|只限|僅限)?(?:今天)?這(?:一)?(?:件樣品|張樣張|份樣本|批樣品|期|次|回)'
    rf'[，,]? *(?P<field>{_NAME})?(?:指定用|指定使用|改用|改為|換成) *{_QUOTE})[。] *' + _FORM)
_REGULAR = re.compile(
    r'(?:這次|現在)?回到(?:一般|平常|通常|原本)的?(?:版本|設定|出貨|安排|做法)[。；，,] *' + _FORM)
_LITERAL = r'「[^「」\r\n\x00-\x1f]{1,100}」'
_ORDINALS = '一二三四五六'
_LIST = re.compile(rf'(?P<field>{_NAME})候選(?:依序)?是(?P<items>{_LITERAL}(?:(?:、|和|與){_LITERAL}){{1,5}})'
                   r'[，,]我(?:還沒決定|尚未決定|再想想)[。.]?')
_NUMBERED = re.compile(rf'第([{_ORDINALS}])個(?:是|為)({_LITERAL})')
_SHORT_PICK = re.compile(rf'(?:就|選|就選)?(?P<item>第[{_ORDINALS}]個|{_LITERAL})[。.]?')
_CLARIFICATION = re.compile(rf'(?:你指的是|你是指|請問你指的是)(?P<items>{_LITERAL}(?:還是{_LITERAL}){{1,5}})[？?]')
_ACK = re.compile(r'(?:好(?:的)?|收到|了解|知道了|明白)[。.!！]?')
_ADOPT = re.compile(rf'(?:後來討論完了[，,])?(?:(?:我)?(?:確定|正式)採用(?P<front>第[{_ORDINALS}]個|{_LITERAL})|'
                    rf'(?P<item>第[{_ORDINALS}]個|{_LITERAL}|(?:剛才|新提的)那個)(?P<field>{_NAME})?正式採用)[。.]?')
_DELIVER = re.compile(rf'(?:(?P<prefix>{_NAME})(?:照|依)定案(?:送刻|送印|交件)[。]只填(?P<short>{_NAME})[。.]?|{_FORM})'
                      rf'(?:若無法分辨，只寫「(?P<fallback>[^「」\x00-\x1f]{{1,40}})」。?)?')
_ASK = re.compile(r'填|送印|送刻|送工廠|下印|交件')
_OTHER = re.compile(r'候選|備選|提案|提議|考慮|可能|也許|如果|假設|之前|原先|曾經|撤回|取消|改成|改用|'
                    r'換成|不用|不要用|暫時用|請用|改為|改填|換用|這次用|指定|不填|比較|解釋|翻譯|'
                    r'為什麼|為何|猜|假如|暫定|另外|請再|並說明|除了|建議|推薦|設計|創作|'
                    r'圖片|照片|附件|截圖|檔案|文件|以及|還要|還有|同時|並|再填|接著|附上|補上|'
                    r'不採用|沒採用|不沿用|不使用|捨棄|放棄|「|」')


def _assertions(text, message_id):
    """Consume the whole statement, including separators outside literal values."""
    rows = []
    offset = 0
    while offset < len(text):
        part = _PART.match(text, offset)
        match = _ASSERTION.fullmatch(part[0].strip()) if part else None
        if (not match or REVISION_QUALIFIER.search(match['field']) or _NONASSERTION.search(match['field'])
                or _LIMITED.search(match['field'])):
            return None
        rows.append({'訊息': message_id, '欄位': match['field'].strip(), '原句': part[0].strip(), '原值': match['value']})
        offset = part.end()
        if offset < len(text):
            if text[offset] not in '，,；;。':
                return None
            offset += 1
    return rows


def from_history(history):
    users = [row for row in history if row.get('role') == 'user'][-2:]
    if len(users) < 2 or any(row.get('truncated') is not False or type(row.get('message_id')) is not int
                             or not isinstance(row.get('content'), str) or len(row['content']) > 600 for row in users):
        return None
    old, new = users
    if not 0 < old['message_id'] < new['message_id']:
        return None
    text = new['content'].strip()
    # An explicit deferral can apply to the second clause of a mixed update.
    # Try only complete sentences, then verify every preceding assertion.
    for start in [0, *(m.end() for m in re.finditer('[。；;]', text))]:
        pending = _PENDING.fullmatch(text[start:].strip())
        if (pending and not _NONASSERTION.search(pending['prefix']) and not REVISION_QUALIFIER.search(pending['prefix'])
                and not re.search(r'確定|定案|採用|正式|決定|撤回', pending['prefix'])):
            break
    else:
        return None
    previous = _assertions(old['content'].strip(), old['message_id'])
    updates = _assertions(text[:start].strip(), new['message_id'])
    if not previous or updates is None:
        return None
    return previous, updates, new['message_id']


def _regular_source(history, field):
    users = [row for row in history if row.get('role') == 'user']
    if not users:
        return None
    last = users[-1]
    if (last.get('truncated') is not False or type(last.get('message_id')) is not int or last['message_id'] <= 0
            or not isinstance(last.get('content'), str) or len(last['content']) > 600):
        return None
    rows = _assertions(last['content'].strip(), last['message_id'])
    if not rows:
        pending = from_history(history)
        if not pending or pending[1]:
            return None
        rows = pending[0]
    if len(rows) != 1:
        return None
    source = rows[0]
    if source['欄位'] == field and re.fullmatch(re.escape(field) + r'(?:平常用|通常用|固定用) *' + _QUOTE, source['原句']):
        return source
    return None


def _one_time_sources(question, history):
    override = _ONCE.fullmatch(question)
    if override:
        asked, field = override['asked'], override['field']
        if _NONASSERTION.search(asked) or (field and (_NONASSERTION.search(field) or REVISION_QUALIFIER.search(field))):
            return None
        regular = None if field == asked else _regular_source(history, asked)
        if field != asked and not regular:
            return None
        if field and field != asked:
            # Different spellings can refer to the same object. Recognize a
            # pair of contrasting positional names with the same noun.
            left = field.rpartition('的')
            right = asked.rpartition('的')
            a, b = left[0], right[0]
            if (len(a) < 2 or len(b) < 2 or left[2] != right[2] or a[1:] != b[1:]
                    or not any({a[0], b[0]} == set(pair) for pair in ('東西', '南北', '左右', '前後', '內外', '正側'))):
                return None
            return {'本輪限定': override['directive'], '通常來源': regular, '交件原文': regular['原值']}
        return {'本輪限定': override['directive'], '適用欄位': asked, '交件原文': override['value']}
    ordinary = _REGULAR.fullmatch(question)
    if not ordinary:
        return None
    users = [row for row in history if row.get('role') == 'user']
    if not users or users[-1].get('truncated') is not False or type(users[-1].get('message_id')) is not int:
        return None
    last = users[-1]
    if not isinstance(last.get('content'), str) or len(last['content']) > 600:
        return None
    previous = _ONCE.fullmatch(last['content'].strip())
    if not previous or previous['asked'] != ordinary['asked'] or previous['field'] not in (None, ordinary['asked']):
        return None
    source = _regular_source(users[:-1], ordinary['asked'])
    if source and 0 < source['訊息'] < last['message_id']:
        return {'已結束的指定': last['message_id'], '通常來源': source, '交件原文': source['原值']}
    return None


def _chosen_index(item, values):
    if item.startswith('第'):
        index = _ORDINALS.index(item[1])
        return index if index < len(values) else None
    if item.startswith('「'):
        return values.index(item[1:-1]) if item[1:-1] in values else None
    return 0 if len(values) == 1 else None


def _delivery_request(question):
    form = _DELIVER.fullmatch(question)
    if form and (form['fallback'] is not None and not form['fallback'].strip()
                 or form['prefix'] and (_NONASSERTION.search(form['prefix']) or REVISION_QUALIFIER.search(form['prefix']))):
        return None
    return form


def _historical_adoption(question, history):
    form = _delivery_request(question)
    if not form:
        return None
    users = [i for i, row in enumerate(history) if row.get('role') == 'user']
    if len(users) < 2:
        return None
    start, end = users[-2:]
    proposal, decision = history[start], history[end]
    confirmed = _ADOPT.fullmatch(decision['content'].strip())
    if not confirmed:
        return None
    listed = _LIST.fullmatch(proposal['content'].strip())
    if listed:
        field = listed['field']
        values = [value[1:-1] for value in re.findall(_LITERAL, listed['items'])]
        if len(set(values)) != len(values):
            return None
        refs = [proposal['message_id']]
    else:
        earlier = from_history(history[:start + 1])
        pending = _PENDING.fullmatch(proposal['content'].strip())
        if not earlier or len(earlier[0]) != 1 or earlier[1] or not pending or pending['prefix']:
            return None
        field = earlier[0][0]['欄位']
        values = [pending['value']]
        start_old = users[-3]
        if any(not _ACK.fullmatch(row['content'].strip()) for row in history[start_old + 1:start]):
            return None
        refs = [earlier[0][0]['訊息'], proposal['message_id']]
        start = start_old
    asked = form['short'] or form['asked']
    if (asked not in (field, field.rsplit('的', 1)[-1]) or _NONASSERTION.search(field) or REVISION_QUALIFIER.search(field)
            or confirmed['field'] not in (None, asked, field, field.rsplit('的', 1)[-1])):
        return None
    tail = history[start:]
    if (any(r.get('truncated') is not False or type(r.get('message_id')) is not int or r['message_id'] <= 0 for r in tail)
            or any(a['message_id'] >= b['message_id'] for a, b in zip(tail, tail[1:]))):
        return None
    for i in range(users[-2] + 1, len(history)):
        if i == end:
            continue
        row = history[i]
        text = row['content'].strip()
        if row['role'] != 'assistant':
            return None
        if _ACK.fullmatch(text):
            continue
        if i > end:
            return None
        matches = list(_NUMBERED.finditer(text))
        order = [m[2][1:-1] for m in matches]
        if (len(order) != len(values) or set(order) != set(values)
                or [m[1] for m in matches] != list(_ORDINALS[:len(values)])
                or re.sub(r'[，,]', '，', _NUMBERED.sub('#', text)).rstrip('。') != '，'.join('#' for _ in order)):
            return None
        refs.append(row['message_id'])
        values = order
    refs.append(decision['message_id'])
    item = confirmed['front'] or confirmed['item']
    index = _chosen_index(item, values)
    if index is not None:
        return {'採用來源': refs, '交件原文': values[index]}
    if item.startswith(('第', '「')):
        return None
    clarify = '你指的是' + '還是'.join('「' + value + '」' for value in values) + '？'
    return {'採用來源': refs, '待釐清欄位': field, '候選原文': values, '交件原文': form['fallback'] or clarify}


def _adopted(question, history):
    if historical := _historical_adoption(question, history):
        return historical
    # A reply can settle the assistant's immediately preceding clarification.
    # Only use the order that the user actually saw in this conversation.
    clause, stop, request = question.partition('。')
    decision = _ADOPT.fullmatch(clause) if stop else None
    form = _delivery_request(request.strip()) if decision else None
    short = _SHORT_PICK.fullmatch(question)
    if (not form and not short) or len(history) < 2:
        return None
    old_question, reply = history[-2:]
    if (old_question.get('role') != 'user' or reply.get('role') != 'assistant'
            or any(r.get('truncated') is not False or type(r.get('message_id')) is not int for r in (old_question, reply))
            or not 0 < old_question['message_id'] < reply['message_id']):
        return None
    old = _historical_adoption(old_question['content'].strip(), history[:-2])
    if not old or '待釐清欄位' not in old or old['採用來源'][-1] >= old_question['message_id']:
        return None
    field = old['待釐清欄位']
    if form and ((form['asked'] or form['short']) not in (field, field.rsplit('的', 1)[-1])
                 or decision['field'] not in (None, field, field.rsplit('的', 1)[-1])):
        return None
    values = old['候選原文']
    shown = reply['content'].strip()
    clarification = _CLARIFICATION.fullmatch(shown)
    if clarification:
        displayed = [v[1:-1] for v in re.findall(_LITERAL, clarification['items'])]
        if len(displayed) != len(values) or set(displayed) != set(values):
            return None
        values = displayed
    elif short or shown != old['交件原文']:
        return None
    item = short['item'] if short else decision['front'] or decision['item']
    index = _chosen_index(item, values)
    if index is not None:
        return {'採用來源': [*old['採用來源'], old_question['message_id'], reply['message_id']],
                '本輪定案': clause, '交件原文': values[index]}
    return None


def for_request(context, *, legacy_pending_fill=False):
    question = context['current_request']
    if (context.get('named_topic') or context.get('scoped_named_topics') or context.get('scoped_handoff_reply')
            or context.get('image_inputs')
            or any(context.get('documents', {}).values())):
        return None
    history = context.get('recent_conversation', [])
    batch_lookups = context.get(work_delivery.BATCH_LOOKUPS)
    if work_delivery.HISTORY_KEY in context:
        extended = work_delivery.source_history(context)
        return work_delivery.for_request(question, extended, legacy_pending_fill=legacy_pending_fill,
                                         batch_lookups=batch_lookups) if extended else None
    if work := work_delivery.for_request(question, history, legacy_pending_fill=legacy_pending_fill,
                                         batch_lookups=batch_lookups):
        return work
    if legacy_pending_fill:
        return None
    if resolved := withdrawn_choice.resolved_conflict(question, history):
        return resolved
    if not _ASK.search(question) and not _SHORT_PICK.fullmatch(question.strip()):
        return None
    if selected := withdrawn_choice.selected_for_request(question, history):
        return selected
    if confirmed := withdrawn_choice.confirmed_for_request(question, history):
        return confirmed
    if withdrawn := withdrawn_choice.for_request(question, history):
        return withdrawn
    if record := withdrawn_choice.record_for_request(question, history):
        return record
    if continued := withdrawn_choice.continued_conflict(question, history):
        return continued
    if specific := _one_time_sources(question.strip(), context.get('recent_conversation', [])):
        return specific
    if adopted := _adopted(question.strip(), context.get('recent_conversation', [])):
        return adopted
    if _OTHER.search(question):
        return None
    sources = from_history(context.get('recent_conversation', []))
    if sources is None:
        return None
    previous, updates, pending_id = sources
    active = {row['欄位']: row for row in previous}
    if len(active) != len(previous):
        return None
    for row in updates:
        subject = row['欄位']
        matches = [name for name in active if name == subject or name.startswith(subject + '的')]
        if len(matches) != 1:
            return None
        active[matches[0]] = row
    selected = {}
    for name, row in active.items():
        field = name.rsplit('的', 1)[-1]
        if name in question or name.replace('的', '') in question:
            selected[name] = row
        elif (len(active) == 1 and len(field) >= 2 and '的' in name and field in question
              and (name.rsplit('的', 1)[0] in question or
                   re.search(r'(?:填|交|寫)' + re.escape(field) + r'(?:[。，,？！?欄]|$)', question))):
            selected[name] = row
    if len(selected) == 1:
        if re.search(r'[、／/]|和|與|跟|分別|第二|兩(?:項|個|行|欄)', question):
            return None
        literal = next(iter(selected.values()))['原值']
    elif len(selected) > 1:
        separators = [value for wording, value in [('中間用全形斜線', '／'), ('中間用頓號', '、')]
                      if wording in question]
        if len(separators) != 1:
            return None
        # Repeated mentions do not define a unique order for transcription.
        compact_question = question.replace('的', '')
        names = [name.replace('的', '') for name in selected]
        if len(set(names)) != len(names) or any(compact_question.count(name) != 1 for name in names):
            return None
        selected = dict(sorted(selected.items(), key=lambda item: compact_question.index(item[0].replace('的', ''))))
        order = r'[、／]'.join(re.escape(name.replace('的', '')) for name in selected)
        if re.search(r'(?<![、／和與跟])' + order + r'(?![、／和與跟])', compact_question) is None:
            return None
        literal = separators[0].join(row['原值'] for row in selected.values())
    else:
        return None
    return {'待定訊息': pending_id, '來源': list(selected.values()), '交件原文': literal}


CLARIFICATION_METHOD = 'candidate_clarification_v1'
CONFIRMED_METHOD = 'confirmed_scoped_choice_v1'


def requires_history_validation(context):
    return (context.get('response_mode') == work_delivery.LOCAL_MODE or work_delivery.HISTORY_KEY in context
            or withdrawn_choice.has_linked_sources(context.get('decision_sources'))
            or work_delivery.RESUME_CURRENT_FIELDS in (context.get('decision_sources') or {}))


def verified_output(context, *, allow_legacy_pending_fill=False):
    from .engine import is_iis_chat

    sources = context.get('decision_sources')
    selection = context.get('engine_selection', {})
    if context.get('response_mode') == work_delivery.LOCAL_MODE:
        question = context.get('current_request', '')
        parent = context.get(work_delivery.LOCAL_PARENT)
        if parent is None:
            allowed = work_delivery.matches_json_request(question)
        else:
            history = work_delivery.source_history(context)
            anchor = sources.get(work_delivery.RESUME_PENDING) if isinstance(sources, dict) else None
            immediate = history and history[-1]['message_id'] == parent and history[-1]['role'] == 'assistant'
            allowed = (type(parent) is int and parent > 0 and (immediate or anchor == parent)
                       and work_delivery.matches_local_reply(question))
        local_engine = is_iis_chat(context) and allowed
    else:
        local_engine = selection.get('kind') == 'local_qwen'
    if (not isinstance(sources, dict) or not {'待釐清欄位', '正式欄位', '查閱欄位'}.intersection(sources)
            or context.get('image_inputs') or not local_engine
            or context.get('calculation_mode') == 'model_only_evaluation'):
        return None
    if sources != for_request(context) and not (
            allow_legacy_pending_fill and sources == for_request(context, legacy_pending_fill=True)):
        return None
    method = CLARIFICATION_METHOD if '待釐清欄位' in sources else CONFIRMED_METHOD
    return sources['交件原文'], method


def clarification_text(context):
    verified = verified_output(context)
    return verified[0] if verified and verified[1] == CLARIFICATION_METHOD else None


def describe(context):
    sources = context.get('decision_sources')
    if not sources or sources != for_request(context):
        return None
    if '具名工作JSON' in sources or '查閱欄位' in sources or work_delivery.LITERAL_CONTINUATION in sources:
        return work_delivery.describe(sources, work_delivery.source_history(context))
    job = []
    if '工作選擇訊息' in sources:
        job.append(f"使用者的工作選擇 #{sources['工作選擇訊息']}\n{sources['工作選擇原句']}")
    if '正式欄位' in sources:
        sections = job
        if '有效訊息' in sources:
            sections.append(f"有效的使用者原句 #{sources['有效訊息']}\n{sources['有效原句']}")
        for row in context['recent_conversation']:
            if row['message_id'] not in sources['採用來源']:
                continue
            label = '相關使用者訊息' if row['role'] == 'user' else '助理先前的釐清'
            if row['message_id'] == sources.get('另述的提案訊息'):
                label = '使用者的待核准提案'
            elif row['message_id'] == sources.get('採用提案', {}).get('訊息'):
                label = '獲核准的提案'
            sections.append(f"{label} #{row['message_id']}\n{row['content']}")
        if '本輪定案' in sources:
            sections.append('本輪的使用者定案\n' + sources['本輪定案'])
        sections.append('交付的原值\n' + sources['交件原文'])
        return '\n\n'.join(sections)
    if '根據衝突紀錄' in sources:
        message_id = sources['根據衝突紀錄']
        original = next(row['content'] for row in context['recent_conversation'] if row['message_id'] == message_id)
        documents = set(sources.get(withdrawn_choice.DOCUMENT_PAIR, ())) - {message_id}
        cited = [f"原件 #{row['message_id']}\n{row['content']}" for row in context['recent_conversation']
                 if row['message_id'] in documents]
        return '\n\n'.join([*job, *cited, f"使用者的衝突紀錄 #{message_id}\n{original}",
                            f"本輪釐清\n{sources['交件原文']}"])
    if '根據撤回訊息' in sources or '根據未定案訊息' in sources:
        labels = {sources.get('根據撤回訊息'): '使用者撤回',
                  sources.get('根據未定案訊息'): '使用者尚未定案',
                  sources.get('原有定案訊息'): '使用者先前的選擇',
                  sources.get('另述的提案訊息'): '使用者的待核准提案'}
        if withdrawn_choice.PROPOSAL_APPROVAL in sources:
            for message_id in sources['待核對提案訊息']:
                labels[message_id] = '待核對的提案'
            labels[sources['根據未定案訊息']] = '未能對應單一提案的採用聲明'
        sections = job
        for row in context['recent_conversation']:
            if row['message_id'] in sources['採用來源']:
                default = '使用者先前的值' if row['role'] == 'user' else '助理先前的釐清'
                label = labels.get(row['message_id'], default)
                sections.append(f"{label} #{row['message_id']}\n{row['content']}")
        if '未採用簡答' in sources:
            sections.append('本輪未採用的簡答\n' + sources['未採用簡答'])
        sections.append('待確認的欄位\n' + sources['待釐清欄位'])
        return '\n\n'.join(sections)
    if '採用來源' in sources:
        sections = [f"{'使用者' if row['role'] == 'user' else '助理'}訊息 #{row['message_id']}\n{row['content']}"
                    for row in context['recent_conversation'] if row['message_id'] in sources['採用來源']]
        if '本輪定案' in sources:
            sections.append('本輪的使用者定案\n' + sources['本輪定案'])
        return '\n\n'.join([*sections, '送給模型的交件原文\n' + sources['交件原文']])
    if '本輪限定' in sources or '已結束的指定' in sources:
        if '本輪限定' in sources:
            sections = ['使用者本輪限定的原句\n' + sources['本輪限定']]
        else:
            prior = next(row for row in context['recent_conversation'] if row['message_id'] == sources['已結束的指定'])
            sections = [f"已結束的單次指定 #{prior['message_id']}\n{prior['content']}"]
        if row := sources.get('通常來源'):
            sections.append(f"平常設定的使用者原句 #{row['訊息']}\n{row['原句']}")
        return '\n\n'.join([*sections, '送給模型的交件原文\n' + sources['交件原文']])
    pending = next(row for row in context['recent_conversation'] if row['message_id'] == sources['待定訊息'])
    sections = [f"採用的使用者原句 #{row['訊息']}\n{row['原句']}" for row in sources['來源']]
    sections.append(f"含待定提議的訊息 #{pending['message_id']}\n{pending['content']}")
    sections.append('送給模型的交件原文\n' + sources['交件原文'])
    return '\n\n'.join(sections)
