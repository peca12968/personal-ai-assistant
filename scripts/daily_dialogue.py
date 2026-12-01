"""Daily text-only dialogue support for explicitly revised constraints and short labels."""
import re


TOPIC_RETURN = re.compile(r'^(?:回到(?:剛才|之前|先前)?)(?:的)?([\u4e00-\u9fff]{2,12}?)'
                          r'(?:的事情|的話題|的問題|的事)[。，,]\s*(.+)$')
SWITCH = re.compile(r'^(?:換個話題|換個問題|換個題目|說別的事|另外一件事)[。，,：:]')
CHINESE_NUMBERS = '零一二三四五六七八九'

_NOTICE_VERB = (r'(?:改寫成|整理成|寫成|寫)(?:一[則份封段])?'
                r'(?:可以|可)?(?:直接)?(?:傳給|發給|給)(?P<audience>[\u3400-\u9fff]{1,12}?)的'
                r'(?:簡短|簡潔|正式|親切)?(?:通知|公告)')
_NOTICE_POLITE = r'(?:(?:麻煩你?|請)?幫我|麻煩你?|請)?'
_NOTICE_TASK = _NOTICE_POLITE + _NOTICE_VERB
_NOTICE_SOURCE = r'(?P<source>(?:[^\r\n「」『』“”"？?：:]|(?<=[0-9])[：:](?=[0-9])){3,400}?)'
_NOTICE_AFTER = re.compile(_NOTICE_TASK + r'[：:]\s*' + _NOTICE_SOURCE)
_NOTICE_BEFORE = re.compile(r'(?:(?:長話短說|簡短一點)[。！!，,]\s*)?' + _NOTICE_SOURCE
                            + r'[，,。；;]\s*' + _NOTICE_TASK + r'[。！!]?')
_NOTICE_QUOTED = re.compile(_NOTICE_POLITE + r'(?:把|將)「' + _NOTICE_SOURCE
                            + r'」\s*' + _NOTICE_VERB + r'[。！!]?')
_NOTICE_EVENT = r'(?:集合|報到|取貨|取書|練唱|彩排)'
_NOTICE_DAY = r'(?:今天|明天|後天|(?:本|這|下)?(?:週|周|星期)[一二三四五六日天])'
_PUBLIC_NOTICE = re.compile(_NOTICE_TASK + r'[。；;]\s*對外(?:可用|原文)[：:]「(?P<body>[^「」\r\n]{1,300})」'
                            r'[。；;]?\s*內部(?:備註|說明)[：:]「[^「」\r\n]{1,300}」[。！!]?')
_RECIPIENT = r'[\u3400-\u9fff]{1,12}'
_OTHER_DATES = re.compile(_NOTICE_DAY + r'|週|星期|周[一二三四五六日天末]|隔[天日]|次日|翌日|'
                          r'[\d零一二三四五六七八九十本這下今明去][年月日號]|'
                          r'\d[/-]\d|^[、至到和與或][一二三四五六日天]|[、至到][一二三四五六日天](?:[、，,。]|$)')
_EVENT_DATE_EDIT = re.compile(r'(?:把)?(?P<event>[\u3400-\u9fff]{2,10}?)(?:移到|改[到為成])(?P<day>'
                              + _NOTICE_DAY + r')')
_NOTICE_WAITING = re.compile(
    _NOTICE_POLITE + r'寫(?:一[則份封段])?(?P<day>' + _NOTICE_DAY + r')(?P<event>' + _NOTICE_EVENT
    + r')的通知給(?P<audience>[\u3400-\u9fff]{1,12})[。；;]'
      r'我(?:還沒|尚未)(?:給你|提供)(?P=event)?地點[，,]'
      r'請先問我地點[，,]等我回覆再寫[。！!]?')
_NOTICE_RESUME = re.compile(
    r'在(?P<place>[\u3400-\u9fffA-Za-z0-9]{1,35}?)(?P<event>' + _NOTICE_EVENT + r')[。；;，,]'
    r'現在可以寫給(?P<audience>[\u3400-\u9fff]{1,12})了[。！!]?')


def _resumed_notice(context, current):
    rows = context.get('recent_conversation', [])
    if len(rows) < 2:
        return None
    source, asked = rows[-2:]
    tail = context.get('conversation_tail') or {}
    if (source.get('role') != 'user' or asked.get('role') != 'assistant'
            or any(type(row.get('message_id')) is not int for row in (source, asked))
            or not 0 < source['message_id'] < asked['message_id']
            or any(row.get('truncated') is not False for row in (source, asked))
            or tail.get('role') != 'assistant' or tail.get('message_id') != asked.get('message_id')):
        return None
    initial = _NOTICE_WAITING.fullmatch(source['content'])
    if (not initial or current['event'] != initial['event'] or current['audience'] != initial['audience']
            or re.search(r'可能|也許|待定|還沒|還是|或|不是|另外|改到|請問|以外|不確定|待確認', current['place'])
            or not re.search(r'(?:門|廳|館|室|站|長椅|櫃[台臺]|服務[台臺]|入口|出口|樓|操場|廣場)'
                             r'(?:前|旁|內|外|口|邊)?$', current['place'])):
        return None
    question = (r'(?:請問)?(?:' + initial['day'] + r')?(?:' + initial['event'] + r')?(?:的)?'
                r'(?:地點(?:是|在)(?:哪裡|哪裏|哪邊)|在哪裡)[？?]')
    if not re.fullmatch(question, asked['content']):
        return None
    location_clause = current.string[:current.end('event')]
    return {'日期來源訊息': source['message_id'], '原訂日期': initial['day'],
            '本輪補充原句': location_clause, '收件對象': initial['audience'],
            '已提供的通知內容': initial['day'] + location_clause,
            '撰寫要求': '直接交付以上通知內容。'}


def restore_notice_day(context, draft):
    reference = context.get('notice_source')
    if (not isinstance(reference, dict) or '原訂日期' not in reference
            or notice_reference(context) != reference):
        return draft
    if draft.removesuffix('。') == reference['本輪補充原句']:
        return reference['原訂日期'] + draft
    return draft


def _notice_edits(question):
    if not re.search(r'改給|改寄給|收件人改|改[到為成]|移到', question):
        return None
    changes = {}
    for clause in re.split(r'[。；;，,！!]', question.strip('。！!')):
        clause = clause.strip()
        if clause in ('其他照舊', '其餘照舊', '請給我新版通知', '請給我新版', '請交付完整的新通知',
                      '請給我完整通知', '請只用對外內容', '新版只用對外內容'):
            continue
        recipient = re.fullmatch(r'(?:改寄?給|收件人改[為成])(' + _RECIPIENT + r')', clause)
        day = re.fullmatch(r'日期改[為成到](' + _NOTICE_DAY + r')', clause)
        salutation = re.fullmatch(r'(?:新版)?(?:請)?(?:開頭)?稱呼(' + _RECIPIENT + r')', clause)
        event = _EVENT_DATE_EDIT.fullmatch(clause)
        keep = re.fullmatch(r'([\u3400-\u9fff]{2,10})(?:照舊|維持原訂)', clause)
        if recipient:
            key, value = 'audience', recipient[1]
        elif day:
            key, value = 'day', day[1]
        elif salutation:
            key, value = 'salutation', salutation[1]
        elif event and 'event' not in changes:
            changes['event'] = event['event']
            key, value = 'day', event['day']
        elif keep:
            key, value = 'keep', keep[1]
        else:
            return None
        if key in changes:
            return None
        changes[key] = value
    if ('event' in changes) != ('keep' in changes):
        return None
    return changes if 'audience' in changes or 'day' in changes else None


def _public_body(source):
    audience = re.escape(source['audience'])
    return re.sub(r'^(?:(?:各位)?' + audience + r'(?:您好|大家好|好)|各位' + audience + r')[，,：:！!]\s*',
                  '', source['body'], count=1)


def _revised_notice(context, changes):
    history = context.get('recent_conversation', [])
    tail = context.get('conversation_tail') or {}
    if (len(history) < 2 or tail.get('role') != 'assistant'
            or tail.get('message_id') != history[-1].get('message_id')):
        return None
    # Walk only contiguous notice edits back to an explicitly labelled user source.
    edits = [changes]
    next_id = None
    for index in range(len(history) - 2, -1, -2):
        user, reply = history[index:index + 2]
        if (user.get('role') != 'user' or reply.get('role') != 'assistant'
                or any(row.get('truncated') is not False or type(row.get('message_id')) is not int for row in (user, reply))
                or not 0 < user['message_id'] < reply['message_id'] or (next_id is not None and reply['message_id'] >= next_id)
                or re.search(r'[？?]', reply['content'])):
            return None
        public = _PUBLIC_NOTICE.fullmatch(user['content'])
        if public:
            body, audience = _public_body(public), public['audience']
            if not body.strip():
                return None
            break
        original = _NOTICE_AFTER.fullmatch(user['content'])
        if original and edits[-1].get('event'):
            body, audience = original['source'], original['audience']
            if not re.fullmatch(r'(?:' + re.escape(audience) + r'您好[，,])?' + re.escape(body.rstrip('。'))
                                + r'。?', reply['content']):
                return None
            break
        previous = _notice_edits(user['content'])
        if not previous:
            return None
        edits.append(previous)
        next_id = user['message_id']
    else:
        return None
    for edit in reversed(edits):
        audience = edit.get('audience', audience)
        if (re.search(r'他們|她們|他人|原本|之前|剛才|不要|或|請|稱呼|改[為給成]', audience)
                or edit.get('salutation', '收件人') not in ('收件人', audience)):
            return None
        if 'event' in edit:
            body = _change_event_day(body, edit)
            if body is None:
                return None
        elif 'day' in edit:
            start = re.match(_NOTICE_DAY, body)
            if not start or _OTHER_DATES.search(body[start.end():]):
                return None
            body = edit['day'] + body[start.end():]
    return {'通知原文來源訊息': user['message_id'], '新版收件人': audience, '新版對外正文': body,
            '撰寫要求': '稱呼新版收件人，照錄新版對外正文。'}


def _change_event_day(body, edit):
    if edit['event'] == edit['keep'] or any(body.count(activity) != 1 for activity in (edit['keep'], edit['event'])):
        return None
    parts = list(re.finditer(r'[^，,；;。]+', body))
    if len(parts) != 2 or not re.fullmatch(r'[^，,；;。]+[，,；;。][^，,；;。]+。?', body):
        return None
    changed = None
    for part in parts:
        date = re.match(_NOTICE_DAY + r'(?=在)', part[0])
        event = edit['event'] if part[0].endswith(edit['event']) else edit['keep']
        if (not date or not part[0].endswith(event) or _OTHER_DATES.search(part[0][date.end():])
                or not re.fullmatch(r'在[\w]{0,25}(?:廳|室|館|門|樓|站|操場|廣場|中心)',
                                    part[0][date.end():-len(event)])):
            return None
        if part[0].endswith(edit['event']):
            changed = (part.start(), part.start() + date.end())
    if changed is None:
        return None
    start, end = changed
    return body[:start] + edit['day'] + body[end:]


def revised_notice_delivery(context, draft):
    reference = context.get('notice_source')
    if (not isinstance(reference, dict) or '新版對外正文' not in reference
            or notice_reference(context) != reference):
        return draft
    audience, body = reference['新版收件人'], reference['新版對外正文']
    greeting = r'(?:各位|親愛的)?' + re.escape(audience) + r'(?:們)?(?:您好|你好|大家好|好)?[：:，,！!\s]+'
    if _PUBLIC_NOTICE.fullmatch(context['current_request']):
        heading = r'給' + re.escape(audience) + r'的(?:公告|通知)[：:\s]+'
        greeting = '(?:' + greeting + '|' + heading + ')'
    if re.fullmatch(greeting + re.escape(body.removesuffix('。')) + r'。?', draft):
        return draft
    return audience + '您好，' + body


def notice_reference(context):
    """Identify the supplied copy and its addressee in an explicit drafting request."""
    question = context['current_request']
    if (len(question) > 500 or context.get('image_inputs') or any(context.get('documents', {}).values())):
        return None
    if (public := _PUBLIC_NOTICE.fullmatch(question)) and (body := _public_body(public)).strip():
        return {'新版收件人': public['audience'], '新版對外正文': body,
                '撰寫要求': '稱呼收件人，僅使用對外正文，保留原本事實。'}
    if resumed := _NOTICE_RESUME.fullmatch(question):
        return _resumed_notice(context, resumed)
    if changes := _notice_edits(question):
        return _revised_notice(context, changes)
    match = (_NOTICE_AFTER.fullmatch(question) or _NOTICE_BEFORE.fullmatch(question)
             or _NOTICE_QUOTED.fullmatch(question))
    if not match:
        return None
    source, audience = match['source'], match['audience']
    if (re.search(r'請(?:幫|寫|改|翻譯|另外)|幫我|(?:不要|不可|不能|勿|別)(?:寫|提|透露|公開|對外)|'
                  r'保密|內部|改寫|翻譯|(?:上面|剛才|附件|上次)(?:的|那)', source)
            or re.search(r'的|傳給|發給|改成|不要', audience)):
        return None
    return {'收件對象': audience, '本輪通知原文': source,
            '撰寫要求': '直接寫出給收件對象看的通知。保留原文的相對日期、地點、對象和未定事項。'
                        '時間與地點須配對，不把撰寫指令抄進成稿。'}


def ordinal_pattern(scope):
    return re.compile(r'(?:請)?(?:我選|選擇|選|用|查看|看)?\s*'
                      rf'(?P<scope>{scope})?\s*第\s*'
                      rf'(?P<number>[0-9]{{1,2}}|十[{CHINESE_NUMBERS[1:]}]?|[{CHINESE_NUMBERS}])\s*'
                      r'(?:個|筆|項)(?:[。！!？?])?')


def ordinal_position(match):
    number = match['number']
    if number.isascii():
        return int(number)
    if number.startswith('十'):
        return 10 + CHINESE_NUMBERS.index(number[-1]) if len(number) > 1 else 10
    return CHINESE_NUMBERS.index(number)


def resumed_topic(context):
    question = context['current_request']
    request = TOPIC_RETURN.fullmatch(question)
    if not request or len(question) > 800 or context.get('documents', {}).get('catalog'):
        return None
    topic, current = request.groups()
    history = context.get('recent_conversation', [])
    if not history or history[-1]['role'] != 'assistant':
        return None
    if (context.get('conversation_tail') or {}).get('message_id') != history[-1]['message_id']:
        return None
    # A named thread must match one completed stretch of user turns. Never retrieve model guesses.
    groups = [[]]
    for row in history:
        if row['role'] != 'user':
            continue
        if row['truncated']:
            return None
        content = row['content']
        if SWITCH.match(content) or TOPIC_RETURN.match(content):
            groups.append([])
        groups[-1].append(row)
    matches = [group for group in groups if any(topic in r['content'] for r in group)]
    if len(matches) != 1 or matches[0] is groups[-1]:
        return None
    source = matches[0]
    if sum(len(r['content']) for r in source) > 1600:
        return None
    return dict(話題=topic, 先前使用者原話=[dict(訊息=r['message_id'], 原文=r['content']) for r in source],
                本輪接續=current, 核對方式='依時間順序套用更正，再以本輪描述的人物、持有物和限制逐一核對。只有明說共用的物件或仍有效的環境條件才沿用。只回答本輪的問題。')


def revision_focus(context):
    question = context['current_request']
    history = context.get('recent_conversation', [])
    if (not any(r['role'] == 'user' for r in history)
            or context.get('documents', {}).get('catalog') or len(question) > 800
            or re.search(r'[「『“"`]|翻譯|改寫|舉例', question)):
        return None
    statements = re.split(r'[。！？?\n]', question)
    first = statements[0]
    if not (re.match(r'^(?:更正|修正|更新)[，,：:]', first)
            or re.search(r'^(?:[\u4e00-\u9fff]{1,12})(?:要求|限制|條件)(?:已)?取消[，,]', first)):
        return None
    # Include only complete, user-authored statements before the question or output instruction.
    facts = []
    for statement in statements[:-1]:
        if not statement or re.search(r'哪|嗎|幾|怎麼|如何|只回|只給|請問', statement):
            break
        facts.append(statement)
    if not facts:
        return None
    return dict(本輪使用者更新=facts, 處理方式='先依本輪更新替換相衝突的舊條件，保留仍有效的限制。逐一排除違反現行條件的選項，再按使用者指定的格式回答。')


def feasibility_evidence(context):
    q = context['current_request']
    if (context.get('documents', {}).get('catalog') or len(q) > 1200
            or re.search(r'假設|舉例|翻譯|改寫|聽說|據說|如果|[「『“].+[」』”].*[？?]', q)
            or not re.search(r'能否[^。？?]{0,30}(?:運|送|搬|通過)', q)):
        return None
    # Keep the whole statement, including qualifications about operating status.
    statements = re.split(r'[。！？?\n]', q)
    ability, unknown = [], []
    for fact in statements[:-1]:
        if '能否' in fact or '只回' in fact:
            continue
        clauses = re.split(r'[，,；;]', fact)
        if any(re.search(r'(?:可|能)(?:讓|供|容納)|能載|可通過|能直接|能在.{1,12}運行', clause)
               and not re.search(r'是否|未必|不一定|不確定|可能|不能|不可|未能|無法|沒有說|尚未確認', clause)
               for clause in clauses):
            ability.append(fact)
        if re.search(r'是否.{1,12}(?:未查到|不明)|(?:淨寬|寬度|高度|尺寸).{0,4}(?:沒有紀錄|尚未量測|不詳)', fact):
            unknown.append(fact)
    if not ability and not unknown:
        return None
    focus = {}
    if unknown:
        focus['尚未核實的原話'] = unknown
        if any(re.search(r'(?:淨寬|寬度).{0,4}(?:沒有紀錄|尚未量測|不詳)', fact) for fact in unknown):
            focus['情況核對'] = '情況一：實際通道比物件寬。情況二：實際通道比物件窄。分別核對其他已知條件；不要自行挑選其中一種寬度。'
        elif any('是否開放' in fact for fact in unknown):
            focus['情況核對'] = '分開檢查今天有開放和今天未開放的情況，兩者都要考慮其他已知通道。不能把未查到開放狀態當成已關閉。'
        else:
            focus['情況核對'] = '將未知條件視為兩種可能，分別核對是否會改變最後結果。'
    elif ability:
        focus['通行能力的原話'] = ability
        focus['能力核對'] = '原文明說可供這件物品通過時，按該條件判斷。另核對有無明說的其他阻礙。'
    return focus


def short_label(context, draft):
    question = context['current_request']
    if (not isinstance(draft, str) or len(draft) > 2500 or len(question) > 1200
            or re.search(r'解釋|說明理由|列出步驟|翻譯|改寫|重述|複述|照抄|舉例|[\n"`]', question)):
        return None
    body = draft.strip()
    echoed, boundary, last = body.rpartition('\n')
    if boundary and len(echoed.strip()) >= 10 and question.endswith(echoed.strip()):
        body = last.strip()
    token = r'([\u4e00-\u9fffA-Za-z0-9]{1,16})'
    value = re.fullmatch(token + r'[。.!！]?', body)
    conclusion = False
    if not value and not re.search(r'如果|假如|也許|可能|不確定|取決於|僅供參考|[【\[?？]', body):
        last = re.split(r'[。\n]', body.rstrip('。！'))[-1].strip()
        value = re.fullmatch(r'(?:因此|所以)[，,]\s*(?:目前|現在)?(?:應走|應選擇|應選|應使用|應前往|答案是)' + token, last)
        conclusion = True
    if not value:
        return None
    label = value[1]
    if not conclusion:
        # The model must already have returned one complete value. These rules
        # only remove terminal punctuation; they never infer a label from facts.
        literal = '(?:「' + re.escape(label) + '」|『' + re.escape(label) + '』)'
        if re.fullmatch(r'(?:請)?只(?:回覆|回答|輸出|回)' + literal +
                        r'(?:但不附標點)?[。！]?', question):
            return label
        instruction = re.search(r'(?:^|(?<=[。！？?]))\s*(?:請)?只(?:回覆|回答|輸出|回|給)'
                                r'(?:一個|單一)標籤(?:[。！]|$)', question)
        if instruction:
            prefix = question[:instruction.start()]
            unquoted = re.sub(r'「[^」]*」|『[^』]*』|“[^”]*”', '', prefix)
            if (label in prefix and not re.search(r'解釋|說明|分析|討論', question)
                    and not re.search(r'[「『“]|'
                    r'(?:原文|證據|資料|引文|對話)[：:]', unquoted)):
                return label
    if conclusion and re.search(r'或者|或是|也可|以及|[或與及和]', label):
        return None
    choices = re.search(r'[。？！?]\s*只(?:回|給|回答|輸出)(「[^「」]{1,16}」(?:、「[^「」]{1,16}」){0,4}或「[^「」]{1,16}」)[。！]?$', question)
    if choices and not conclusion and label in re.findall(r'「([^「」]+)」', choices[1]):
        return label
    if not re.search(r'[。？！?]\s*只(?:回|給|回答|輸出)[\u4e00-\u9fff]{0,12}名稱[。！]?$', question):
        return None
    if label in question or any(r['role'] == 'user' and not r['truncated'] and label in r['content']
                                for r in context.get('recent_conversation', [])):
        return label
    return None
