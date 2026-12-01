"""Source notes for local chat when the user is assembling an equipment repair report."""
import re


_OPEN = re.compile(r'^(?:(?:我要|我想|我需要|我想要|幫我|請幫我)報修|(?:請)?(?:幫我)?整理(?:一份)?報修(?:資料|單))')
_FIELD = re.compile(r'(?:維修|報修)(?:工?單|表)(?:還缺|缺少|尚缺|必填)([\u3400-\u9fff]{2,16})(?=[，,。；;]|$)')
_FIELD_NAME = re.compile(r'(?:教室|(?:設備)?(?:位置|地點)|樓層|所在樓層|(?:資產|設備|機身)(?:標籤|編號)|發生時間|聯絡方式)')
_ASK = re.compile(r'[，,。；;](?:請)?先(?:只)?問(?:我)?(?P<target>缺的那一項|這一?項|[\u3400-\u9fff]{2,12}?)(?:就好|就行)?[。！!]?\s*$')
_SUMMARY = re.compile(r'(?:報修(?:交接)?摘要|(?:交給|交由|給)維修人員的(?:報修)?摘要)')
_GUESS = re.compile(r'我(?:原先|原本|原)?(?:以為|懷疑|猜)|可能是|(?:是|只是)我的猜測')
_ACTION = re.compile(r'^(?:我(?:們)?|已經|已|也|試著){0,3}(?:換過|清過|重開過|擦過|試過|重新啟動|更換過|清潔過)')
_WITHDRAW = re.compile(r'(?:更正[，,])?(?:([\u3400-\u9fff]{2,24})只是(?:別人|我)的猜測[，,]請把這個猜測拿掉'
                       r'|([\u3400-\u9fff]{2,24})這個推測(?:不用|不要)寫進去)')


def _pending_field(text):
    fields = list(_FIELD.finditer(text))
    if len(fields) != 1 or not _FIELD_NAME.fullmatch(fields[0][1]):
        return None
    field = fields[0][1]
    suffix = text[fields[0].end():]
    ask = _ASK.search(suffix)
    if (ask and (ask['target'] in ('缺的那一項', '這項', '這一項') or field.endswith(ask['target']))
            and re.fullmatch(r'(?:[，,。](?:我)?(?:還沒|尚未)(?:告訴你|給你?|提供))?', suffix[:ask.start()])):
        return field
    return None


def _report_start(text):
    if len(text) > 1800 or not _OPEN.match(text):
        return False
    without_codes = re.sub(r'「[A-Za-z0-9_-]{1,32}」', '', text)
    return not re.search(r'如果要報修|例如|假設|[「」『』“”"`]|\n>|翻譯', without_codes)


def _source_body(notes, field, value, guesses=()):
    retained = notes['報修與現象原話'] + notes['已試方法及結果原話'] + list(guesses)
    if any(re.search(r'不要|不用寫|勿|別寫|保密|不公開|內部|不外傳|只供|請|幫我|另[件一]|只寫|不得|先問',
                     clause) for clause in retained):
        return None
    lines = [field + '：' + value, '設備與現象：' + '。'.join(notes['報修與現象原話']) + '。',
             '已試處理及結果：' + '。'.join(notes['已試方法及結果原話']) + '。']
    if guesses:
        lines.append('未驗證的推測：' + '。'.join(guesses) + '。')
    return '\n'.join(lines)


def _withdrawn_summary(notes, field, question):
    """Only construct a handoff when an isolated hypothesis is explicitly withdrawn."""
    parts = question.rstrip('。').split('。')
    if len(parts) != 3 or not re.fullmatch(r'(?:給我可以交給維修人員的摘要|請整理成報修摘要)', parts[2]):
        return None
    removal = _WITHDRAW.fullmatch(parts[1])
    if not removal or not field.endswith(('編號', '標籤')):
        return None
    value = re.fullmatch(r'(?:' + re.escape(field) + '|' + field[-2:] + r')(?:是|為|[：:])?\s*'
                         r'([A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*)', parts[0])
    guesses = notes['未驗證的推測原話']
    if not value or len(guesses) != 1:
        return None
    subject = removal[1] or removal[2]
    # A standalone guess can be removed without deleting an observed fact.
    pure = re.fullmatch(r'我(?:原先|原本|原)?(?:以為|懷疑|猜)([^，,；;。]+)(?:[，,](?:但沒證據|這只是猜測|尚未確認))?', guesses[0])
    if not pure or subject not in pure[1]:
        return None
    retained = notes['報修與現象原話'] + notes['已試方法及結果原話']
    if any(subject in clause for clause in retained):
        return None
    return _source_body(notes, field, value[1])


def _pair(user, reply):
    return (user.get('role') == 'user' and reply.get('role') == 'assistant'
            and all(row.get('truncated') is False and type(row.get('message_id')) is int for row in (user, reply))
            and 0 < user['message_id'] < reply['message_id'])


def _history_tail(context, reply, retry_user_id):
    tail = context.get('conversation_tail') or {}
    if tail.get('role') == 'assistant':
        return tail.get('message_id') == reply['message_id']
    attempts = context.get('answer_attempts') or []
    if not attempts or tail.get('role') != 'user':
        return False
    latest = attempts[0]
    if retry_user_id is None:
        retry = context.get('retry_of') or {}
        if (retry.get('run_id') != latest['id'] or retry.get('previous_status') != latest['status']
                or retry.get('uses_current_references') is not True):
            return False
        retry_user_id = latest['user_message_id']
    return (latest.get('status') in ('failed', 'cancelled', 'interrupted') and not latest.get('answer_message_id')
            and type(retry_user_id) is int and retry_user_id > reply['message_id']
            and latest.get('user_message_id') == tail.get('message_id') == retry_user_id)


def reference(context, *, retry_user_id=None):
    question = context['current_request']
    if (len(question) > 1800 or context.get('image_inputs')
            or any(context.get('documents', {}).values())):
        return None

    if _report_start(question):
        field = _pending_field(question)
        if field:
            return {'待補欄位': field, '本輪工作': '請用一句完整的繁體中文問句向使用者索取這項資料。只問這一項。'}
        return None

    if not _SUMMARY.search(question) or not re.search(r'(?:請|幫我|給我).*摘要', question):
        return None
    rows = context.get('recent_conversation', [])
    if len(rows) < 2:
        return None
    user, reply = rows[-2:]
    if (not _pair(user, reply) or not _history_tail(context, reply, retry_user_id)
            or re.search(r'另一[台件]|另件|不要整理|不用整理|不要更新|翻譯|「[^」]*摘要', question)):
        return None
    previous = None
    if not _report_start(user['content']):
        if (len(rows) < 4 or not re.match(r'^更正[，,]', question) or '更新報修摘要' not in question
                or not _SUMMARY.search(user['content'])
                or re.search(r'另[件一]|換個話題|別台|不用前文|翻譯', user['content'])):
            return None
        previous = user
        user, earlier_reply = rows[-4:-2]
        if (not _pair(user, earlier_reply) or earlier_reply['message_id'] >= previous['message_id']
                or not _report_start(user['content'])):
            return None
    start = user['content']
    field = _pending_field(start)
    if not field:
        return None
    # The introduction and field request are part of the saved user message.
    # Take the free-form issue description in between, preserving clause wording.
    facts = _FIELD.split(start, maxsplit=1)[0]
    clauses = [part.strip() for part in re.split(r'[。；;\n]', facts) if part.strip()]
    notes = {'來源訊息': user['message_id'], '報修與現象原話': [], '已試方法及結果原話': [], '未驗證的推測原話': []}
    for clause in clauses:
        if _GUESS.search(clause):
            notes['未驗證的推測原話'].append(clause)
        elif _ACTION.match(clause) and not re.search(r'也許|不確定|如果|是否|可能|打算|還沒|聽說', clause):
            notes['已試方法及結果原話'].append(clause)
        elif not re.fullmatch(r'(?:請)?(?:幫我)?整理(?:一份)?報修(?:資料|單)', clause):
            notes['報修與現象原話'].append(clause)
    if not notes['報修與現象原話'] or not notes['已試方法及結果原話']:
        return None
    if previous is not None:
        notes['前次補充來源訊息'] = previous['message_id']
        notes['前次補充原話'] = previous['content']
        notes['原先報稱的處理（依最新更正核對）'] = notes.pop('已試方法及結果原話')
    elif approved := _withdrawn_summary(notes, field, question):
        return {'來源訊息': user['message_id'], '已依使用者撤回保留的報修正文': approved,
                '本輪工作': '直接交付這份報修正文。'}
    notes['前一輪待補欄位'] = field
    notes['本輪使用者原話'] = question
    notes['交件要求'] = ('直接寫維修人員能讀懂的完整摘要。報修物件、地點或編號、現象、實際試過的方法和結果都要保留。'
                     '推測只能列為未證實，使用者要撤去的推測就略去。不要自行補做檢查或加建議。')
    return notes


def deliver(context, draft):
    saved = context.get('repair_handoff')
    if not isinstance(saved, dict) or reference(context) != saved:
        return draft
    if body := saved.get('已依使用者撤回保留的報修正文'):
        expected = [line.removesuffix('。') for line in body.splitlines()]
        actual = [line.strip().removesuffix('。') for line in draft.splitlines()]
        if actual == expected:
            return draft
        return body
    if saved.get('前一輪待補欄位') in ('樓層', '所在樓層'):
        floor = re.match(r'^在([一二三四五六七八九十]{1,3}|[1-9][0-9]?)樓[。；;]', context['current_request'])
        if floor and draft.count('樓') == 1:
            wrong = '在樓' + floor[1]
            if draft.startswith(wrong) and draft[len(wrong):len(wrong) + 1] in ('，', ',', '。'):
                return '在' + floor[1] + '樓' + draft[len(wrong):]
        # A retry may echo the old question instead of using the supplied floor.
        # Reconstruct only the requested full handoff from the verified user notes.
        previous = context['recent_conversation'][-1]['content']
        if (floor and '前次補充原話' not in saved and floor[1] + '樓' not in draft
                and draft.strip().rstrip('。') == previous.strip().rstrip('。')
                and re.fullmatch(r'請(?:給我可交給維修人員的摘要|整理成報修摘要)'
                                 r'(?:[，,]保留(?:處理結果|已試方法)(?:[和與及]未驗證的推測)?)?[。]?',
                                 context['current_request'][floor.end():])):
            body = _source_body(saved, saved['前一輪待補欄位'], floor[1] + '樓', saved['未驗證的推測原話'])
            if body:
                return body
    if field := saved.get('待補欄位'):
        target = re.escape(field) + r'(?:名稱|號碼|上的編號)?'
        if not re.fullmatch(r'(?:請(?:您)?(?:提供|告知|告訴我)(?:這台設備的)?' + target
                            + r'|請問(?:這台設備的)?' + target + r'是(?:什麼|多少|哪裡))[。？?]?', draft):
            return '請提供' + field + '。'
    if (r'\n' in draft and '\n' not in draft and len(draft) <= 2000
            and not re.search(r'JSON|反斜線|字面|一行|單行|不要換行|程式碼|照抄', context['current_request'], re.I)
            and all(r'\n' not in text for text in (context['current_request'],
                    *(row['content'] for row in context.get('recent_conversation', []) if row['role'] == 'user')))):
        # Some drafts spell line breaks between report fields as two characters.
        rows = re.split(r'[ \t]*\\n', draft)
        fields = r'(?:設備位置|報修物件|現象|問題描述|已試方法|未證實推測|原因尚待確認|資產標籤)[：:]'
        if 2 <= len(rows) <= 8 and all(re.match(fields, row) for row in rows):
            return '\n'.join(rows)
    return draft


def previous_reply_topic(context):
    """Exclude an observed off-topic model preface only from manual-topic detection."""
    saved = context.get('repair_handoff')
    if not isinstance(saved, dict) or '來源訊息' not in saved or reference(context) != saved:
        return None, None
    user, reply = context['recent_conversation'][-2:]
    if user['message_id'] != saved['來源訊息']:
        return None, None
    prefixes = ('沿用開放權重，在線學習，在本機訓練我的版本。',
                '沿用開放權重，在線學習本機版本，本機訓練我的版本。')
    for prefix in prefixes:
        if reply['content'].startswith(prefix):
            return reply, reply['content'][len(prefix):]
    return None, None
