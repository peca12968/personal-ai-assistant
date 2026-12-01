"""Recall named work from exact user-message segments and saved joint handoffs."""
import re

from . import named_topics
from .context import context_reset, current_message_only
from .goal_guidance_sources import standalone_clauses


FIELD = 'scoped_named_topics'
MAX_TOPICS = 4
MAX_ID = 2**63 - 1
_REVISION_LOOKBACK = 64
_REVISION_START = re.compile(r'^(?:(?P<explicit>更正|修正)[：:，,]\s*)?「(?P<title>[^「」\r\n]{2,48})」(?P<details>.+)$')
_REPLACEMENT = re.compile(r'更正為|修正為|改成|改為')
_RESUME_PAIR = re.compile(r'(?:請)?(?:更新|重述|重新整理)(?:剛才|先前|之前)(?:的)?(?:兩件|兩份)(?:的)?(?:交接|交付)說明')
_BEFORE_RESUME = re.compile(r'\s*' + _RESUME_PAIR.pattern)
_NONCURRENT_REVISION = re.compile(r'假設|例如|舉例|只是提案|引用如下|如果可以')
SOURCE_GUIDANCE = (
    '\nscoped_named_topics依本輪各段的完整話題名稱列出已核對的使用者原話。'
    '每個topics項目的sources只屬於同一個話題。依保存順序套用正式修訂，其餘欄位沿用該話題的有效資料。'
    '依本輪request_scopes的範圍套用這次修訂；不同話題的值各自讀取。'
    '合併交付及格式以本輪原話為準。'
)
GUIDANCE = SOURCE_GUIDANCE + (
    '使用者要求缺欄先問時，只回一個問題，'
    '例如請補上「範例工作」的「份數」。用實際的工作名稱與欄名。資料齊全後再交付原格式。'
)
REVISION_GUIDANCE = SOURCE_GUIDANCE + (
    '\norigin_request保存先前兩件工作的交接要求。revision_title是本輪明確更正的唯一工作。'
    '更新該工作的指定條件及依賴該條件的交接，保留它的其他條件與另一件工作的資料。'
    'bound_replies標明已保存補答的工作、欄位與原值。已提供的編號可供核對，仍未完成的步驟按來源保留。'
    '用原要求說明兩件現在可以交的內容及仍需等的條件。'
)


def _segments(text):
    if named_topics._cue(text) is None:
        return []
    clauses = standalone_clauses(text)
    openings = [(start, cue) for start, _, question in clauses
                if not question and (cue := named_topics._cue(text[start:]))]
    if not openings or openings[0][0] != len(text) - len(text.lstrip()):
        return []
    return [(start, openings[index + 1][0] if index + 1 < len(openings) else len(text),
             cue['title'], bool(cue['open'])) for index, (start, cue) in enumerate(openings)]


def _requests(question):
    if named_topics.return_title(question) is None:
        return []
    spans = _segments(question)
    if len(spans) > MAX_TOPICS or any(opening for _, _, _, opening in spans):
        return []
    return [{'title': title, 'start': start, 'end': end, 'content': question[start:end]}
            for start, end, title, _ in spans]


def _add(group, mid, content, start, end):
    group['size'] += end - start
    if (group['size'] > named_topics.MAX_SOURCE_CHARS
            or len(group['sources']) >= named_topics.MAX_SOURCE_MESSAGES):
        group['incomplete'] = True
    elif content[start:end].strip():
        group['sources'].append({'message_id': mid, 'start': start, 'end': end, 'content': content[start:end]})


def _status(group):
    if not group['anchors']:
        return 'not_found'
    if group['anchors'] > 1 or group['orphan']:
        return 'ambiguous'
    return 'source_limit' if group['incomplete'] else 'found'


def _revision_title(question):
    if not isinstance(question, str) or len(question) > 1200:
        return None
    if context_reset(question) or current_message_only(question) or _NONCURRENT_REVISION.search(question):
        return None
    clauses = standalone_clauses(question, comma_before=_BEFORE_RESUME)
    if len(clauses) < 2 or any(inquiry for _, _, inquiry in clauses) or not _RESUME_PAIR.fullmatch(clauses[-1][1]):
        return None
    start = _REVISION_START.fullmatch(clauses[0][1])
    if (not start or not start['explicit'] and not _REPLACEMENT.search(start['details'])
            or any(_REVISION_START.fullmatch(clause) or clause.startswith(('更正', '修正', '回到', '話題：'))
                   for _, clause, _ in clauses[1:-1])):
        return None
    return start['title']


def _prior_handoff(db, sid, title, before):
    from . import scoped_handoff_reply, scoped_handoff_table
    from .local_answer_receipts import load_context

    rows = db.execute('''WITH recent AS (
        SELECT id,content FROM messages WHERE session_id=? AND id<? AND role='assistant'
        ORDER BY id DESC LIMIT ?)
        SELECT recent.id,recent.content,u.content,c.payload,r.context_json FROM recent
        JOIN answer_runs r ON r.answer_message_id=recent.id AND r.session_id=? AND r.status='succeeded'
        JOIN messages u ON u.id=r.user_message_id AND u.session_id=r.session_id AND u.role='user' AND u.id<recent.id
        JOIN answer_contexts c ON c.message_id=recent.id
        WHERE instr(c.payload, '"scoped_named_topics"') OR instr(c.payload, '"scoped_handoff_reply"')
        ORDER BY recent.id DESC''', (sid, before, _REVISION_LOOKBACK, sid))
    for mid, answer, request, raw, original in rows:
        context = load_context(raw)
        started = load_context(original)
        if (not isinstance(context, dict) or not isinstance(started, dict) or context.get('current_request') != request):
            continue
        if context.get('answer_origin') != 'model':
            if (context.get(scoped_handoff_table.FIELD) is not True
                    or scoped_handoff_table.pending_target(context) is not None):
                continue
            scoped_handoff_table.validate_saved(db, mid, context)
        scope = context.get(FIELD)
        if isinstance(scope, dict) and started.get(FIELD) == scope and source_texts(request, scope) is not None:
            opening = scope.get('origin_request', request)
        else:
            continuation = context.get(scoped_handoff_reply.FIELD)
            if (started.get(scoped_handoff_reply.FIELD) != continuation
                    or scoped_handoff_reply.source_texts(request, continuation) is None
                    or scoped_handoff_reply.next_question(context) is not None):
                continue
            scope = continuation['scope']
            prior = continuation.get('opening', continuation['parent'])
            opening = scope.get('origin_request', prior['request'])
        names = [item['title'] for item in scope['topics']]
        if title not in names:
            continue
        if len(names) != 2 or len(_requests(opening)) < 2:
            return None
        labels = re.compile('|'.join(re.escape(name) for name in sorted(names, key=len, reverse=True)))
        if set(labels.findall(answer)) != set(names):
            return None
        return mid, opening
    return None


def _capture_revision(db, sid, title, before):
    from . import scoped_handoff_reply

    if not (parent := _prior_handoff(db, sid, title, before)):
        return None
    mid, opening = parent
    for (text,) in db.execute("SELECT content FROM messages WHERE session_id=? AND role='user' AND id>? AND id<?",
                              (sid, mid, before)):
        if context_reset(text) or current_message_only(text) or text.lstrip().startswith(('更正', '修正')):
            return None
    if (scope := capture(db, sid, opening, before)) is None or any(topic['status'] != 'found' for topic in scope['topics']):
        return None
    selected = {source['message_id']: topic['title'] for topic in scope['topics'] for source in topic['sources']}
    replies = scoped_handoff_reply.settled_replies(db, sid, min(selected), before) if selected else {}
    bound = [{'message_id': key, **reply} for key, reply in sorted(replies.items()) if selected.get(key) == reply['title']]
    return {**scope, 'version': 2, 'origin_request': opening, 'parent_answer_id': mid, 'revision_title': title,
            'bound_replies': bound}


def _settled_revisions(db, sid, first, before):
    from .local_answer_receipts import load_context

    rows = db.execute('''SELECT u.id,u.content,r.context_json FROM answer_runs r
        JOIN messages u ON u.id=r.user_message_id AND u.session_id=r.session_id AND u.role='user'
        WHERE r.session_id=? AND r.status='succeeded' AND u.id>=? AND u.id<? AND r.answer_message_id<?
        AND instr(r.context_json,'"revision_title"')''', (sid, first, before, before))
    result = {}
    for mid, content, raw in rows:
        context = load_context(raw)
        scope = context.get(FIELD) if isinstance(context, dict) else None
        if isinstance(scope, dict) and scope.get('version') == 2 and source_texts(content, scope) is not None:
            result[mid] = scope['revision_title']
    return result


def capture(db, sid, question, before, *, after_handoff=None):
    from . import scoped_handoff_reply

    requests = _requests(question)
    if not requests:
        title = _revision_title(question)
        return _capture_revision(db, sid, title, before) if title else None
    groups = {row['title']: {'anchors': 0, 'orphan': False, 'incomplete': False, 'size': 0, 'sources': []}
              for row in requests}
    history, limited = named_topics._user_rows(db, sid, before - 1, None)
    if after_handoff is not None:
        history = [row for row in history if row[0] > after_handoff]
    targets = scoped_handoff_reply.settled_targets(db, sid, history[0][0], before) if history else {}
    if history:
        targets.update(_settled_revisions(db, sid, history[0][0], before))
    active = None
    saw_mixed_scope = False
    for mid, content, truncated in history:
        if current_message_only(content) or context_reset(content):
            active = None
            continue
        if truncated:
            if active is not None:
                active['incomplete'] = True
            if (cue := named_topics._cue(content)) and cue['title'] in groups:
                groups[cue['title']]['incomplete'] = True
            active = None
            continue
        if mid in targets:
            group = groups.get(targets[mid])
            if group is not None and group['anchors']:
                _add(group, mid, content, 0, len(content))
            continue
        segments = _segments(content)
        if segments:
            for start, end, title, opening in segments:
                active = groups.get(title)
                if active is None:
                    continue
                saw_mixed_scope |= len(segments) > 1
                if opening:
                    active['anchors'] += 1
                elif not active['anchors']:
                    active['orphan'] = True
                if active['anchors']:
                    _add(active, mid, content, start, end)
        elif named_topics._cue(content) or named_topics._OTHER_BOUNDARY.match(content.lstrip()):
            active = None
        elif active is not None and active['anchors']:
            _add(active, mid, content, 0, len(content))
    if len(requests) == 1 and not saw_mixed_scope:
        return None
    topics = []
    for title, group in groups.items():
        status = _status(group)
        topics.append({'title': title, 'status': status, 'sources': group['sources'] if status == 'found' else []})
    scope = {'version': 1, 'request_scopes': requests, 'topics': topics,
             'scanned_user_messages': len(history), 'history_limited': limited}
    if after_handoff is not None:
        scope['after_handoff'] = after_handoff
    return scope


def reference(store, sid, question, tail, exclude_id=None):
    if not (_requests(question) or _revision_title(question)):
        return None
    before = exclude_id or (tail['message_id'] + 1 if tail else 1)
    with store.connect() as db:
        return capture(db, sid, question, before)


def source_texts(question, snapshot):
    if not isinstance(snapshot, dict):
        return None
    if snapshot.get('version') == 2:
        from . import scoped_handoff_reply

        title = _revision_title(question)
        opening = snapshot.get('origin_request')
        mid = snapshot.get('parent_answer_id')
        if (not title or title != snapshot.get('revision_title') or not isinstance(opening, str)
                or type(mid) is not int or not 0 < mid < MAX_ID):
            return None
        texts = source_texts(opening, {**snapshot, 'version': 1})
        if texts is None or title not in {row['title'] for row in snapshot['topics']}:
            return None
        replies = snapshot.get('bound_replies')
        if not isinstance(replies, list) or not all(isinstance(reply, dict) for reply in replies):
            return None
        originals = {(topic['title'], row['message_id']): row['content']
                     for topic in snapshot['topics'] for row in topic['sources'] if type(row.get('message_id')) is int}
        for reply in replies:
            field, value = reply.get('field'), reply.get('reply')
            if (not isinstance(field, str) or not isinstance(value, str) or not isinstance(reply.get('title'), str)
                    or type(reply.get('message_id')) is not int
                    or (original := originals.get((reply['title'], reply['message_id']))) is None
                    or scoped_handoff_reply._target_value(original, reply['title'], field) != value):
                return None
        return [opening, *texts]
    if snapshot.get('version') != 1:
        return None
    requests = _requests(question)
    if not requests or requests != snapshot.get('request_scopes'):
        return None
    topics = snapshot.get('topics')
    if (not isinstance(topics, list) or not all(isinstance(topic, dict) for topic in topics)
            or [topic.get('title') for topic in topics] != list(dict.fromkeys(row['title'] for row in requests))):
        return None
    texts = []
    for topic in topics:
        sources = topic.get('sources')
        if (topic.get('status') not in named_topics._STATUS or not isinstance(sources, list)
                or len(sources) > named_topics.MAX_SOURCE_MESSAGES
                or any(not isinstance(row, dict) or not isinstance(row.get('content'), str) for row in sources)
                or sum(len(row['content']) for row in sources) > named_topics.MAX_SOURCE_CHARS):
            return None
        texts.extend(row['content'] for row in sources)
    return texts


def validate_origin(db, sid, uid, context):
    if type(uid) is not int or not 1 <= uid <= MAX_ID:
        raise ValueError('分段工作來源的提問編號不符。')
    after_handoff = context[FIELD].get('after_handoff')
    if after_handoff is not None:
        from .scoped_handoff_table import batch_boundary, possible_opening

        if (not possible_opening(context['current_request'])
                or type(after_handoff) is not int or after_handoff != batch_boundary(db, sid, uid)):
            raise ValueError('分段交接的批次起點已變更。')
    observed = capture(db, sid, context['current_request'], uid, after_handoff=after_handoff)
    if observed is None or context[FIELD] != observed:
        raise ValueError('同一則訊息內的工作範圍與保存的原話不符。')


def validate_saved(db, mid, context):
    from .local_answer_receipts import load_context

    rows = db.execute('''SELECT m.session_id,m.role,u.id,u.content,u.role,u.session_id,r.status,r.session_id,r.context_json
        FROM answer_runs r JOIN messages m ON m.id=r.answer_message_id
        JOIN messages u ON u.id=r.user_message_id WHERE m.id=? LIMIT 2''', (mid,)).fetchall()
    if len(rows) != 1:
        raise ValueError('分段工作來源缺少原回答流程。')
    sid, role, uid, question, user_role, user_sid, state, run_sid, raw = rows[0]
    initial = load_context(raw)
    if (role != 'assistant' or user_role != 'user' or state != 'succeeded' or not sid == user_sid == run_sid
            or uid >= mid or context.get('current_request') != question or not isinstance(initial, dict)
            or initial.get(FIELD) != context.get(FIELD)):
        raise ValueError('分段工作來源與原提問紀錄不符。')
    validate_origin(db, sid, uid, context)
