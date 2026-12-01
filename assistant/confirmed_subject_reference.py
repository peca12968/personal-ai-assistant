"""Resolve a confirmed-record subject from explicit choices in the same conversation."""
import re

from .context import context_reset, current_message_only
from .named_topics import opening_title


_LABEL = r'「([^「」\x00-\x1f]{1,60})」'
_QUERY = re.compile(
    r'(?:請)?(?:查閱|查詢|查)?(?:那一份|那份|這一份|這份)(?:的)?'
    r'有哪些已確認的?(?:欄位|資料)[？?]'
    r'(?:知道是哪份就只列欄位名稱[；;](?:如果|若)對象還沒定案[，,]只問我指的是哪一份[。！!]?)?'
)
_PAIR = re.compile(
    r'(?:(?:今天|本次|這次|這回)(?:需要|想要|要|先)?|(?:請|先))?(?:核對|查閱|比較)'
    + _LABEL + r'(?:和|及|與|跟)' + _LABEL + r'(?:的(?:交接資料|已確認資料|確認紀錄|欄位))?[。！!]?',
)
_CHOICES = (
    re.compile(
        r'(?:先)?(?:確定|確認|選定)用' + _LABEL
        + r'[。；](?:接下來|待會)查(?:閱)?已確認(?:資料|紀錄)說[「『]那份[」』]時[，,]就是指這份[。！!]?',
    ),
    re.compile(r'(?:本次|這次)(?:查閱|核對)(?:已確認紀錄的)?對象(?:是|為|改為)' + _LABEL + r'[。！!]?'),
    re.compile(r'(?:改查|換查|改核對)' + _LABEL + r'的(?:已確認資料|確認紀錄|已確認欄位)[。！!]?'),
)
_PENDING = re.compile(
    r'(?:(?:兩份都先保留[，,])?(?:現在)?(?:還沒|尚未)決定(?:要)?查哪(?:一)?份'
    r'|(?:請)?撤回(?:剛才的|本次的)?(?:查閱|核對)對象)[。！!]?',
)
_BOUNDARY = re.compile(r'^(?:換個題目|換個問題|開始另一件事)[。，,：:！!]')
MAX_USER_MESSAGES = 512
MAX_MESSAGE_CHARS = 2048


def matches(request):
    return _QUERY.fullmatch(request) is not None


def _labels(match):
    return [label.strip() for label in match.groups()]


def _completed_reply(db, sid, mid, before, text, candidates, proposal, *, include_field_replies):
    from . import confirmed_answer_read as answers, confirmed_field_reference
    from .local_answer_receipts import checked_row, load_context

    selected = answers.selected_field(text, candidates)
    if selected is None:
        return None
    rows = db.execute('''SELECT r.answer_message_id, c.payload, p.id, prior.payload
        FROM answer_runs r JOIN answer_contexts c ON c.message_id=r.answer_message_id
        JOIN messages p ON p.id=(SELECT id FROM messages WHERE session_id=? AND id<? ORDER BY id DESC LIMIT 1)
        JOIN answer_contexts prior ON prior.message_id=p.id
        WHERE r.session_id=? AND r.user_message_id=? AND r.status='succeeded'
        AND r.answer_message_id<? AND p.role='assistant' LIMIT 2''',
        (sid, mid, sid, mid, before)).fetchall()
    if len(rows) != 1:
        return None
    answer_id, raw, parent_id, prior_raw = rows[0]
    try:
        current, prior = load_context(raw), load_context(prior_raw)
        if not isinstance(current, dict) or not isinstance(prior, dict):
            return None
        receipt = current.get(answers.FIELD)
        preceding = prior.get(answers.FIELD)
        plan = receipt.get('plan') if isinstance(receipt, dict) else None
        parent = preceding.get('plan') if isinstance(preceding, dict) else None
        if (not isinstance(plan, dict) or plan.get('parent') != parent_id or plan.get('subject') != selected
                or not isinstance(parent, dict)
                or parent.get('state') != 'choose_subject' or parent.get('choices') != candidates
                or not isinstance(parent.get('focus'), dict) or parent['focus'].get('proposal') != proposal):
            return None
        if plan.get('policy') == answers.NAMED_SUBJECT_POLICY:
            if parent.get('policy') not in answers.NAMED_CONTEXT_POLICIES:
                return None
        elif not include_field_replies or not confirmed_field_reference.continues(plan, parent):
            return None
        # Recheck the saved input and completed answer for both turns. The active
        # proposal is already known from this forward scan, so replay stays linear.
        checked_row(db, parent_id, prior, answers.MODE, answers.FIELD, answers.validate)
        checked_row(db, answer_id, current, answers.MODE, answers.FIELD, answers.validate)
    except (KeyError, TypeError, ValueError):
        return None
    return selected, {'answer': answer_id, 'clarification': parent_id}


def resolve(db, sid, before, *, include_replies=False, include_field_replies=False):
    """Read only explicit user decisions inside the original message window."""
    rows = db.execute('''SELECT id, substr(content,1,?), length(content) FROM messages
        WHERE session_id=? AND role='user' AND id<?
        AND NOT EXISTS (SELECT 1 FROM local_memory_messages l WHERE l.message_id=messages.id)
        ORDER BY id DESC LIMIT ?''', (MAX_MESSAGE_CHARS, sid, before, MAX_USER_MESSAGES)).fetchall()
    candidates = []
    subject = proposed = decided = None
    reply = None
    for mid, content, size in reversed(rows):
        text = content.strip()
        if (size > MAX_MESSAGE_CHARS or context_reset(text) or current_message_only(text)
                or opening_title(text) or _BOUNDARY.match(text)):
            candidates = []
            subject = proposed = decided = None
            reply = None
            continue
        if pair := _PAIR.fullmatch(text):
            names = _labels(pair)
            if all(names) and names[0] != names[1]:
                subject, proposed, decided = None, mid, None
                candidates = names
                reply = None
            continue
        if _PENDING.fullmatch(text):
            subject, decided = None, mid
            reply = None
            continue
        for pattern in _CHOICES:
            if (choice := pattern.fullmatch(text)) and (name := _labels(choice)[0]):
                if name not in candidates:
                    candidates, proposed = [], None
                subject, decided = name, mid
                reply = None
                break
        else:
            if include_replies and candidates and (completed := _completed_reply(
                    db, sid, mid, before, text, candidates, proposed, include_field_replies=include_field_replies)):
                subject, reply = completed
                decided = mid
    focus = {'subject': subject, 'candidates': candidates, 'proposal': proposed, 'decision': decided}
    if include_replies:
        focus['reply'] = reply
    return focus
