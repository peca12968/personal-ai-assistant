"""Read a file at the GitHub commit selected from a verified chat list."""
import re

from . import github_public, github_review, github_source, local_answer_receipts, web_tool_task


MODE = 'public_github_source_from_list'
FIELD = 'github_public_source_from_list'
_VERB = r'(?:請)?(?:查閱|查看|讀取)'
_ORDINAL = r'[ \t]*(?P<rank>[1-5一二兩三四五])[ \t]*筆[ \t]*'
_ADJACENT = re.compile(rf'^{_VERB}剛列出的第{_ORDINAL}GitHub[ \t]*提交[ \t]*', re.I)
_NAMED = re.compile(rf'^從[ \t]*GitHub[ \t]*清單[ \t]*#(?P<id>[1-9][0-9]{{0,18}})[ \t]*{_VERB}第{_ORDINAL}提交[ \t]*', re.I)
_INVALID = '原文與保存的 GitHub 清單來源不符。'


def request(question):
    if not isinstance(question, str) or len(question) > 360:
        return None
    question = question.strip()
    match = _ADJACENT.match(question) or _NAMED.match(question)
    if match is None:
        return None
    ident = match.groupdict().get('id')
    source_id = int(ident) if ident else None
    if source_id is not None and source_id >= 2**63:
        return None
    rank = match['rank']
    rank = int(rank) if rank.isascii() else '一二三四五'.index(rank.replace('兩', '二')) + 1
    fields = github_source.requested_source(f'查閱 GitHub 提交 {"a" * 40} ' + question[match.end():])
    if fields is None:
        return None
    del fields['commit']
    return source_id, rank, fields


def resolve(db, sid, question, *, before):
    parsed = request(question)
    if parsed is None:
        raise ValueError('GitHub 清單查閱格式不符。')
    source_id, rank, fields = parsed
    row = db.execute('''SELECT m.id,m.role,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END
        FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        WHERE m.session_id=? AND (? IS NULL OR m.id<?) AND (? IS NULL OR m.id=?) ORDER BY m.id DESC LIMIT 1''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, before, before, source_id, source_id)).fetchone()
    if row is None or row[1] != 'assistant' or row[2] is None:
        raise ValueError('請先列出 GitHub 提交，或指定同一對話中的 GitHub 清單編號。')
    context = local_answer_receipts.load_context(row[2])
    if not isinstance(context, dict):
        raise ValueError('請先列出 GitHub 提交，或指定同一對話中的 GitHub 清單編號。')
    mode = context.get('response_mode')
    if mode == github_public.MODE:
        commits = github_public.saved_commits(db, row[0], context)
    elif mode == github_review.MODE:
        commits = github_review.saved_commits(db, row[0], context)
    else:
        listing = web_tool_task.saved_lookup(db, row[0], context, github_public.requested_count)
        if listing is None:
            raise ValueError('請先列出 GitHub 提交，或指定同一對話中的 GitHub 清單編號。')
        commits = [item['commit'] for item in listing['commits']]
    if commits is None:
        raise ValueError(_INVALID)
    if rank > len(commits):
        raise ValueError(f'這份 GitHub 清單共有 {len(commits)} 筆，請選擇清單中的提交。')
    return row[0], {'commit': commits[rank - 1], **fields}


def evaluate(plan):
    parsed = (request(plan['request']) if isinstance(plan, dict)
              and set(plan) == {'request', 'message_id', 'source'} else None)
    if (parsed is None or type(plan['message_id']) is not int or not 1 <= plan['message_id'] < 2**63
            or (parsed[0] is not None and plan['message_id'] != parsed[0]) or not isinstance(src := plan['source'], dict)
            or 'request' in src
            or any(type(src.get(key)) is not type(value) or src[key] != value for key, value in parsed[2].items())):
        raise ValueError(_INVALID)
    path, start, end = src['path'], src['start'], src['end']
    span = str(start) if start == end else f'{start}–{end}'
    canonical = f'查閱 GitHub 提交 {src.get("commit")} 的「{path}」第 {span} 行。'
    source_answer, _ = github_source.evaluate({**src, 'request': canonical})
    output = f'GitHub 提交清單 #{plan["message_id"]} 第 {parsed[1]} 筆\n{source_answer}'
    return output, {'plan': plan, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError(_INVALID)
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or receipt['plan']['request'] != question:
        raise ValueError(_INVALID)
    return receipt


def validate_origin(db, sid, user_message_id, plan):
    mid, selected = resolve(db, sid, plan['request'], before=user_message_id)
    if mid != plan['message_id'] or any(plan['source'].get(key) != value for key, value in selected.items()):
        raise ValueError(_INVALID)


def read(store, mid):
    return local_answer_receipts.read(store, mid, MODE, FIELD, validate, validate_origin=validate_origin)


def saved_source(db, mid, context):
    try:
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate, validate_origin=validate_origin)
    except ValueError:
        return None
    plan = receipt['plan']
    return plan['message_id'], {key: plan['source'][key] for key in ('commit', 'path', 'start', 'end')}
