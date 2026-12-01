"""Bind a model's historical and current selections to literal numbered chat records."""
import json
import re


SCOPE = 'web_closing_evidence_v1'
FIELD = 'closing_evidence'
SELECTION = 'closing_evidence_selection'
METHOD = SCOPE
BINDING_ERROR = '結案與現行的答案無法核對到本輪指定的對話紀錄。'
GRAMMAR = 'root ::= "[[" digit "," digit "],[" digit "," digit "]]"\ndigit ::= [0-9]'
MAX_REPLY_TOKENS = 112
MAX_RECORDS = 9
MAX_RECORD_BYTES = 4096
GUIDANCE = (
    '依要求分別找指定工作真正結案時的實際採用、目前的正式預設。先核對對象、欄位、時點，晚來的新預設不可當結案值。'
    '僅找到提案、開案或安排中，不能當成已結案；結案明說無採用則引用該句，範例和考慮都不算。'
    '不同時間相同原字也各選自己的紀錄。後來明確更正「當時實際使用」只修正該次歷史。'
    '回 JSON [[結案紀錄,值序號],[現行紀錄,值序號]]。值序號從該句「」內由前往後數。'
    '有明確無值紀錄用 [紀錄,0]；找不到權威紀錄用 [0,0]。'
    '如果同一對象的現行預設被正式撤回且尚無新版，現行填[撤回的紀錄編號,0]。'
    '單純未核准、其他對象的撤回不算，確無可引用原話才填[0,0]。'
)
_CONTRACT = re.compile(
    r'(?P<query>[^\r\n]{1,480}[。！？?])[ \t\r\n]*'
    r'(?:請)?只(?:回|交|輸出)(?:單行|一行)[ \t]+JSON[，,][ \t]*鍵依序為「結案」(?:、|與|及|和)?「現行」'
    r'[，,][ \t]*各自填[ \t]*\[設定原文[，,][ \t]*紀錄編號\][。.]'
    r'[ \t]*紀錄明確說沒有採用或已撤回時[，,][ \t]*值填[ \t]+null[ \t]+並引用該則[。.]'
    r'[ \t]*沒有可確認的紀錄時[，,][ \t]*值和編號都填[ \t]+null[。.]?', re.I
)
_LOOKUP = re.compile(r'^(?:我要|我想|我在|請|幫我|替我)?(?:查|核對|比對|比較|回顧|回查)')
_PAST = re.compile(r'結案|已完成|封存|上回|前一回|前一場|上一輪|首輪|當年')
_LIST_LOOKUP = re.compile(r'(?:請)?(?:把|將).+(?:列出|寫出)(?:來)?[。！？?]')
_CURRENT = re.compile(r'目前|現在|當前|如今|現行|今天|長期')
_RECORD = re.compile(r'紀錄[ \t]*(?P<number>[1-9])[ \t]*(?:[·：:])[ \t]*\S[^\r\n]*')
_QUOTE = re.compile(r'「([^「」\r\n]{1,100})」')
_PICK = re.compile(r'\[\[([0-9]),([0-9])\],\[([0-9]),([0-9])\]\]')
_KEYS = ('結案', '現行')


def request(question):
    match = _CONTRACT.fullmatch(question) if isinstance(question, str) and len(question) <= 800 else None
    if match:
        query = match['query']
        if ('<|' not in query and (_LOOKUP.match(query) or _LIST_LOOKUP.fullmatch(query))
                and _PAST.search(query) and _CURRENT.search(query)):
            return query
    return None


def capture(db, sid, question, before):
    query = request(question)
    if query is None:
        return None
    rows = db.execute('''SELECT id, CASE WHEN length(CAST(content AS BLOB))<=? THEN content END
        FROM messages WHERE session_id=? AND role='user' AND id<?
          AND id NOT IN (SELECT message_id FROM local_memory_messages)
        ORDER BY id DESC LIMIT ?''', (MAX_RECORD_BYTES, sid, before, MAX_RECORDS)).fetchall()
    sources = []
    for mid, text in rows:
        match = _RECORD.fullmatch(text) if text is not None else None
        if match is None or '<|' in text:
            return None
        quotes = len(_QUOTE.findall(text))
        if not (quotes == text.count('「') == text.count('」') <= 9):
            return None
        number = int(match['number'])
        if sources and number != sources[-1]['number'] - 1:
            return None
        sources.append({'number': number, 'id': mid, 'text': text})
        if number == 1:
            return {'request': question, 'query': query, 'records': sources[::-1]}
    return None


def validate_origin(db, sid, before, plan, *, current=False):
    if capture(db, sid, plan['request'], before) != plan:
        raise ValueError(BINDING_ERROR)
    if current and db.execute('''SELECT 1 FROM messages WHERE session_id=? AND role='user' AND id>?
                                  AND id NOT IN (SELECT message_id FROM local_memory_messages) LIMIT 1''',
                              (sid, before)).fetchone():
        raise ValueError(BINDING_ERROR)


def messages(plan):
    body = '查詢對象與時點：' + plan['query'] + '\n' + '\n'.join(row['text'] for row in plan['records'])
    return [{'role': 'system', 'content': GUIDANCE}, {'role': 'user', 'content': body}]


def selections(plan, raw):
    match = _PICK.fullmatch(raw) if isinstance(raw, str) else None
    if match is None:
        raise ValueError(BINDING_ERROR)
    first, left, second, right = map(int, match.groups())
    result = {}
    for key, (number, ordinal) in zip(_KEYS, ((first, left), (second, right)), strict=True):
        if number == 0 and ordinal == 0:
            result[key] = {'number': None, 'id': None, 'span': None, 'value': None}
            continue
        if not 1 <= number <= len(plan['records']):
            raise ValueError(BINDING_ERROR)
        record = plan['records'][number - 1]
        quotes = list(_QUOTE.finditer(record['text']))
        if ordinal > len(quotes):
            raise ValueError(BINDING_ERROR)
        quote = quotes[ordinal - 1] if ordinal else None
        result[key] = {'number': number, 'id': record['id'],
                       'span': list(quote.span(1)) if quote else None, 'value': quote[1] if quote else None}
    return result


def render_model_answer(plan, raw):
    choices = selections(plan, raw)
    return json.dumps({key: [choices[key]['value'], choices[key]['number']] for key in _KEYS},
                      ensure_ascii=False, separators=(',', ':'))
