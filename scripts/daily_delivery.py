"""Conservative formatting of explicit, text-only local chat conclusions."""
from collections import Counter
from fractions import Fraction
import json
import re
from unicodedata import normalize

from assistant import conversation_reference, json_documents, preference_codes, response_delivery
from assistant.acceptance import strict_json
from assistant.context import CURRENT_MESSAGE_ONLY, _instruction_text, current_message_only
from assistant.engine import IIS_CHAT_INTERFACE, render_prompt
from scripts import daily_dialogue, daily_stock
from scripts.daily_identifiers import missing_literal, omit_unrelated_identifier, supplied_code
from scripts.learning.runtime import ModelPowerRequired, report_chat_stage, web_lookup_allowed

SEP = r'(?:^|[。！？；，,;？?\n])\s*'
ONLY = r'(?:請)?只(?:需|要)?(?:回傳|回覆|回答|輸出|給|填入|填|回)'
END = r'\s*[。.!！]?\s*$'
CONTRACTS = {
    'missing': r'(?:若|如果)(?:無法得知|無法確定|資料不足|沒有資料)[，,]\s*' + ONLY + r'\s*[「『]?(資料不足|資訊不足|無法確定)[」』]?',
    'number': ONLY + r'\s*(?:一個|合計的|最後的|最終的)?(?:阿拉伯數字|整數|數字)',
    'time': ONLY + r'(?:最早可行的開始及結束時間|開始及結束時間|時段|時間區間)[，,]\s*格式\s*HH:MM-HH:MM',
    'code': ONLY + r'(?:單一|一個)?(?:代碼|編號)',
    'choice': ONLY + r'(?:一個)?(?:選項字母|選項代號|大寫英文字母)',
}
NUMBER = r'[+-]?(?:[1-9][0-9]{0,2}(?:,[0-9]{3})+|0|[1-9][0-9]*)(?:\.[0-9]+)?'
CLOCK = r'(?:[01][0-9]|2[0-3]):[0-5][0-9]'
RANGE = rf'({CLOCK})\s*[-–—至到]\s*({CLOCK})'
LABEL = r'(?:合計|總計|總額|總數|答案|結果|總金額|最終金額|金額|數量)'
IS = r'\s*(?:為|是|等於|[:：=])\s*[:：]?\s*'
CODE = r'[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*'
IDENTIFIER_FIELD = r'(?:代碼|編號|序號|型號)'
IDENTIFIER_TARGET = r'[\u4e00-\u9fffA-Za-z0-9]{1,24}?'
QUOTES = re.compile(r'「[^」]*」|『[^』]*』|“[^”]*”|"[^"]*"|\x60[^\x60]*\x60', re.S)
_SCOPE_SENTENCE = r'([^。.!！．\r\n]{1,110})'
_LEADING_SCOPE = re.compile(_SCOPE_SENTENCE + r'[。.!！．\r\n]\s*')
_TRAILING_SCOPE = re.compile(r'(?<=[。.!！．\n])\s*' + _SCOPE_SENTENCE + r'[。.!！．]?$')
_SCOPED_QUESTION = re.compile(r'[^。.!！？?；;\x00-\x1f]{2,600}[？?]\s*([^\x00-\x1f]{1,180})')
_LABEL_QUOTES = {'「': '」', '『': '』', '"': '"', '“': '”', "'": "'", '‘': '’'}
_QUOTED_FALLBACK = r"""[「『"'“‘][^「」『』"'“”‘’\[\]【】\x00-\x1f\x60\x7f]{1,64}[」』"'”’]"""
_ENGLISH_FALLBACK = rf'(?:{_QUOTED_FALLBACK}|[A-Za-z]+(?: +[A-Za-z]+){{0,5}})'
_ENGLISH_MISSING = r'the [A-Za-z]+(?: +[A-Za-z]+){0,5} is (?:missing|not provided)'
_SCOPED_FALLBACKS = (
    re.compile(r'(?:資料不足時|沒有資料時|(?:若|如果)(?:無法確定|無法得知|資料不足|沒有資料))'
               rf'[，,]?\s*{ONLY}\s*(?P<label>{_QUOTED_FALLBACK})[。.]?'),
    re.compile(rf'If {_ENGLISH_MISSING}, +reply with exactly +(?P<label>{_ENGLISH_FALLBACK})\.?', re.I),
    re.compile(rf'Reply with exactly +(?P<label>{_ENGLISH_FALLBACK}) +if {_ENGLISH_MISSING}\.?', re.I),
)


_DECLARED_OUTPUT = re.compile(r'(?:^|(?<=[。！？?\n]))\s*(?:請)?只(?:回覆|回|回答|輸出|給)'
                              r'(?:最終(?:的)?|最後(?:的)?|指定(?:的)?|一個|單一)?(?:結論|標籤)[。！]?\s*$')
_LABEL_WORD = r'[A-Za-z0-9\u4e00-\u9fff]{1,16}'
_LABEL_RULE = re.compile(
    rf'([^「」『』，,；;：:。！？?\r\n]{{1,45}}?)(?:請)?(?:回覆|回答|回|輸出|給)\s*'
    rf'(?:「({_LABEL_WORD})」|『({_LABEL_WORD})』)')
_DECLARED_ANSWER = re.compile(rf'(?:(?P<conclusion>(?:最後|最終)?(?:結論|答案))[：:]\s*)?'
                              rf'(?P<label>{_LABEL_WORD})[。.!！]?')
_PENDING_RULE = re.compile(r'(?:尚不能判定|尚無法判定|證據不足|資料不足|未核實|不清楚)')
_PENDING_EVIDENCE = r'(?:尚未|還未|還沒|未)(?:測試|查到|檢查|核實|確認|量測|驗證)$'
_EVIDENCE_END = re.compile(_PENDING_EVIDENCE +
                           r'|已(?:經|確定|確認)?(?:撤銷|作廢|失效|故障|斷開|遺失|關閉|核准|收到|完成|通過)$')
_EVIDENCE_BULLET = re.compile(rf'-\s+([^→]{{1,100}}?)\s*→\s*({_LABEL_WORD})[。.!！]?')
_EVIDENCE_INTRO = re.compile(r'根據(?:您的說明|你提供的資料|您提供的資料|提供的資料)[：:]')


def declared_conclusion(context, draft):
    """Shorten a declared model verdict, preserving unsupported or conflicting prose."""
    question = context['current_request']
    if (len(question) > 1200 or len(draft) > 2500 or context.get('image_inputs')
            or context.get('documents', {}).get('catalog')):
        return None
    directive = _DECLARED_OUTPUT.search(question)
    plain = _instruction_text(question, mask_unclosed=True)
    if (not directive or not _DECLARED_OUTPUT.search(plain) or plain.count('?') > 1
            or re.search(r'解釋|翻譯|改寫|重述|複述|轉述|照抄|舉例|範例|分析原因|'
                         r'(?:說明|列出|附上|交代)(?:理由|原因|過程|步驟|依據)|'
                         r'(?:先|並|再|另外|還要)(?:說明|列出|補充|交代|附上)', plain)):
        return None
    stem = question[:directive.start()].rstrip('。！？?\r\n ')
    *source, rules = re.split(r'[。！？?\r\n]+', stem)
    mapping = {}
    for part in re.split(r'[，,；;]', rules):
        match = _LABEL_RULE.fullmatch(part.strip())
        if not match:
            return None
        condition, label = match[1].strip(), match[2] or match[3]
        if not condition or condition in mapping.values() or label in mapping:
            return None
        mapping[label] = condition
    if not 2 <= len(mapping) <= 5:
        return None

    lines = [line.strip() for line in draft.splitlines() if line.strip()]
    final = _DECLARED_ANSWER.fullmatch(lines[-1]) if lines else None
    if not final or final['label'] not in mapping:
        return None
    label = final['label']
    if len(lines) == 1:
        return label
    if not final['conclusion']:
        return None

    body = lines[:-1]
    if body and body[0] in ('個人 AI 助理', '個人AI助理'):
        body = body[1:]
    if body and _EVIDENCE_INTRO.fullmatch(body[0]):
        body = body[1:]
    if not 1 <= len(body) <= 8:
        return None

    facts = {clause.strip() for sentence in source for clause in re.split(r'[，,；;、]', sentence)}
    seen, support = set(), False
    for line in body:
        bullet = _EVIDENCE_BULLET.fullmatch(line)
        if not bullet:
            return None
        fact, observed = bullet[1], bullet[2]
        if (fact not in facts or fact in seen or observed not in mapping or not _EVIDENCE_END.search(fact)
                or any(word in fact for word in mapping)
                or re.search(r'結論|判定|整體|總體|因此|所以|但|然而|不過|除非|假設|若|例如|可能|據說|聽說|如果|或', fact)):
            return None
        seen.add(fact)
        if observed == label:
            support = True
        elif not (_PENDING_RULE.fullmatch(mapping[observed]) and re.search(_PENDING_EVIDENCE, fact)):
            return None
    return label if support else None


def _scoped_missing_label(question, draft):
    """Remove one extra full stop from an already selected literal."""
    if not draft.endswith(('.', '。')) or len(draft) > 65:
        return None
    if (leading := _LEADING_SCOPE.match(question)) and current_message_only(leading[1]):
        body = question[leading.end():]
    elif (trailing := _TRAILING_SCOPE.search(question)) and current_message_only(trailing[1]):
        body = question[:trailing.start()].rstrip()
    else:
        return None
    single = _SCOPED_QUESTION.fullmatch(body)
    if not single or _instruction_text(body, mask_unclosed=True).count('?') != 1:
        return None
    for pattern in _SCOPED_FALLBACKS:
        match = pattern.fullmatch(single[1])
        if not match:
            continue
        label = match['label']
        if closing := _LABEL_QUOTES.get(label[0]):
            if label[-1] != closing:
                return None
            label = label[1:-1]
        if (label == label.strip() and draft[:-1] == label and any(char.isalnum() for char in label)
                and not re.search(r'https?://', label, re.I)):
            return label
    return None


NUMERIC_CONCLUSION = re.compile(
    rf'(?:(?:(?:因此|所以)[，,]?\s*)?(?P<label>{LABEL}(?:新台幣金額|金額|數量)?){IS})?'
    rf'(?:(?P<left>(?:{NUMBER}\s*[-+*/×÷]\s*)+{NUMBER})\s*=\s*)?'
    rf'(?P<result>{NUMBER})\s*(?:元|片|個|件|顆)?')
TIME_ASSERTION = (r'(?:最早可行|最早|可行)(?:的)?(?:連續\s*[0-9]+\s*分鐘)?'
                  r'(?:開始及結束時間|時間區間|時間|時段)')
TIME_CONCLUSION = re.compile(rf'(?:(?:因此|所以)[，,]\s*)?(?:{TIME_ASSERTION}{IS})?{RANGE}')
PRIOR_TIME_CONCLUSION = re.compile(rf'(?:(?:因此|所以)[，,]\s*)?(?:{TIME_ASSERTION}|答案|結果){IS}{RANGE}')
TIME_POINT = re.compile(rf'(?:(?:最早可行|最早|可行)的?)?(開始|結束)時間{IS}({CLOCK})')
SPLIT_TIME_CONCLUSION = re.compile(
    r'(?:(?:因此|所以|考慮到[^，,。；！？：:\r\n0-9]{1,32}需要\s*[0-9]{1,3}\s*分鐘)[，,]\s*)?'
    rf'(?:最早可行|最早|可行)的?開始時間{IS}({CLOCK})'
    rf'\s*[，,。]\s*結束時間{IS}({CLOCK})')
LEGACY_DOCUMENT_CATEGORY = r'報價單|訂單|資料表'
DOCUMENT_CATEGORY = rf'{LEGACY_DOCUMENT_CATEGORY}|收據|發票|合約|契約'
REPEATED_ABSENCE = re.compile(
    r'(?:(?:根據(?:提供的|現有的?)?(?:資料|記錄|紀錄)|依(?:據)?(?:資料|記錄|紀錄)|因此|所以)[，,]\s*)?'
    r'(?:(?:目前)?(?:無法得知|無法確定|無從得知)|(?:資料|記錄|紀錄|來源)中(?:未提及|未記載|未提供))'
    r'([^，,。；！？]{2,70})')
MISSING_FOLLOWUP = re.compile(r'請(?:提供|補充)[^，,。；;！？：:\n]{1,50}(?:資訊|資料|文件|查詢|確認)')


def equation_agrees(match):
    """Check a bounded numeric claim as data. None means keep the original workings."""
    left = match['left']
    if len(left) > 256 or len(match['result']) > 64:
        return None
    first = re.match(NUMBER, left)
    value = Fraction(first[0].replace(',', ''))
    claimed = Fraction(match['result'].replace(',', ''))
    terms = re.findall(rf'([-+*/×÷])\s*({NUMBER})', left[first.end():])
    if len(terms) > 24:
        return None
    for op, literal in terms:
        operand = Fraction(literal.replace(',', ''))
        if op == '+':
            value += operand
        elif op == '-':
            value -= operand
        elif len(terms) != 1:
            return None
        elif op in '×*':
            return value * operand == claimed
        else:
            return operand != 0 and value == claimed * operand
    return value == claimed


def contract(question):
    # Match an imperative at a clause boundary, never a quoted example.
    for kind, pattern in CONTRACTS.items():
        match = re.search(SEP + pattern + END, question)
        if not match:
            continue
        prefix = question[:match.start()]
        if ('\x60\x60\x60' in prefix or re.search(r'[「『“"\x60]', QUOTES.sub('', prefix))
                or re.search(r'(?:請|並|並且|還要|需要)(?:再)?(?:解釋|說明|列出步驟)|(?:舉例|格式範例|範例指令)[：:]\s*$', QUOTES.sub('', prefix))):
            continue
        return kind, (match.group(1) if kind == 'missing' else None)
    return None


def questionable_charge(question, last):
    # Only compare explicitly listed addends, never every number in the model's prose.
    last = ' '.join(last.split())
    if (len(last) > 512 or not re.search(r'(?:^|[，。；！？])(?:已)?核准(?:的)?(?:金額|款項)(?:共|合計|總計)?多少'
                      r'|(?:^|[：:，。；！？])\s*(?:請)?只(?:加總|統計|計入)(?:狀態為)?已核准', question)
            or re.search(r'更正|改為|改成|匯率|換算|折抵|折扣|待核准(?:的)?(?:款項|金額).*多少|[「『“"`]', question)):
        return None
    money = r'(?:0|[1-9][0-9]{0,11})(?:\.[0-9]{1,2})?'
    term = rf'({money})\s*(?:元\s*)?(?:（[\u4e00-\u9fff]{{1,12}}）\s*)?'
    equation = re.fullmatch(rf'(?:[\u4e00-\u9fff]{{1,24}}[為是：:]\s*[:：]?\s*)?'
                            rf'({term}(?:\s*\+\s*{term}){{1,23}})\s*=\s*{money}\s*(?:元)?', last)
    if not equation:
        return None
    addends = {Fraction(re.fullmatch(term, t.strip())[1]) for t in equation[1].split('+')}
    amounts = list(re.finditer(rf'(?<![\d.,+-])({money})\s*(美元|元)', question))
    occurrences = Counter(Fraction(entry[1]) for entry in amounts)
    for entry in amounts:
        value = Fraction(entry[1])
        if value not in addends or occurrences[value] != 1:
            continue
        prefix = question[:entry.start()]
        suffix = question[entry.end():]
        pending = re.search(r'待(?:核准|審)(?:[\u4e00-\u9fff]{0,8})\s*$', prefix) or re.match(r'\s*待(?:核准|審)', suffix)
        foreign = entry[2] == '美元' and re.search(r'只(?:加總|統計|計入)(?:狀態為)?已核准的?新台幣', question)
        if pending or foreign:
            reason = '待核准' if pending else '美元'
            return '篩選核對：加總中有一筆 ' + entry[1] + '，與原題的' + reason + '項目金額相同。請確認該加項的來源，再採用總額。'
    return None


def numeric_delivery(question, draft, sentences):
    last = sentences[-1]
    charge_warning = questionable_charge(question, last)
    if charge_warning:
        return draft + '\n\n' + charge_warning
    # A direct "X 多少？" question may be answered with "X 48 元" instead
    # of a generic "答案是". Require the same field in the final assertion.
    field = re.search(SEP + r'(?:請問)?([\u4e00-\u9fff]{2,16}?)多少(?:錢)?[？?]\s*' +
                      CONTRACTS['number'] + END, question)
    assertion = last
    if field and last.startswith(field[1]):
        remainder = last[len(field[1]):].strip()
        if re.fullmatch(rf'{NUMBER}\s*(?:元|片|個|件|顆)?', remainder):
            assertion = '答案是' + remainder
    match = NUMERIC_CONCLUSION.fullmatch(assertion)
    if not match or (len(sentences) > 1 and not (match['label'] or match['left'])):
        return draft
    result = match['result'].replace(',', '')
    if match['left']:
        agrees = equation_agrees(match)
        if agrees is False:
            return draft + '\n\n數字核對：原答的等式「' + match['left'] + ' = ' + match['result'] + '」不成立，最後數字仍待確認。'
        if agrees is None:
            return draft
    # Keep an unsupported earlier equation or a different explicit conclusion
    # visible, even if a later explanation separates it from the last answer.
    for sentence in sentences[:-1]:
        prior = NUMERIC_CONCLUSION.fullmatch(sentence)
        if '=' in sentence or '＝' in sentence:
            if not prior or (prior['left'] and equation_agrees(prior) is not True):
                return draft
        if (prior and (prior['label'] or prior['left'])
                and prior['result'].replace(',', '') != result):
            return draft
    if '整數' in question[question.rfind('只'):] and '.' in result:
        return draft
    return result


def time_delivery(question, draft, sentences):
    last = sentences[-1]
    prior = sentences[:-1]
    match = TIME_CONCLUSION.fullmatch(last)
    if not (match and (not prior or '可行' in last or '最早' in last)):
        if _instruction_text(question, mask_unclosed=True).count('?') > 1:
            return draft
        match = SPLIT_TIME_CONCLUSION.fullmatch(last)
        if not match and prior:
            match = SPLIT_TIME_CONCLUSION.fullmatch(prior[-1] + '。' + last)
            prior = prior[:-1]
        if not match or match[1] >= match[2]:
            return draft

    start, end = match.groups()
    for sentence in prior:
        for text in re.split(r'[，,；;]', sentence):
            clause = text.strip()
            if (earlier := PRIOR_TIME_CONCLUSION.fullmatch(clause)) and earlier.groups() != (start, end):
                return draft
            # An explicit endpoint can conflict with either form of final conclusion.
            if (point := TIME_POINT.fullmatch(clause)) and point[2] != (start if point[1] == '開始' else end):
                return draft
    return f'{start}-{end}'


def missing_field_matches(question, field):
    """Bind one complete asked-about field, rather than a name substring."""
    requests = []
    for clause in re.split(r'問[：:]|[。！？?；\n]', QUOTES.sub('■', question)):
        request = re.fullmatch(r'(?:請問)?([^，,：:]{2,70}?)(?:是多少|為多少|是什麼|多少|為何)', clause.strip())
        if request:
            requests.append(request[1].strip())
    if len(requests) != 1:
        return False
    target = requests[0]
    field = field.strip()
    if field == target:
        return True
    # Keep the complete ID and field. A supplied category takes precedence
    # over the legacy implicit categories for unqualified document IDs.
    identifier = re.match(r'[A-Za-z]+[0-9]+(?=\s|的)', target)
    qualified = re.fullmatch(rf'({DOCUMENT_CATEGORY})[ \t]+{re.escape(target)}', field)
    if not identifier or not qualified:
        return False
    categories = set(re.findall(
        rf'(?:^|[「『“"：:。；\n])[ \t]*({DOCUMENT_CATEGORY})[ \t]+'
        rf'{identifier[0]}(?=[ \t。；，！？、」』”"\n]|$)', question))
    if categories:
        return categories == {qualified[1]}
    return re.fullmatch(LEGACY_DOCUMENT_CATEGORY, qualified[1]) is not None


def extract(question, draft):
    wanted = contract(question)
    if not wanted or len(draft) > 16000 or re.search(r'\x60|\[D\d|【|https?://', draft):
        return draft
    kind, literal = wanted
    # Only the final declarative sentence may supply a value. Never pick the
    # last matching token from a paragraph of alternatives or from the question.
    sentences = [part.strip() for part in re.split(r'[。\n]', draft.strip()) if part.strip()]
    if not sentences:
        return draft
    last = sentences[-1]
    if kind == 'missing':
        if _instruction_text(question, mask_unclosed=True).count('?') > 1:
            return draft
        if re.fullmatch(re.escape(literal) + r'[。！]?', draft.strip()):
            return literal
        if len(sentences) == 2 and sentences[0] == literal:
            absence = re.fullmatch(r'([^，,。；！？]{2,70}?)(?:目前)?'
                                   r'(?:尚未提供|未提供|未登記|不詳|沒有資料|沒有紀錄)'
                                   r'(?:[，,]\s*(?:因此)?(?:無法得知|無法確定))?', last)
            if absence and missing_field_matches(question, absence[1]):
                return literal
        if 2 <= len(sentences) <= 3 and last == literal and all(
                (absence := REPEATED_ABSENCE.fullmatch(sentence))
                and missing_field_matches(question, absence[1]) for sentence in sentences[:-1]):
            return literal
        # Bind the missing field to the subject actually asked about. A generic
        # caveat, an unrelated unknown, or a later positive conclusion is insufficient.
        if len(sentences) == 2 and MISSING_FOLLOWUP.fullmatch(last):
            last = sentences[0]
        elif len(sentences) != 1:
            return draft
        m = re.fullmatch(r'(?:(?:根據[^，。]{1,28}|依(?:據)?(?:記錄|紀錄|資料|現有資料))[，,]\s*)?'
                         r'(?:目前)?(?:無法得知|無法確定|無從得知)([^，。；！？]{2,70})', last)
        if m and missing_field_matches(question, m[1]):
            return literal
        return draft
    if re.search(r'取決於|假設|可能|估算|不一定|尚未確認|無法確認|候選|暫定|僅供參考|不保證|[?？]', draft):
        return draft
    if re.search(r'(?:不確定|不足|無法|可能|假設|如果|或者|若|假如|例如|排除|非|取消|[?？])', last):
        return draft
    if kind == 'number':
        return numeric_delivery(question, draft, sentences)
    if kind == 'time':
        return time_delivery(question, draft, sentences)
    if kind == 'choice':
        m = re.fullmatch(r'(?:答案[為是：:]\s*)?([A-Z])(?:[、.：:]?\s+([^\s，。！？]{1,24}))?', last)
        if m and re.search(r'(?<![A-Za-z])' + m[1] + r'(?![A-Za-z])', question):
            if m[2] is None or re.search(m[1] + r'[、.：:]?\s*' + re.escape(m[2]), question):
                return m[1]
    if kind == 'code':
        try:
            boxed = json.loads(draft)
        except ValueError:
            boxed = None
        if isinstance(boxed, list) and len(boxed) == 1:
            boxed = boxed[0]
        if isinstance(boxed, str) and re.fullmatch(CODE, boxed):
            return boxed
        return identifier_conclusion(question, sentences) or draft
    return draft


def identifier_conclusion(question, sentences):
    # Parse a complete short question, not a substring of a different object's name.
    requests = []
    for clause in re.split(r'[。！？?；，,\n]', QUOTES.sub('■', question)):
        clause = clause.strip()
        if re.match(ONLY, clause):
            continue
        match = re.fullmatch(rf'(?:請問|請查|我想查)?({IDENTIFIER_TARGET})(?:的)?'
                             rf'({IDENTIFIER_FIELD})(?:是多少|是什麼|為何|是哪個)?', clause)
        if match:
            requests.append(match.groups())
    if len(requests) != 1:
        return None
    target, field = requests[0]
    output_field = re.search(ONLY + r'(?:單一|一個)?(代碼|編號)' + END, question)
    if not output_field or output_field[1] != field:
        return None
    if re.search(r'或|和|與|跟|上述|這個|那個|不要|不是|更正|改查|改問', target):
        return None
    assertion = re.compile(rf'({IDENTIFIER_TARGET})(?:上的|的)?({IDENTIFIER_FIELD}){IS}({CODE})')
    last = assertion.fullmatch(sentences[-1])
    if not last or last.groups()[:2] != (target, field) or len(last[3]) > 128:
        return None
    # Do not conceal contradictory assertions about the same object and field.
    for sentence in sentences[:-1]:
        prior = assertion.fullmatch(sentence)
        if prior and prior.groups()[:2] == (target, field) and prior[3] != last[3]:
            return None
    return last[3]


# An echoed paragraph is sometimes part of the requested deliverable.
KEEP_QUESTION = re.compile(
    r'題目放在|問題放在|原題開頭|原題起頭|先讀題|說一遍|抄題|重述|複述|復述|覆述|重複|複誦|逐字|原文|照抄|引述|引用|回顯|回聲|翻譯|改寫|'
    r'(?:保留|列出|寫出|寫下|附上|貼出|包含|顯示|印出|抄寫|朗讀|先寫|先列|放上|先放|先印|唸出)'
    r'.{0,12}(?:題|問|原句|輸入)|repeat|restate|verbatim|echo|quote', re.I)


OMIT_QUESTION = re.compile(
    r'(?:^|(?<=[，,。；;！？\n]))\s*(?:請)?(?:不要|不用|不必|不需|無須|無需|別)(?:先|再)?'
    r'(?:重述|複述|復述|重複|抄寫)(?:我(?:的)?|本次|原)?(?:問題|題目|提問)\s*(?=[，,。；;！？\n]|$)')


def explanation_body(context, draft):
    question = context['current_request']
    if ('\n' in question or not re.search(r'請(?:解釋|說明)|為什麼|為何', question)
            or not draft.startswith(question)):
        return draft
    boundary = re.match(r'(?:\r?\n){2}', draft[len(question):])
    if not boundary:
        return draft
    body = draft[len(question) + boundary.end():]
    directives = QUOTES.sub('', question)
    remaining, omit = OMIT_QUESTION.subn('', directives)
    if not body.strip() or KEEP_QUESTION.search(remaining if omit else question):
        return draft
    if omit:
        return body
    for key in ('recent_conversation', 'earlier_user_excerpts', 'memories', 'session_brief',
                'answer_feedback', 'earlier_user_corrections', 'companion_profile'):
        if KEEP_QUESTION.search(json.dumps(context.get(key), ensure_ascii=False)):
            return draft
    return body


_JSON_LINE = r'(?:單行|一行)[ \t]*JSON(?![A-Za-z0-9_])'
_JSON_LINE_REQUEST = re.compile(rf'(?:交付|交|輸出|回傳|回覆|回|給|提供|用|寫成)[ \t]*{_JSON_LINE}', re.I)
_KEEP_JSON_LAYOUT = re.compile(
    rf'(?:不要|不用|不必|不想|無須|別)[^。！？；，,\r\n]{{0,28}}{_JSON_LINE}'
    rf'|(?:為什麼|為何|解釋|探討)[^。！？；，,\r\n]{{0,20}}{_JSON_LINE}'
    r'|(?:保留|維持)原(?:本|始|有)?(?:排版|縮排|換行)', re.I)
_JSON_STRING_OR_SPACE = re.compile(r'"(?:[^"\\]|\\.)*"|[ \t\r\n]+')


_JSON_FIELD_LABEL = r'[^「」『』\x00-\x1f\x7f-\x9f\u2028\u2029?？。；;]{1,64}'
_JSON_MISSING_QUESTION = re.compile(
    r'(?:^|[。！？；，,;\n])[ \t]*(?P<add>(?:請)?(?:最後|並|另)?[ \t]*(?:再[ \t]*)?(?:新增|加上|加入|附上|加))'
    rf'[ \t]*(?:「(?P<key>{_JSON_FIELD_LABEL})」|『(?P<alt>{_JSON_FIELD_LABEL})』)'
    r'(?:[ \t]*欄(?:位)?)?[ \t]*(?:[，,][ \t]*)?'
    r'(?P<ask>(?:並)?(?:只|僅)(?:追)?問(?:還差的|缺少的|欠缺的|還缺的|尚未定案的)?(?:那一欄|該欄|這一欄|欄位|缺欄|缺項))')
_JSON_CHOICE_QUESTION = re.compile(
    r'(?:^|[。！？；;\n])[ \t]*(?P<condition>(?:如果|若)(?:還)?不確定'
    r'(?:我(?:說|指)的是)?哪(?:一)?[場站組份班件處])[，,][ \t]*'
    r'(?P<only>(?:只|僅)(?:給|列|回覆|輸出|回傳))[ \t]*'
    rf'(?:「(?P<key>{_JSON_FIELD_LABEL})」|『(?P<alt>{_JSON_FIELD_LABEL})』)[ \t]*欄(?:位)?[，,][ \t]*'
    r'(?P<ask>(?:直接)?列出(?:需要我選的|讓我選的)?(?:這)?(?P<count>[兩二三四五六2-6])(?:個|場|處|份)'
    r'[\w]{1,10})[。！!]?\s*$')
_JSON_PARTIAL_FIELDS = re.compile(
    r'(?:^|[。！？；;\n])[ \t]*(?P<partial>(?:若|如果)只(?:核對到|確認到|查到)一(?:個|項|筆))[，,][ \t]*'
    rf'(?P<order>依序(?:填入|填|列出|列))[ \t]*「(?P<known>{_JSON_FIELD_LABEL})」(?:和|與|及)'
    rf'「(?P<pending>{_JSON_FIELD_LABEL})」[，,][ \t]*(?P<ask>後者只問另一(?:個|項|筆)[^。！？?!；;\n]{{1,60}})'
    r'[。！!]?[ \t]*$')
_JSON_SINGLE_TASK = re.compile(
    rf'(?:^|[。！？；;\n])[ \t]*(?P<lookup>請(?:核對|查對))[ \t]*「(?P<name>{_JSON_FIELD_LABEL})」(?P<scope>這件事的)')
_JSON_WRAPPING = re.compile(r'外層|根鍵|巢狀|嵌套|巢套|包在|子物件|子对象')
_CHOICE_COUNTS = {'兩': 2, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6}
_OPTION_NAME = r'[^\W_][\w -]{0,23}?'
_PAIR_SOURCE = re.compile(
    rf'(?:^|[。！？；;\n])[ \t]*(?:(?:目前|這次|本次|[^\W\d_]{{1,12}}的)[ \t]*)?'
    rf'「(?P<topic>{_JSON_FIELD_LABEL})」(?P<link>在|分別在)'
    rf'(?:「(?P<first_quote>{_OPTION_NAME})」|(?P<first>{_OPTION_NAME}))(?:及|和|與|跟)'
    rf'(?:「(?P<second_quote>{_OPTION_NAME})」|(?P<second>{_OPTION_NAME}))'
    r'(?P<count>各(?:開|辦|設|有|做)一[場站組份班件處])(?=[。！？；;\n]|$)')
_CHOICE_ADDITION = re.compile(
    rf'[。；;\n]?[ \t]*「(?P<topic>{_JSON_FIELD_LABEL})」(?P<add>(?:本次|這次|本輪)?(?:正式)?(?:增設|新增))'
    rf'(?:「(?P<quoted>{_OPTION_NAME})」|(?P<bare>{_OPTION_NAME}))'
    r'(?P<confirmed>[，,][ \t]*(?:已)?正式(?:啟用|生效|列入))(?=[。；;\n]|$)')
_PAIR_CONFLICT = re.compile(r'取消|停辦|停售|不再(?:開|辦|設)|關閉|改選|我(?:就)?選|就用|'
                            r'(?:已|先|剛才)(?:選|指定|決定)|前者|後者|'
                            r'(?:改|換|移)(?:到|去|為|成)\s*[「『]|只剩|第三|增設|另加|再開|撤回.{0,8}(?:場次|站點)')
_PAIR_EXAMPLE = re.compile(r'假設|假如|舉例|例如|範例|提案|只是建議')


def _visible_span(text, instruction, match, group):
    start = len(normalize('NFKC', text[:match.start(group)]))
    part = normalize('NFKC', match[group])
    return instruction[start:start + len(part)] == part


def _json_object(draft):
    try:
        parser = json_documents.Parser(draft, None)
        obj = parser.parse()
    except (ValueError, RecursionError):
        return None
    return obj if obj.kind == 'object' and parser.space(obj.end) == len(draft) else None


def _complete_json_question(question, instruction, draft):
    matches = [match for match in _JSON_MISSING_QUESTION.finditer(question)
               if all(_visible_span(question, instruction, match, group) for group in ('add', 'ask'))]
    if len(matches) != 1:
        return draft
    match, = matches
    key = match['key'] or match['alt']
    obj = _json_object(draft)
    if obj is None:
        return draft
    fields = dict(obj.children)
    missing = [name for name, value in obj.children if value.kind == 'null']
    requested = fields.get(key)
    if (len(missing) != 1 or requested is None or requested.kind != 'string'
            or requested.value != missing[0] or missing[0].strip() != missing[0]
            or not re.fullmatch(_JSON_FIELD_LABEL, missing[0])):
        return draft
    replacement = json.dumps(f'請問「{missing[0]}」要填什麼？', ensure_ascii=False)
    return draft[:requested.start] + replacement + draft[requested.end:]


def _verified_choices(question, history):
    turns = [row for row in history if row['role'] == 'user']
    if any(row.get('truncated') for row in turns):
        return None
    notes = [row['content'] for row in turns]
    sources = []
    for index, note in enumerate(notes):
        for match in _PAIR_SOURCE.finditer(note):
            title = match['topic']
            if not re.match(rf'(?:「{re.escape(title)}」|{re.escape(title)})(?:要交接|請交接|請做交接)', question):
                continue
            visible = _instruction_text(note, mask_unclosed=True)
            if not all(_visible_span(note, visible, match, group) for group in ('link', 'count')):
                continue
            before = normalize('NFKC', note[:match.start('link')])
            if _PAIR_EXAMPLE.search(visible[:len(before)]) or any(
                    match[name] and re.search('[及和與跟]', match[name]) for name in ('first', 'second')):
                return None
            first = match['first_quote'] or match['first']
            second = match['second_quote'] or match['second']
            sources.append((index, match.end(), title, first, second))
    if len(sources) != 1:
        return None
    index, end, title, first, second = sources[0]
    if first == second:
        return None
    choices = [first, second]
    for note in (notes[index][end:], *notes[index + 1:]):
        update = _CHOICE_ADDITION.match(note)
        if update:
            visible = _instruction_text(note, mask_unclosed=True)
            if all(_visible_span(note, visible, update, group) for group in ('add', 'confirmed')):
                if update['topic'] == title:
                    option = update['quoted'] or update['bare']
                    if option in choices or (update['bare'] and re.search('[及和與跟]', option)):
                        return None
                    choices.append(option)
                note = note[update.end():]
        visible = _instruction_text(note, mask_unclosed=True)
        if note.strip('「」『』。！？；; \t\n') in choices or _PAIR_CONFLICT.search(visible):
            return None
    return choices if all(option not in question for option in choices) else None


def _complete_json_choice(question, instruction, draft, history):
    directive = _JSON_CHOICE_QUESTION.search(question)
    if not directive or not all(_visible_span(question, instruction, directive, group)
                                for group in ('condition', 'only', 'ask')):
        return draft
    before = len(normalize('NFKC', question[:directive.start('condition')]))
    if _PAIR_CONFLICT.search(instruction[:before]):
        return draft
    count = directive['count']
    expected_count = int(count) if count.isascii() else _CHOICE_COUNTS[count]
    choices = _verified_choices(question, history)
    if choices is None or len(choices) != expected_count:
        return draft
    try:
        value = strict_json(draft)
    except (ValueError, RecursionError):
        return draft
    if not isinstance(value, dict):
        return draft
    lists = [field for field in value.values() if isinstance(field, list)]
    if (len(lists) != 1 or len(lists[0]) != expected_count or not all(isinstance(item, str) for item in lists[0])
            or set(lists[0]) != set(choices)
            or any(field is not lists[0] and field not in (None, '待確認') for field in value.values())):
        return draft
    key = directive['key'] or directive['alt']
    labels = '、'.join(f'「{choice}」' for choice in choices[:-1])
    return json.dumps({key: f'請問你指的是{labels}還是「{choices[-1]}」？'}, ensure_ascii=False, separators=(',', ':'))


def _unwrapped_partial_json(question, instruction, draft):
    fields = _JSON_PARTIAL_FIELDS.search(question)
    if (not fields or _JSON_WRAPPING.search(instruction)
            or not all(_visible_span(question, instruction, fields, group) for group in ('partial', 'order', 'ask'))):
        return draft
    tasks = [match['name'] for match in _JSON_SINGLE_TASK.finditer(question, 0, fields.start('partial'))
             if all(_visible_span(question, instruction, match, group) for group in ('lookup', 'scope'))]
    obj = _json_object(draft)
    if len(tasks) != 1 or obj is None or len(obj.children) != 1:
        return draft
    ((name, nested),) = obj.children
    if (name != tasks[0] or nested.kind != 'object'
            or [key for key, _ in nested.children] != [fields['known'], fields['pending']]):
        return draft
    (_, known), (_, pending) = nested.children
    if known.kind not in ('number', 'string') or not known.value or pending.kind != 'string':
        return draft
    return draft[nested.start:nested.end] if pending.value.endswith(('？', '?')) else draft


def single_line_json(question, draft, *, history=()):
    """Format valid JSON and complete explicitly requested, verified clarifications."""
    multiline = '\n' in draft or '\r' in draft
    if (not multiline and not _JSON_MISSING_QUESTION.search(question) and not _JSON_PARTIAL_FIELDS.search(question)
            and not (history and _JSON_CHOICE_QUESTION.search(question))):
        return None
    instruction = _instruction_text(question, mask_unclosed=True)
    if not _JSON_LINE_REQUEST.search(instruction) or _KEEP_JSON_LAYOUT.search(instruction):
        return None
    revised = _complete_json_question(question, instruction, draft)
    if history and revised == draft:
        revised = _complete_json_choice(question, instruction, draft, history)
    if revised == draft:
        revised = _unwrapped_partial_json(question, instruction, draft)
    if not multiline:
        return revised if revised != draft else None
    try:
        value = strict_json(revised, parse_float=str)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, (dict, list)):
        return None
    return _JSON_STRING_OR_SPACE.sub(lambda token: token[0] if token[0].startswith('"') else '', revised)


class DailyLocalEngine:
    """Wrap ordinary local chat; other model jobs and raw evaluations pass through."""
    def __init__(self, engine):
        self.engine = engine
        self.display_name = engine.display_name

    def describe(self):
        return self.engine.describe()

    @property
    def model_source_check(self):
        return getattr(self.engine, 'model_source_check', None)

    def answer_raw(self, prompt, cancel=None):
        return self.engine.answer(prompt, cancel)

    def answer(self, prompt, cancel=None):
        return self.answer_with_delivery(prompt, cancel)[0]

    def answer_with_delivery(self, prompt, cancel=None):
        from assistant.response_delivery import make_receipt
        native_delivery = getattr(self.engine, 'answer_with_delivery', None)
        if callable(native_delivery):
            draft, receipt = native_delivery(prompt, cancel)
            if receipt is not None:
                return draft, receipt
        else:
            draft = self.engine.answer(prompt, cancel)
        delivered = self.deliver(prompt, draft)
        return delivered, make_receipt(draft, delivered)

    def deliver(self, prompt, draft):
        marker = '\n\n以下 JSON 是使用者資料與當前問題：\n'
        _, found, payload = prompt.rpartition(marker)
        if not found:
            return draft
        try:
            ctx = json.loads(payload)
        except ValueError:
            return draft
        if (not isinstance(ctx, dict) or not isinstance(ctx.get('current_request'), str)
                or ctx.get('calculation_mode') or not isinstance(ctx.get('documents'), dict) or ctx['documents'].get('excerpts')
                or ctx.get('engine_selection') != self.describe() or render_prompt(ctx) != prompt):
            return draft
        question = ctx['current_request']
        from assistant.prompt_scope import transcription_focus
        if transcription_focus(ctx):
            return draft
        if not ctx.get('image_inputs'):
            history = () if ctx.get('context_scope') or ctx['documents'].get('catalog') else ctx.get('recent_conversation', ())
            if (compact_json := single_line_json(question, draft, history=history)) is not None:
                return compact_json
        if not ctx.get('image_inputs') and not ctx['documents'].get('catalog'):
            if clarification := preference_codes.clarification(question):
                return clarification
            lookup = preference_codes.lookup(ctx)
            if lookup:
                table, _ = lookup
                encoded = preference_codes.encode_answer(table, draft)
                if encoded != draft:
                    return encoded
        from scripts import daily_repair
        repair = daily_repair.deliver(ctx, draft)
        if repair != draft:
            return repair
        revised_notice = daily_dialogue.revised_notice_delivery(ctx, draft)
        if revised_notice != draft:
            return revised_notice
        dated_notice = daily_dialogue.restore_notice_day(ctx, draft)
        if dated_notice != draft:
            return dated_notice
        pair = conversation_reference.omit_pair_header(ctx, draft)
        if pair != draft:
            return pair
        if ctx.get('context_scope') == CURRENT_MESSAGE_ONLY and not ctx.get('image_inputs'):
            if (label := _scoped_missing_label(question, draft)) is not None:
                return label
        concise = (missing_literal(question, draft) or supplied_code(ctx, draft)
                   or declared_conclusion(ctx, draft) or daily_dialogue.short_label(ctx, draft))
        if concise is not None:
            return concise
        delivered = extract(question, omit_unrelated_identifier(ctx, explanation_body(ctx, draft)))
        return daily_stock.concise(ctx, delivered) or delivered


class WebChatEngine(DailyLocalEngine):
    interface = IIS_CHAT_INTERFACE

    def describe(self):
        return {**super().describe(), 'interface': self.interface}

    def answer_raw(self, prompt, cancel=None):
        self._check_model_budget()
        return super().answer_raw(prompt, cancel)

    def answer_with_delivery(self, prompt, cancel=None):
        self._check_model_budget()
        if (selected := response_delivery.tool_from_prompt(prompt)) is not None:
            tool, plan = selected
            if tool is response_delivery.web_tool_task:
                raise ValueError('請由網頁送出這則工具工作。')
            raw = self.answer_raw(prompt, cancel)
            answer = tool.render_model_answer(plan, raw)
            delivered = answer, response_delivery.make_receipt(raw, answer, method=tool.METHOD)
        else:
            delivered = super().answer_with_delivery(prompt, cancel)
        report_chat_stage('chat_finalizing')
        return delivered

    @staticmethod
    def _check_model_budget():
        if web_lookup_allowed(lookup_only=True):
            raise ModelPowerRequired('本輪限 0 模型 tokens，無法執行模型推理。')
