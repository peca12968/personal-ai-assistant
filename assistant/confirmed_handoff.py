"""Select and render current handoff facts from checked conversation sources."""

import re
from os.path import commonprefix

from scripts.daily_identifiers import QUOTED

from . import confirmed_source_chat as source
from .acceptance import strict_json
from .response_delivery import scoped_prompt_data

GUIDANCE = (
    '從選項編號組成符合本輪要求的交班，只回編號陣列，如 [1,3,6]。'
    '選項已按對象綁定，定案、已完成、續辦及待核分開。每個要求的對象都要涵蓋，排除非本輪欄位。'
    '同一欄位同義原話只選一次，已有明確更正優先採用。不同進度分開保留。'
    '只在用戶要求追問且已撤回時選待核問題。選項的同句條件應一起保留。'
)
GRAMMAR = r'''
root ::= "[" number ("," number)* "]"
number ::= [1-9] [0-9]?
'''.strip()
TOKEN_LIMIT = 512
HISTORICAL = re.compile(r'原排|初排|一開始|昨天(?:提過|曾)|原先(?:安排|核定|確認)')
CURRENT = re.compile(r'仍(?:照|按|留|在|有效)|照原|維持|正式改|現(?:已|行)|已核定|核定改')
DONE = re.compile(r'已(?:完成|覆核|清理|核對|換|補|登錄|貼|送|封)|(?:清點|裝袋|清潔|更換|檢測)完成|已經貼')
NEXT = re.compile(r'續辦|下一班|尚需|還要|仍待|仍需|還需|只剩|待拆|需補|夜班應')
DEPENDENT = re.compile(r'^(?:須|需)(?:記錄|註記|附(?:上|帶)?|提交|用)|^(?:僅限|限於)|^由[^，。；]{1,16}續辦$')
NEGATIVE = re.compile(r'^(?:未|尚未|還沒|不用|不必)|(?:未|尚未|還沒|沒有)(?:完成|覆核|清理|核對|換|補|登錄|貼|送|封)')
_ONLY_DONE = re.compile(r'只(?:寫|列|報)[^，。！？；]{0,22}已完成')
_ONLY_NEXT = re.compile(r'只(?:寫|列|報)[^，。！？；]{0,15}續辦')
_DISAMBIGUATE = re.compile(r'原排|初排|暫排|試排')


def split_records(original):
    # Store exact slices with connectors for dependent conditions.
    start = 0
    for stop in re.finditer(r'[。！？\n]+', original):
        line = original[start:stop.start()]
        if line.strip():
            yield from split_sentence(line)
        start = stop.end()
    if (tail := original[start:]).strip():
        yield from split_sentence(tail)


def split_sentence(sentence):
    whole = sentence.strip()
    chunks = []
    start = 0
    for stop in re.finditer(r'[，；]', whole):
        chunks.append((start, stop.start()))
        start = stop.end()
    chunks.append((start, len(whole)))
    merged = []
    for start, end in chunks:
        atom = whole[start:end].strip()
        if not atom:
            continue
        if merged and DEPENDENT.search(atom) and NEXT.search(whole[merged[-1][0]:merged[-1][1]]):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    old = False
    for start, end in merged:
        atom = whole[start:end].strip()
        if CURRENT.search(atom):
            old = False
        elif HISTORICAL.search(atom) or _DISAMBIGUATE.search(atom):
            old = True
        if old:
            status = '歷史'
        elif NEGATIVE.search(atom):
            status = '未證實'
        elif NEXT.search(atom):
            status = '續辦'
        elif DONE.search(atom):
            status = '已完成'
        else:
            status = '定案'
        yield (status, atom, whole, start)


_QUERY_BOUNDARY = re.compile(r'本班|本日|今日|今天|這班|目前|正式|現在|夜班|下一班|需要|還要|交班|放在哪|送往|各已|已完成|的')
_PAIR = re.compile(r'和|與|、|及')
_SHARED = re.compile(r'兩(?:組|件|冊|種|部)[^。；]*(?:皆|都|同為)')
_META = re.compile(r'^(?:這筆仍有效|已核定|與[^，。]{1,18}獨立)$')


def subjects(scopes, records):
    names = []
    for scope in scopes:
        match = _QUERY_BOUNDARY.search(scope)
        if match is None:
            continue
        for part in _PAIR.split(scope[:match.start()].strip()):
            if 2 <= len(part) <= 28 and part not in names:
                names.append(part)
    expanded = []
    for name in names:
        extensions = set()
        if len(name) <= 3:
            pattern = re.compile(r'(?:^|[。；！？\n])([\u3400-\u9fff]{1,6}' + re.escape(name)
                                 + r')(?=今天|目前|已完成|已補|已核|本班)')
            extensions = {candidate for _, _, original in records for candidate in pattern.findall(original)}
        full = next(iter(extensions)) if len(extensions) == 1 else name
        if full not in expanded:
            expanded.append(full)
    return expanded


def subject_aliases(names):
    prefix = commonprefix(names)
    tail = commonprefix([name[::-1] for name in names])[::-1]
    labels = {}
    for name in names:
        relative = name[len(prefix):]
        core = relative[:-len(tail)] if tail and relative.endswith(tail) else relative
        for alias in (name, relative, core):
            if len(alias) >= 2 and sum(alias in other for other in names) == 1:
                labels[alias] = name
    return labels


def mentions(text, aliases):
    found = []
    for alias, name in aliases.items():
        for match in re.finditer(re.escape(alias), text):
            start = match.start()
            if start and text[start-1] in '與和' and text[match.end():].startswith(('獨立','不同','無關','分開')):
                continue
            found.append((start, name))
    return found


def _options(context, excluded=()):
    plan = context[source.FIELD]
    follow = plan['followup']
    records = [(f'[更正 #{mid}]', scope, answer) for mid, _, scope, answer in plan['corrections']]
    for excerpt in plan['documents']['excerpts']:
        for label, line in source.quote_lines(excerpt):
            if label not in excluded:
                records.append((label, excerpt['name'], line))
    items = subjects(follow['scopes'], records)
    aliases = subject_aliases(items)
    body = source.followup_task(context['current_request'])
    done, ongoing = _ONLY_DONE.search(body), _ONLY_NEXT.search(body)
    attention = None
    if done and not ongoing:
        attention = '已完成'
    elif ongoing and not done:
        attention = '續辦'
    rows = []
    facts_by_subject = {name: [] for name in items}
    for label, scope, original in records:
        scoped = list(dict.fromkeys(name for _, name in mentions(scope, aliases)))
        line = list(dict.fromkeys(name for _, name in mentions(original, aliases)))
        for status, atom, sentence, start in split_records(original):
            if status in ('歷史', '未證實') or (attention and status != attention) or _META.fullmatch(atom):
                continue
            found = list(dict.fromkeys(name for _, name in mentions(atom, aliases)))
            if not found:
                anchored = [(pos, name) for pos, name in mentions(sentence, aliases) if pos < start]
                if anchored:
                    found = [max(anchored)[1]]
                elif _SHARED.search(atom) and len(items) == 2:
                    found = items
                elif label.startswith('[更正 #') and len(scoped) == 1:
                    found = scoped
                elif len(line) == 1:
                    found = line
            for name in found:
                rows.append((name, label, status, atom))
                facts_by_subject[name].append([len(rows), status, atom, label])
    missing = [] if attention else follow['unavailable']
    for scope, reason in missing:
        names = list(dict.fromkeys(name for _, name in mentions(scope, aliases)))
        if len(names) != 1:
            continue
        name = names[0]
        state = source._UNAVAILABLE[reason]
        rows.append((name, '', '待核', state + '，' + scope))
        facts_by_subject[name].append([len(rows), '待核', scope, state])
    data = {'前次要求': follow['last_task'], '對象及可選原文': facts_by_subject, '本輪要求': body}
    return data, rows


_LAYOUT = re.compile(r'各(?:自)?一行|每[^，。！？；]{0,8}一行|(?P<count>[兩二三四2-4])(?P<unit>行|句)')
_HANDOFF = re.compile(r'交班|交接|下一班|只(?:寫|列|報)[^。！？；]{0,22}(?:已完成|續辦)')
_OTHER_TASK = re.compile(r'逐字|回顧|當時|歷史|原排|引文|範句|提案(?:原話|比較)|格式化|表格|匯出|下載|JSON|CSV|Markdown', re.I)
_CITE = re.compile(r'附[^，。]{0,6}來源|註明[^，。]{0,6}來源|對應引用|附[^，。]{0,6}引用')
_SKIP_CITE = re.compile(r'(?:不要|不用|不必|不需|不須|無需|免)[ \t]*(?:附上?|標明|註明)[^，。]{0,6}(?:來源|引用)')
_ONLY_FIELD = re.compile(r'只(?:寫|列|報)')
_UNCERTAIN = re.compile(r'若|如果|假設|才可|才能|考慮|建議|提案|可能|暫定|待核准|未核准|未定案|尚未確認|昨天先提')
_REQUIRED_PENDING = re.compile(r'只(?:追問|問)(?:被|已)?撤回')
_REQUIRE_BOTH = re.compile(r'(?:保留|列出?|寫出?)[^。！？；]{0,30}(?:已完成|完成)[^。！？；]{0,10}(?:續辦|待辦)')
_NEGATION = re.compile(r'省略|不要|不必|不用|不須|無需|勿')
_COUNTS = {'兩': 2, '二': 2, '三': 3, '四': 4, '2': 2, '3': 3, '4': 4}


def _uncertain(text):
    return any(role not in ('歷史', '未證實') and _UNCERTAIN.search(sentence)
               for role, _, sentence, _ in split_records(text))


def prepare(context):
    if (not context or context.get('context_scope') != source.SCOPE or source.TABLE_FIELD in context
            or source.PROSE_FIELD in context or source.QUOTE_FIELD in context):
        return None
    plan = context[source.FIELD]
    if not plan.get('followup') or not plan['corrections']:
        return None
    task = QUOTED.sub('■', source.followup_task(context['current_request']))
    from . import transfer_handoff

    transfer = transfer_handoff.literal_pairs(context)
    layout = _LAYOUT.search(task)
    single = bool(transfer and re.search(r'(?:交班|交接)(?:只寫|只列)?一行', task))
    if (not (layout or single) or not _HANDOFF.search(task) or not _CITE.search(task) or _SKIP_CITE.search(task)
            or _OTHER_TASK.search(task) or (_UNCERTAIN.search(task) and not transfer)):
        return None
    if _ONLY_FIELD.search(task) and not (_ONLY_DONE.search(task) or _ONLY_NEXT.search(task)):
        return None
    if any(_uncertain(text) for _, _, _, text in plan['corrections']):
        return None
    pairs, excluded = transfer or ({}, ())
    for item in plan['documents']['excerpts']:
        if item.get('partial_line'):
            return None
        if any(_uncertain(line) for ref, line in source.quote_lines(item) if ref not in excluded):
            return None
    if not transfer and transfer_handoff.review(context):
        return None
    data, options = _options(context, excluded)
    names = set(data['對象及可選原文'])
    if not 1 <= len(names) <= 8 or any(not facts for facts in data['對象及可選原文'].values()):
        return None
    if (single and len(names) != 1) or (layout and layout['count'] and _COUNTS[layout['count']] != len(names)):
        return None
    if not 1 <= len(options) <= 90:
        return None
    items_named = {name for name in names if name in task}
    if items_named and items_named != names:
        return None
    guide = GUIDANCE
    if pairs:
        data['轉運已依原件補齊'] = list(pairs)
        guide += '轉運由原件附入。選同件現況、已完成及要求的待核。'
    messages = [{'role': 'system', 'content': guide},
                {'role': 'user', 'content': scoped_prompt_data(data)}]
    binding = (messages, options, task, names, bool(layout and layout['unit'] == '句'))
    return (*binding, pairs) if pairs else binding


def _complete_selections(picks, options, task):
    additions = []
    withdrawn = [i for i, (_, _, role, text) in enumerate(options, 1)
                 if role == '待核' and text.startswith('已撤回，')]
    pending_clause = any(_REQUIRED_PENDING.search(clause) and not _NEGATION.search(clause)
                         for clause in re.split(r'[，。！？；]', task))
    if pending_clause and len(withdrawn) == 1 and withdrawn[0] not in picks:
        additions.append(withdrawn[0])
    if _REQUIRE_BOTH.search(task) and not _NEGATION.search(task) and not _ONLY_FIELD.search(task):
        selected = [options[i - 1] for i in picks]
        for name in dict.fromkeys(row[0] for row in options):
            phases = {role for subject, _, role, _ in selected if subject == name}
            if '續辦' not in phases or '已完成' in phases:
                continue
            approved = [i for i, (subject, ref, role, _) in enumerate(options, 1)
                        if subject == name and ref.startswith('[更正 #') and role == '已完成']
            if len(approved) == 1:
                additions.append(approved[0])
    for i in additions:
        name = options[i - 1][0]
        same = [position for position, pick in enumerate(picks) if options[pick - 1][0] == name]
        picks.insert(same[-1] + 1 if same else 0, i)


def render(raw, options, task, names, sentences, transfer_pairs=None):
    picks = strict_json(raw)
    if (not isinstance(picks, list) or not 1 <= len(picks) <= 24
            or any(type(i) is not int or not 1 <= i <= len(options) for i in picks)):
        raise ValueError('交班選項無法核對。')
    _complete_selections(picks, options, task)
    grouped = {}
    for i in dict.fromkeys(picks):
        name, ref, role, atom = options[i - 1]
        pieces = grouped.setdefault(name, {})
        key = (role, atom)
        if key not in pieces or ref.startswith('[更正 #') and not pieces[key].startswith('[更正 #'):
            pieces[key] = ref
    if set(grouped) != names:
        raise ValueError('交班缺少指定對象。')
    for name, facts in (transfer_pairs or {}).items():
        running = grouped[name]
        for role, atom, refs in facts:
            if role != '前提狀態' or not any(text.rstrip('。') == atom.rstrip('。') for _, text in running):
                running[role, atom] = refs
    lines = [f'{name}｜' + '、'.join(atom if role == '待核' else f'{role}「{atom}」 {ref}'
                                  for (role, atom), ref in pieces.items())
             for name, pieces in grouped.items()]
    if sentences:
        lines = [line if line.endswith(('。', '！', '？')) else line + '。' for line in lines]
    return '\n'.join(lines)
