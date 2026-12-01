"""Use an explicitly selected sentence from a completed answer in the same chat."""
import hashlib
import re

from . import artifacts, prose_revision
from .goal_guidance_sources import standalone_clauses

MODE = 'suggested_sentence_v1'
MENU = 'suggested_sentence_menu_v1'
CHOICE_MODES = (MODE, prose_revision.BILINGUAL)
_ADD_ENGLISH = re.compile(r'(?:請)?只在(?:這句|新句|採用的句子)(?:的)?(?:下方|下一行)(?:加|加上|新增|補上)(?:一行)?英文(?:譯文)?')
ENGLISH_CLAUSE = '只在這句下方加英文。'
_DIGITS = '一二三四五六'
_NUMBER = r'[一二三四五六1-6]'
_STYLE = r'正式|親切|簡短|溫和|簡潔|口語'
_POSITION = r'最後一句|第一句|首句|末句'
_ORIGIN = (rf'(?:你|助理)(?:剛才|剛剛|前一則|上一則|上則)(?:的)?(?:回覆|回答|訊息)?(?:中|裡)?'
           rf'(?:給我|給|提議|建議|寫|提供)?的?(?:第(?P<n>{_NUMBER})[種句個版]|那一[句種個]|那句)'
           rf'(?:收尾|結尾|說法|句子|建議|版本)?')
_EXACT_ADVERB = r'(?:逐字|原字|原文|原封不動地?)?'
_EDIT = re.compile(rf'(?:的)?(?:請)?(?:只)?(?:把|將)?(?P<position>{_POSITION})(?:請)?(?:只)?'
                   rf'(?:替換成|改成|換成|改用|採用|用){_ORIGIN}')
_SOURCE_FIRST = re.compile(rf'(?:請)?(?:只)?{_EXACT_ADVERB}(?:照抄|採用|用|把|將){_ORIGIN}'
                           rf'(?:原文)?(?:來|去)?{_EXACT_ADVERB}(?:替換|取代|換掉|放到|放在)'
                           rf'(?:原稿|通知)?(?:的)?(?P<position>{_POSITION})')
_EXACT = re.compile(r'一個字(?:也|都)不要改|原字(?:照用|採用)|逐字(?:採用|照用|照抄)|照抄(?:那|這)一句|原文照用')
_DRAFT = re.compile(r'(?:擬|寫|提供|給我|想|只回|只給).{0,24}(?:收尾|結尾|措辭|說法|句|版本|文案)')
_OPENING_DRAFT = re.compile(r'(?:擬|寫|提供|給我|想|只回|只給).{0,24}(?:開場白|開頭)')
_TONE_EDIT = re.compile(r'短一點|簡短一點|精簡一點|再簡短|太(?:長|客套|正式)了|'
                        r'(?:親切|口語|自然|溫和)一點|(?:修改|修訂|改寫)後的(?:文字|版本|句子)')
_ORDINAL = re.compile(rf'(?:我)?(?:選擇|選|採用|用|改用)?第\s*({_NUMBER})\s*[句種個版](?:收尾|版本)?'
                      rf'(?:[，,、]\s*({_STYLE})(?:版)?)?')
_PREFIX = re.compile(r'(?:(?P<n>[1-6])[.、)]\s*|[-*•]\s+)'
                     rf'|(?:(?:\*\*)?(?P<style>{_STYLE})(?:版)?(?:\*\*)?[：:](?:\*\*)?\s*)')
_PLURAL = re.compile(r'(?:[二兩三四五六2-6]|幾|多)[個種句款版行]|不同(?:的)?(?:版本|說法)')
_INTRO = re.compile(r'(?:可以[，,]\s*)?(?:以下|下面|這裡)(?:是|有|提供).{0,24}[：:]')
_PASTE = re.compile(r'新句(?:是|為)[：:]?\s*「(.+)」')
_LITERAL = re.compile(rf'(?P<position>{_POSITION})請逐字採用「(?P<literal>[^\r\n]+)」')
_MENU_POSITION = re.compile(rf'(?:只|請只)(?:替換|更換|換|改)(?P<position>{_POSITION})')
_PRESENT = re.compile(r'(?:請)?先(?:讓我選|列出候選(?:句)?|給我選)|'
                      r'(?:請)?照抄你剛才(?:寫|給|提供)的[兩二三四五六2-6]句|(?:請)?(?:用編號列出|重新編號|只列原句)|'
                      rf'(?:這次|請)?(?:把)?(?:{_STYLE})(?:版)?(?:放|排)(?:在)?第{_NUMBER}|'
                      r'(?:請)?(?:把)?順序(?:倒過來|反過來|對調)|換個順序')
_SHORT = re.compile(rf'(?:就|我)?(?:選擇|選|採用|用|改用|改選)?(?:現在清單的|剛才清單的)?第\s*({_NUMBER})\s*[句種個版]'
                    rf'(?:[，,、]\s*({_STYLE})版?)?(?:[，,]\s*(?:請)?逐字(?:使用|採用|照用))?[。！]?')
_STYLE_ONLY = re.compile(rf'(?:我|就)?(?:選擇|選|採用|用|改用)?({_STYLE})(?:版|的那句)[。！]?')
_SCOPED_PICK = re.compile(rf'(?P<position>{_POSITION})(?:請)?(?:逐字)?(?:照抄|採用|用)'
                          rf'(?:你剛才|目前清單|現在清單)(?:重新編號後)?的第({_NUMBER})[句個種]'
                          rf'(?:[（(]({_STYLE})版?[）)])?[。！]?')
_MENU_ROW = re.compile(r'^\s*([1-6])[.)、]\s*(.+)$')
_STYLE_ORDINAL = re.compile(rf'({_STYLE})(?:版)?的?第({_NUMBER})[種個句版]|'
                            rf'第({_NUMBER})[種個句版](?:是|為|用|的|[（(：:]\s*)?({_STYLE})(?:版)?')
_STYLE_PAIR = re.compile(rf'({_STYLE})(?:版)?(?:那句|的那句)?[，、\s]*(?:或是|還是|或)[「『\s]*'
                         rf'({_STYLE})(?:版)?')


def number(token):
    return int(token) if token.isascii() else _DIGITS.index(token) + 1


def split_translation(text):
    if len(text) <= 4000:
        clauses = standalone_clauses(text, comma_before=re.compile(r'\s*(?=(?:請)?只在)'))
        if len(clauses) > 1:
            start, clause, question = clauses[-1]
            if not question and _ADD_ENGLISH.fullmatch(clause):
                return text[:start].rstrip(' \t\r\n，,；;'), True
    return text, False


def request(objective, preserve):
    text = objective.strip()
    if len(text) > 4000 or not (source := prose_revision.SOURCE.match(text)):
        return None
    clauses = standalone_clauses(text[source.end():], comma_before=re.compile(r'\s*'))
    edit = output = None
    for _, clause, question in clauses:
        if question:
            return None
        if match := _EDIT.fullmatch(clause) or _SOURCE_FIRST.fullmatch(clause) or _LITERAL.fullmatch(clause):
            if edit:
                return None
            edit = match
        elif match := prose_revision.OUTPUT.fullmatch(clause):
            if output:
                return None
            output = match
        elif not (_EXACT.fullmatch(clause) or preserve.fullmatch(clause)):
            return None
    if not edit or not output or not (names := prose_revision.filenames(source, output)):
        return None
    if 'literal' in edit.groupdict():
        choice = edit['literal']
    else:
        choice = number(edit['n']) if edit['n'] else None
    return *names, prose_revision.normalize_position(edit['position']), choice


def menu_request(objective, preserve):
    text = objective.strip().removeprefix('我要')
    if len(text) > 4000 or not (source := prose_revision.SOURCE.match(text)):
        return None
    position = output = None
    presenting = False
    for _, clause, question in standalone_clauses(text[source.end():], comma_before=re.compile(r'\s*')):
        if question:
            return None
        if not position and (match := _MENU_POSITION.fullmatch(clause)):
            position = prose_revision.normalize_position(match['position'])
        elif not output and (match := prose_revision.OUTPUT.fullmatch(clause)):
            output = match
        elif _PRESENT.fullmatch(clause):
            presenting = True
        elif not preserve.fullmatch(clause):
            return None
    if presenting and position and output and (names := prose_revision.filenames(source, output)):
        return *names, position, None


def _option_index(text, options):
    text = text.strip().removeprefix('- ').removeprefix('• ')
    label = _PREFIX.match(text)
    style = label['style'] if label else None
    if style:
        text = text[label.end():]
    if text.startswith('「') and text.endswith('」'):
        text = text[1:-1]
    matches = [i for i, (value, original_style) in enumerate(options)
               if text == value and not (style and original_style and style != original_style)]
    return matches[0] if len(matches) == 1 else None


def _display_order(menu, options):
    """Return the original option index for each numbered slot actually displayed."""
    slots = {}
    for line in menu.splitlines():
        if row := _MENU_ROW.fullmatch(line):
            index = _option_index(row[2], options)
            if index is None or int(row[1]) in slots:
                return {}
            slots[int(row[1])] = index
    if not slots:
        for block in re.split(r'\r?\n\s*\r?\n', menu):
            displayed = [_option_index(raw, options) for raw in block.splitlines()]
            if len(displayed) == len(options) and None not in displayed:
                if slots:
                    return {}
                slots = dict(enumerate(displayed, 1))
    if not slots:
        for match in _STYLE_ORDINAL.finditer(menu):
            style, ordinal = (match[1], match[2]) if match[1] else (match[4], match[3])
            matches = [i for i, (_, label) in enumerate(options) if label == style]
            slot = number(ordinal)
            if len(matches) != 1 or slot in slots:
                return {}
            slots[slot] = matches[0]
    if not slots and len(options) == 2:
        pairs = _STYLE_PAIR.findall(menu)
        if len(pairs) == 1:
            labels = [style for _, style in options]
            for slot, style in enumerate(pairs[0], 1):
                if labels.count(style) == 1:
                    slots[slot] = labels.index(style)
    if set(slots) == set(range(1, len(options)+1)) and len(set(slots.values())) == len(options):
        return slots
    return {}


def chat_choice(db, sid, answer, key, preserve):
    resolved = choice_context(db, sid, answer['request'], answer['user_id'], key, preserve)
    if resolved:
        objective, pin = resolved
        pin['chat_choice']['selection'] = _answer_reference(answer)
        return objective, {**pin, 'answer_id': answer['id']}


def choice_context(db, sid, request_text, before, key, preserve):
    from .autonomy_status import _latest_completed_answer
    text, bilingual = split_translation(request_text.strip())
    short, named = _SHORT.fullmatch(text), _STYLE_ONLY.fullmatch(text)
    scoped = _SCOPED_PICK.fullmatch(text)
    if not short and not named and not scoped:
        return None
    menu = None
    trail = []
    confirmations = []
    while len(trail) < 6:
        pair = _latest_completed_answer(db, sid, before)
        if not pair:
            return None
        turn, context = pair
        if context.get('image_inputs'):
            return None
        pin = context.get('autonomous_goals', {}).get(key)
        previous_request, previous_bilingual = split_translation(turn['request'])
        if isinstance(pin, dict) and 'chat_choice' not in pin and pin.get('mode') in (*CHOICE_MODES, MENU):
            menu = menu if menu is not None else turn
            bilingual |= previous_bilingual
            break
        clauses = standalone_clauses(turn['request'], comma_before=re.compile(r'\s*'))
        if clauses and all(not question and _PRESENT.fullmatch(c) for _, c, question in clauses):
            menu = menu if menu is not None else turn
        elif text.startswith(('改用', '改選')) and (_SHORT.fullmatch(previous_request)
                                                or _STYLE_ONLY.fullmatch(previous_request)):
            bilingual |= previous_bilingual
            if menu is None:
                confirmations.append(turn)
        else:
            return None
        trail.append(_answer_reference(turn))
        before = turn['user_id']
    else:
        return None
    origin = (menu_request if pin['mode'] == MENU else request)(previous_request, preserve)
    if not origin or origin[3] is not None or pin['name'] != origin[0]:
        return None
    if scoped and prose_revision.normalize_position(scoped['position']) != origin[2]:
        return None
    ref, options = previous(db, sid, turn['user_id'], whole_options=True)
    if not ref or len(options) < 2:
        return None
    if pin.get('suggestion') is not None and ref != pin['suggestion']:
        original, _ = previous(db, sid, turn['user_id'])
        if original != pin['suggestion']:
            return None
    order = _display_order(menu['content'], options)
    for response in confirmations:
        if displayed := _display_order(response['content'], options):
            menu, order = response, displayed
            break
        if any(_MENU_ROW.match(line) for line in response['content'].splitlines()):
            menu, order = response, {}
            break
    if scoped or short:
        slot = number(scoped[2] if scoped else short[1])
    else:
        matching = [i for i, original in order.items() if options[original][1] == named[1]]
        slot = matching[0] if len(matching) == 1 else None
    selected = order.get(slot)
    requested_style = scoped[3] if scoped else short[2] if short else named[1]
    if selected is not None and requested_style and requested_style != options[selected][1]:
        selected = None
    source, dest, position, _ = origin
    sentence = options[selected][0] if selected is not None else None
    instruction = f'逐字採用「{sentence}」' if sentence else '採用你剛才建議的那一句'
    objective = f'請用剛才交付的「{source}」。{position}請{instruction}，其他文字照舊，另存為「{dest}」。'
    if request(objective, preserve) != (source, dest, position, sentence):
        return None
    proof = {'menu': _answer_reference(menu), 'origin': _answer_reference(turn), 'intervening': trail, 'displayed': slot,
             'original': selected + 1 if selected is not None else None}
    if bilingual:
        objective += ENGLISH_CLAUSE
    return objective, {**pin, 'mode': prose_revision.BILINGUAL if bilingual else MODE,
                       'suggestion': ref, 'chat_choice': proof}


def _answer_reference(row):
    return {'id': row['id'], 'sha256': hashlib.sha256(row['content'].encode()).hexdigest(),
            'user_id': row['user_id'], 'request_sha256': hashlib.sha256(row['request'].encode()).hexdigest()}


def previous(db, sid, before=None, *, whole_options=False):
    from .autonomy_status import _latest_completed_answer
    pair = _latest_completed_answer(db, sid, before)
    if not pair:
        return None, []
    row, context = pair
    text = row['content']
    if len(text) > 2000 or context.get('image_inputs') or prose_revision.SOURCE.match(row['request']):
        return None, []
    pin = _answer_reference(row)
    # A request such as "短一點" only revises a suggestion if the preceding turns were drafting it.
    turn = row
    trail = []
    while not (_DRAFT.search(turn['request']) or whole_options and _OPENING_DRAFT.search(turn['request'])):
        if (len(trail) >= 6 or not _TONE_EDIT.search(turn['request'])
                or not (prior := _latest_completed_answer(db, sid, turn['user_id']))):
            return None, []
        turn, prior_context = prior
        if prior_context.get('image_inputs') or prose_revision.SOURCE.match(turn['request']):
            return None, []
        trail.append(_answer_reference(turn))
    if trail:
        pin['previous_drafts'] = trail
    options = []
    lines = [raw.strip() for raw in text.splitlines() if raw.strip()]
    if lines and _INTRO.fullmatch(lines[0]):
        lines = lines[1:]
    plural = _PLURAL.search(row['request'])
    if plural and len(lines) == 1 and not _PREFIX.match(lines[0]):
        line = lines[0]
        ends = [0, *prose_revision.sentence_ends(line, 0, len(line)), len(line)]
        lines = [line[a:b].strip() for a, b in zip(ends, ends[1:]) if line[a:b].strip()]
    grouped = (whole_options and plural and len(lines) > 1
               and ('每行' in row['request'] or all(_PREFIX.match(line) for line in lines)))
    for line in lines:
        style = None
        if prefix := _PREFIX.match(line):
            if prefix['n'] and int(prefix['n']) != len(options) + 1:
                return pin, []
            style = prefix['style']
            line = line[prefix.end():]
            if not style and (label := _PREFIX.match(line)) and label['style']:
                style, line = label['style'], line[label.end():]
        if len(line) >= 2 and (line[0], line[-1]) in (('「', '」'), ('『', '』'), ('“', '”')):
            line = line[1:-1]
        if (not line or line[-1] not in '。！？.!?' or not grouped and prose_revision.span(line, '第一句') != (0, len(line))
                or (len(lines) > 1 and not prefix and not plural)):
            return pin, []
        if len(options) >= 6:
            return pin, []
        options.append((line, style))
    for index, (line, style) in enumerate(options):
        if not style:
            labels = re.findall(rf'第[{index+1}{_DIGITS[index]}][種句個版](?:寫得|用|採|要|是)?({_STYLE})',
                                row['request'])
            if len(labels) == 1:
                options[index] = line, labels[0]
    return pin, options


def resolve(db, sid, edit, pin, notes, body):
    source, dest, position, choice = edit
    if body is None or not (bounds := prose_revision.span(body, position)):
        return f'無法核對「{source}」中要替換的{position}，請確認原交付版本。'
    options = []
    if ref := pin['suggestion']:
        whole = 'chat_choice' in pin or pin['mode'] == prose_revision.BILINGUAL
        actual, options = previous(db, sid, ref['id'] + 1, whole_options=whole)
        if actual != ref:
            raise ValueError('聊天建議的原始回答已變更。')
        if pin['mode'] == prose_revision.BILINGUAL and (menu := pin.get('chat_choice', {}).get('menu')):
            from .autonomy_status import _latest_completed_answer
            displayed = _latest_completed_answer(db, sid, menu['id'] + 1)
            if not displayed or _answer_reference(displayed[0]) != menu:
                raise ValueError('聊天中實際顯示的候選已變更。')
            if order := _display_order(displayed[0]['content'], options):
                options = [options[order[slot]] for slot in range(1, len(options) + 1)]
    replacement = choice if isinstance(choice, str) else None
    if choice is None and len(options) == 1:
        choice = 1
    unclear = False
    for text in notes:
        reply = text.strip().removesuffix('。')
        if pin['mode'] == prose_revision.BILINGUAL:
            reply = reply.removeprefix('改選')
        if selected := _ORDINAL.fullmatch(reply):
            choice, replacement, unclear = number(selected[1]), None, False
            if selected[2] and (choice > len(options) or selected[2] != options[choice-1][1]):
                choice = None
        elif exact := _PASTE.fullmatch(reply):
            replacement, unclear = exact[1], False
        elif renamed := prose_revision.OUTPUT.fullmatch(reply):
            try:
                dest = prose_revision.filename(renamed)
            except ValueError:
                dest = ''
        else:
            choice, replacement, unclear = None, None, True
    if unclear:
        return '已暫停交付。請確認要採用的候選編號，或用「新句是」附上引號內的完整句子。'
    if not dest.lower().endswith('.txt') or dest.casefold() == source.casefold():
        return '請提供另一個有效的 TXT 檔名。'
    if replacement is None:
        if not options:
            return '無法從前一則回覆辨認候選句。請用「新句是」附上引號內的完整句子。'
        if not choice or choice > len(options):
            shown = '\n'.join(f'{i}. {text[:100]}' + ('…' if len(text) > 100 else '')
                              for i, (text, _) in enumerate(options, 1))
            question = '要採用哪一句？請回覆「選第幾句」。'
            if 'chat_choice' in pin:
                question = '請依下列已核對的原文重新選一次，例如回覆「選第二句」。'
            return question + '\n' + shown
        replacement = options[choice-1][0]
    return dest, bounds, replacement


def plan(db, sid, objective, pin, notes, prior, body, preserve, mark):
    note = '核對原交付與聊天原句。'

    def ask(question):
        return {'tool': 'ask', 'args': {'question': question}, 'note': note}, None

    selected = resolve(db, sid, request(objective, preserve), pin, notes, body)
    if isinstance(selected, str):
        return ask(selected)
    dest, bounds, replacement = selected
    left, right = bounds
    content = body[:left] + replacement + body[right:]
    try:
        artifacts.payload(dest, content)
    except ValueError:
        return ask('替換後的內容超出可交付範圍，請確認新句或調整原稿。')
    args = {'filename': dest, 'content': content}
    for step in prior:
        saved = step['action']
        if saved['tool'] == 'write_artifact' and saved['args']['filename'].casefold() == dest.casefold():
            if saved['args'] != args or step['observation'].get(mark) != pin:
                return ask('上一版已保存。請用「另存為」提供新檔名。')
            return {'tool': 'deliver', 'args': {'filenames': [dest], 'report': f'已逐字採用選定的句子，交付「{dest}」。'},
                    'note': note}, {dest.casefold(): content}
    return {'tool': 'write_artifact', 'args': args, 'note': note}, None
