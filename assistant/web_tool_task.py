"""Bind a local model's tool selection to the current, explicitly submitted request."""
import json
import re
import unicodedata

from . import web_game_choice, web_game_draft
from .acceptance import strict_json


SCOPE = 'local_web_tool_task'
FIELD = 'web_tool_task'
EVIDENCE = 'web_tool_evidence'
METHOD = 'web_tool_task_v1'
BINDING_ERROR = '工具選擇或參數無法與本輪要求核對。'
_REQUEST = re.compile(r'(?:請 *)?(?:用|使用)工具(?:處理|完成)[：:] *(.+)', re.DOTALL)
_COUNT = re.compile(r'(?:最近|最新|最後|前)\s*([0-9]+|[一二兩三四五六七八九十百千萬]+)\s*(?:筆|次|個)')
_LINES = re.compile(r'第\s*([1-9][0-9]{0,5})(?:\s*[-–到至]\s*([1-9][0-9]{0,5}))?\s*行')
_FIRST = re.compile(r'前\s*([1-9][0-9]{0,5})\s*行')
_GIT_TERMS = re.compile(r'提交|版本|\bcommit(?:s)?\b', re.I)
_LOCAL_TERMS = re.compile(r'本機|本地|F\s*(?:槽|:)', re.I)
_GAME_TERMS = re.compile(r'遊戲|亮燈|燈號|點亮|格子|關卡|反應|記憶')
_MISSING = {
    '儲存庫': '請提供要查閱的 GitHub 公開庫名稱。目前可查 peca12968/personal-ai-assistant。',
    '筆數': '請確認要查最近幾筆提交，可指定 1 至 5 筆。',
    '檔名': '要核對哪份檔案？請提供完整路徑，例如 README.md。',
    '行號': '要讀取檔案的第幾行？請提供起迄行號。',
    '算式': '請提供要計算的完整算式，包含括號及運算符號。',
    '玩法': '你想做亮燈就按的反應遊戲，還是看完順序再按的記憶遊戲？',
    '名稱': '請確認要採用的遊戲名稱。',
    '秒數': '請確認遊戲的時限。',
    '格數': '請確認遊戲的格數。',
    '關數': '請確認遊戲的關數。',
}
GUIDANCE = (
    '你只選本輪的一個工具。只回 JSON，不回結論、程式碼或指令。程式會執行並驗證。'
    '本機專案最近提交回 {"工具":"本機提交","筆數":3}。查 peca12968/personal-ai-assistant 的公開提交回 '
    '{"工具":"公開庫提交","筆數":3}。找最近哪一筆改到檔案並讀原文回 '
    '{"工具":"公開庫變更","筆數":3,"檔名":"README.md","起行":1,"迄行":3}。'
    '若此工具缺檔名或行號，保留已明列欄位，缺檔名填 null，缺行號將起行和迄行都填 null。'
    '只在本輪明列該公開庫時查遠端。筆數1至5，未指定用3。路徑照抄，行號從1起。'
    '精確計算回 {"工具":"精確計算","算式":"(7+2)*3"}，逐字取使用者已寫的完整算式。'
    '試玩遊戲回 {"工具":"遊戲","設定":{"玩法":"記憶","名稱":"記憶遊戲","關數":4}} '
    '或 {"工具":"遊戲","設定":{"玩法":"反應","名稱":"反應遊戲","秒數":15,"格數":4}}。'
    '記憶遊戲3至8關，反應遊戲5至60秒、2至9格；保留明列設定。'
    '玩法與名稱已定時，秒數、格數或關數若有相互衝突的選項或使用者要求稍後決定，該欄填 null，其餘照留。'
    '若缺少必要資料或有衝突，只問一項，如 {"工具":"待確認","欄位":"行號"}。'
    '欄位限儲存庫、筆數、檔名、行號、算式、玩法、名稱、秒數、格數、關數。'
    '多件獨立工作、私人庫、發布、執行自訂程式或其他不支援的要求回 {"工具":"不支援"}。'
)


def proposal_plan(question, *, current=False):
    if isinstance(question, str) and len(question) <= 1200 and (match := _REQUEST.fullmatch(question)) and match[1].strip():
        scope = {'request': question}
        if current:
            scope['version'] = 2
        return scope
    return None


def _count_matches(text, proposed):
    counts = _COUNT.findall(text)
    if not counts:
        return proposed == 3
    chinese = dict(zip('一二兩三四五', (1, 2, 2, 3, 4, 5), strict=True))
    return all((int(count) if count.isascii() else chinese.get(count)) == proposed for count in counts)


def _line_spans(text):
    spans = {(int(first), int(last or first)) for first, last in _LINES.findall(text)}
    spans.update((1, int(last)) for last in _FIRST.findall(text))
    return spans


def _game_options(body, game, *, check_alternatives):
    from scripts.daily_counts import COUNT, number

    visible = re.sub(r'「[^」]*」|『[^』]*』|"[^"]*"', '', body)
    explicit = re.findall(r'(?:名稱(?:是|為)?|名字(?:是|為)?|命名為?|叫|(?:造|做|製作)(?:一個|一款)?)'
                          r'\s*[「『"]([^」』"]+)[」』"]', body)
    title = game['title']
    if explicit and set(explicit) != {title}:
        return None
    if title not in body and title not in ('記憶遊戲', '反應遊戲'):
        return None
    numeric = unicodedata.normalize('NFKC', visible)
    options = {}
    value_pattern = r'(?:[0-9.]+|[零一二兩三四五六七八九十百千萬]+)'
    for key, unit in web_game_draft.UNITS.items():
        if key in game and (check_alternatives or game[key] is None):
            clauses = re.findall(rf'(?:{value_pattern}\s*[或、]\s*)*{value_pattern}\s*{unit}', numeric)
            values = [value for clause in clauses for value in re.findall(value_pattern, clause)]
        else:
            values = re.findall(rf'({value_pattern})\s*{unit}', numeric)
        if any(not re.fullmatch(COUNT, value) for value in values):
            return None
        if key not in game:
            if values:
                return None
            continue
        numbers = list(dict.fromkeys(number(value) for value in values))
        label = web_game_draft.LABELS[key]
        undecided = re.search(rf'(?:{label}|{unit}數)\s*(?:先)?\s*(?:待確認|未定|不定|還沒決定|稍後決定)', numeric)
        if check_alternatives and game[key] is not None and (
            (len(numbers) > 1 and game[key] in numbers) or (not numbers and undecided)
        ):
            game[key] = None
        if game[key] is None:
            if not all(web_game_draft.valid_value(key, value) for value in numbers) or (
                len(numbers) < 2 and (numbers or not undecided)
            ):
                return None
            options[key] = numbers
        elif set(numbers or [web_game_draft.DEFAULTS[key]]) != {game[key]}:
            return None
    return options


def _literal(text, value, adjacent):
    return bool(re.search(rf'(?<![{adjacent}]){re.escape(value)}(?![{adjacent}])', text))


def github_query(draft):
    from . import github_change

    if not isinstance(draft, dict) or set(draft) != {'count', 'path', 'lines'}:
        raise ValueError(BINDING_ERROR)
    count, path, lines = draft['count'], draft['path'], draft['lines']
    if (type(count) is not int or not 1 <= count <= 5
            or (path is not None and (not isinstance(path, str) or not 1 <= len(path) <= 200))
            or (lines is not None and (not isinstance(lines, list) or len(lines) != 2
                or not all(type(value) is int and 1 <= value <= 999999 for value in lines)))):
        raise ValueError(BINDING_ERROR)
    start, end = lines or (1, 1)
    request = (f'查看 GitHub 公開庫最近{count}筆提交，找出最近一筆有改到「{path or "README.md"}」的提交，'
               f'並讀取第{start}–{end}行。')
    if github_change.request(request) is None:
        raise ValueError(BINDING_ERROR)
    return request if path is not None and lines is not None else None


def github_question(draft):
    pending = [key for key in ('path', 'lines') if draft[key] is None]
    scope = [f'最近 {draft["count"]} 筆提交']
    if draft['path'] is not None:
        scope.append(f'「{draft["path"]}」')
    if draft['lines'] is not None:
        start, end = draft['lines']
        scope.append(f'第 {start} 行' if start == end else f'第 {start}–{end} 行')
    prompt = ('請提供完整路徑，例如檔名是「README.md」。' if pending[0] == 'path' else
              '請直接回覆要讀取的第幾行，例如「第 1–3 行」。')
    return f'已記下{"、".join(scope)}。{prompt}', pending


def github_metadata(evidence):
    if source := evidence['source']:
        return {'github_file': {key: source[key] for key in ('commit', 'path', 'start', 'end')}}
    observed = evidence['observations']
    if observed and observed[-1]['entry'] != observed[-1]['parent_entry']:
        return {'github_commits': [evidence['listing']['commits'][len(observed) - 1]['commit']]}
    return {}


def _choice(plan, raw):
    from . import chat_calculation, github_public

    if not isinstance(plan, dict) or proposal_plan(plan.get('request'), current='version' in plan) != plan:
        raise ValueError(BINDING_ERROR)
    body = _REQUEST.fullmatch(plan['request'])[1]
    text = unicodedata.normalize('NFKC', body)
    try:
        choice = strict_json(raw) if isinstance(raw, str) and len(raw) <= 1400 else None
    except (ValueError, RecursionError):
        choice = None
    if not isinstance(choice, dict):
        raise ValueError(BINDING_ERROR)
    action = choice.get('工具')
    if action == '不支援' and set(choice) == {'工具'}:
        return action, '目前可查本機或指定公開庫的提交、查改動原文、精確計算與製作單人 HTML 遊戲。'
    if action == '待確認' and set(choice) == {'工具', '欄位'}:
        if isinstance(field := choice['欄位'], str) and field in _MISSING:
            return action, _MISSING[field]
    if (action == '遊戲' and set(choice) == {'工具', '設定'} and _GAME_TERMS.search(text)
            and isinstance(setting := choice['設定'], dict)):
        names = {'秒數': 'seconds', '格數': 'slots', '關數': 'rounds'}
        blanks = {name: names[name] for name, value in setting.items() if name in names and value is None}
        populated = {**setting, **{name: web_game_draft.DEFAULTS[field] for name, field in blanks.items()}}
        game_plan = {'request': '用模型製作遊戲：' + body}
        output, game = web_game_choice.proposal(game_plan, json.dumps(populated, ensure_ascii=False))
        if game is not None:
            game.update(dict.fromkeys(blanks.values()))
            if (options := _game_options(body, game, check_alternatives=plan.get('version') == 2)) is not None:
                if options:
                    return '遊戲待補資料', {'game': game, 'options': options}
                return action, (output, game)
    if action == '精確計算' and set(choice) == {'工具', '算式'} and isinstance(expression := choice['算式'], str):
        clean = expression.translate(chat_calculation.TRANSLATION)
        clean = re.sub(r'\s+', '', clean)
        request = f'計算 {clean}，只輸出結果'
        body_math = re.sub(r'\s+', '', body.translate(chat_calculation.TRANSLATION))
        if chat_calculation.parse_request(request) is not None and _literal(body_math, clean, r'0-9.+*/()\-'):
            return action, request
    if action in ('本機提交', '公開庫提交', '公開庫變更'):
        count = choice.get('筆數')
        if type(count) is not int or not 1 <= count <= 5 or not _count_matches(text, count) or not _GIT_TERMS.search(text):
            raise ValueError(BINDING_ERROR)
        # Only the configured public repository may be addressed by this tool.
        # Its identifying text must be present in the current user message.
        remote = (_literal(text, github_public.REPOSITORY, r'A-Za-z0-9._/\-')
                  and not re.search(r'私人庫|私有庫|(?:不要|禁止)查(?:閱|詢)?\s*(?:GitHub|遠端)', text, re.I))
        if (action == '本機提交' and set(choice) == {'工具', '筆數'} and _LOCAL_TERMS.search(text)
                and not remote and 'github' not in text.casefold()):
            return action, f'查看本機專案最近{count}次提交。'
        if action == '公開庫提交' and set(choice) == {'工具', '筆數'} and remote:
            return action, f'查看 GitHub 公開庫最近{count}筆提交。'
        if action == '公開庫變更' and set(choice) == {'工具', '筆數', '檔名', '起行', '迄行'} and remote:
            path, start, end = choice['檔名'], choice['起行'], choice['迄行']
            spans = _line_spans(text)
            if path is not None and (not isinstance(path, str) or not path or not _literal(body, path, r'A-Za-z0-9._/\-')):
                raise ValueError(BINDING_ERROR)
            if start is None and end is None:
                lines = list(next(iter(spans))) if len(spans) == 1 else None
            elif type(start) is int and type(end) is int and spans == {(start, end)}:
                lines = [start, end]
            else:
                raise ValueError(BINDING_ERROR)
            draft = {'count': count, 'path': path, 'lines': lines}
            if canonical := github_query(draft):
                return action, canonical
            return '公開庫待補資料', draft
    raise ValueError(BINDING_ERROR)


def execute(plan, raw, work, cancel):
    from scripts.learning.runtime import report_chat_stage, require_web_model
    from . import github_change, github_public, project_history

    require_web_model('chat')
    action, request = _choice(plan, raw)
    report_chat_stage('chat_finalizing')
    if action == '本機提交':
        evidence = project_history.capture(request, work, cancel)
    elif action == '公開庫提交':
        evidence = github_public.capture(request, work, cancel)
    elif action == '公開庫變更':
        evidence = github_change.capture(request, cancel)
    else:
        evidence = None
    output, _ = _render(action, request, evidence, cancel)
    return output, evidence


def _render(action, request, evidence, cancel):
    from . import chat_calculation, github_change, github_public, project_history

    lookup = {'本機提交': project_history, '公開庫提交': github_public, '公開庫變更': github_change}.get(action)
    if lookup is not None:
        if not isinstance(evidence, dict) or evidence.get('request') != request:
            raise ValueError(BINDING_ERROR)
        output, _ = lookup.evaluate(evidence)
        if action == '公開庫提交':
            return output, {'github_commits': [row['commit'] for row in evidence['commits']], 'github_list': True}
        if action == '公開庫變更':
            return output, github_metadata(evidence)
        return output, {}
    if evidence is not None:
        raise ValueError(BINDING_ERROR)
    if action == '遊戲':
        output, game = request
        return output, {'game': game, 'game_proposal': True}
    if action == '公開庫待補資料':
        output, pending = github_question(request)
        return output, {'tool_pending': pending}
    if action == '遊戲待補資料':
        return web_game_draft.render(request)
    if action == '精確計算':
        output, _ = chat_calculation.evaluate(chat_calculation.parse_request(request), cancel)
        return output, {}
    return request, {}


def replay(plan, raw, evidence):
    return _render(*_choice(plan, raw), evidence, None)


def saved_metadata(db, mid, context):
    from .response_delivery import read_db

    try:
        receipt = read_db(db, mid)
        if receipt is not None:
            _, metadata = replay(context[FIELD], receipt['raw_answer'], context[EVIDENCE])
            return metadata
    except ValueError:
        pass
    return {}


def saved_lookup(db, mid, context, matches):
    from .response_delivery import read_db

    evidence = context.get(EVIDENCE)
    if (context.get('context_scope') == SCOPE and isinstance(evidence, dict)
            and matches(evidence.get('request')) is not None and read_db(db, mid) is not None):
        return evidence
    return None


def saved_draft(db, mid, context):
    from .response_delivery import read_db

    if context.get('context_scope') == SCOPE and (receipt := read_db(db, mid)) is not None:
        action, value = _choice(context[FIELD], receipt['raw_answer'])
        if action in ('公開庫待補資料', '遊戲待補資料'):
            return value
    return None
