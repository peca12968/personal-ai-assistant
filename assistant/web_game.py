"""Validate the parameters for a locally playable browser game."""
import re

from . import local_answer_receipts
from .acceptance import strict_json


MODE = 'local_web_game'
FIELD = 'web_game'
SCOPE = 'local_web_game_proposal'
METHOD = 'web_game_proposal_v1'
BINDING_ERROR = '遊戲設定與保存的使用者需求不符。'
GUIDANCE = (
    '為本機反應遊戲範本選設定。只回 JSON，不要程式碼、HTML、檔名或發布指令。'
    '本輪要求可指定名稱（最多40字）、整數秒數（5到60）、整數格數（2到9）。保留使用者指定的每一值。'
    '未指定則用名稱「反應遊戲」、15秒、4格。回 {"名稱":"太空訊號","秒數":12,"格數":6}。'
    '欄位明確有互相矛盾或未決的選項時，回 {"待確認":"名稱"}，也可填「秒數」或「格數」。'
    '要求的值超出範圍，或需要範本沒有的玩法或操作時，回 {"無法製作":true}。'
)
_REQUEST = re.compile(r'(?:請)? *製作 *(?:HTML *)?反應遊戲 *「([^「」\r\n]{1,40})」 *[，,] *'
                      r'時限 *([0-9０-９]{1,2}) *秒[。.]?', re.I)
_MEMORY = re.compile(r'(?:請)? *製作 *(?:HTML *)?記憶遊戲 *「([^「」\r\n]{1,40})」 *[，,] *'
                     r'共 *([3-8３-８]) *關[。.]?', re.I)
_SNAKE = re.compile(
    r'(?:請 *)?(?:幫我 *)?(?:製作|做) *(?:一(?:款|個) *)?(?:HTML *)?貪食蛇(?:遊戲)?'
    r'(?: *「(?P<title>[^「」\r\n]{1,40})」)?'
    r'(?: *[，,] *棋盤 *(?P<width>[0-9０-９]{1,2}) *[×xX] *(?P<height>[0-9０-９]{1,2}))?'
    r'(?: *[，,] *目標 *(?P<goal>[0-9０-９]{1,2}) *分)?'
    r'(?: *[，,] *(?P<pace>慢速|一般|快速))?[。.!！]?', re.I,
)
_PROPOSAL = re.compile(r'(?:請)?用模型製作反應遊戲[：:] *(.+)', re.DOTALL)
SNAKE_PACE_MS = {'慢速': 280, '一般': 190, '快速': 125}


def plan(question):
    if not isinstance(question, str) or len(question) > 128:
        return None
    if match := _REQUEST.fullmatch(question):
        title, duration = match.groups()
        seconds = int(duration)
        if not 5 <= seconds <= 60:
            return None
        game = {'kind': 'reaction_v1', 'title': title, 'seconds': seconds}
    elif match := _MEMORY.fullmatch(question):
        title, rounds = match.groups()
        game = {'kind': 'memory_v1', 'title': title, 'rounds': int(rounds)}
    elif match := _SNAKE.fullmatch(question):
        title = match['title'] or '貪食蛇'
        game = {'kind': 'snake_v1', 'title': title, 'width': int(match['width'] or 12),
                'height': int(match['height'] or 12), 'goal': int(match['goal'] or 10), 'pace': match['pace'] or '一般'}
        if not valid_snake_game(game):
            return None
    else:
        return None
    return {'request': question, 'game': game} if title.isprintable() and title == title.strip() else None


def memory_description(game):
    return f'記憶遊戲共 {game["rounds"]} 關。看完亮燈順序後，依序點選。可直接試玩或下載 HTML。'


def valid_memory_game(game):
    return (set(game) == {'kind', 'title', 'rounds'} and game['kind'] == 'memory_v1'
            and type(game['rounds']) is int and 3 <= game['rounds'] <= 8
            and isinstance(title := game['title'], str) and 1 <= len(title) <= 40
            and title.isprintable() and title == title.strip())


def valid_snake_game(game):
    return (set(game) == {'kind', 'title', 'width', 'height', 'goal', 'pace'} and game['kind'] == 'snake_v1'
            and isinstance(title := game['title'], str) and 1 <= len(title) <= 40
            and title.isprintable() and title == title.strip()
            and all(type(game[key]) is int and 8 <= game[key] <= 24 for key in ('width', 'height'))
            and type(game['goal']) is int and 1 <= game['goal'] <= 40
            and isinstance(game['pace'], str) and game['pace'] in SNAKE_PACE_MS)


def snake_description(game):
    return (f'貪食蛇棋盤 {game["width"]}×{game["height"]}、{game["pace"]}，目標 {game["goal"]} 分。'
            '用方向鍵或畫面按鈕移動。可直接試玩或下載 HTML。')


def proposal_plan(question):
    if isinstance(question, str) and len(question) <= 800 and (match := _PROPOSAL.fullmatch(question)) and match[1].strip():
        return {'request': question}
    return None


def proposal(saved, raw):
    if not isinstance(saved, dict) or (expected := proposal_plan(saved.get('request'))) is None or saved != expected:
        raise ValueError(BINDING_ERROR)
    try:
        result = strict_json(raw) if isinstance(raw, str) and len(raw) <= 1000 else None
    except (ValueError, RecursionError):
        result = None
    if isinstance(result, dict):
        if set(result) == {'待確認'} and result['待確認'] in ('名稱', '秒數', '格數'):
            return f'請確認要使用的{result["待確認"]}，再把設定補到原本的遊戲需求。', None
        if set(result) == {'無法製作'} and result['無法製作'] is True:
            return '本輪需求超出反應遊戲範本的範圍。範本可設定名稱、5 至 60 秒及 2 至 9 格。', None
        if set(result) == {'名稱', '秒數', '格數'}:
            title, seconds, slots = result['名稱'], result['秒數'], result['格數']
            if (isinstance(title, str) and 1 <= len(title) <= 40 and title.isprintable() and title == title.strip()
                    and type(seconds) is int and 5 <= seconds <= 60 and type(slots) is int and 2 <= slots <= 9):
                return (f'模型建議「{title}」，{seconds} 秒、{slots} 格。確認符合需求後可試玩或下載 HTML。',
                        {'kind': 'reaction_v2', 'title': title, 'seconds': seconds, 'slots': slots})
    raise ValueError('模型回傳的遊戲設定格式或範圍不符，請重試。')


def render_model_answer(saved, raw):
    return proposal(saved, raw)[0]


def evaluate(saved):
    if (not isinstance(saved, dict) or (expected := plan(saved.get('request'))) is None or saved != expected):
        raise ValueError('遊戲設定與原本的要求不符。')
    game = saved['game']
    if game['kind'] == 'memory_v1' and valid_memory_game(game):
        description = memory_description(game)
    elif game['kind'] == 'snake_v1' and valid_snake_game(game):
        description = snake_description(game)
    elif game['kind'] == 'reaction_v1' and type(game['seconds']) is int:
        description = f'遊戲時限 {game["seconds"]} 秒，可直接試玩或下載 HTML。'
    else:
        raise ValueError('遊戲設定與原本的要求不符。')
    output = f'「{game["title"]}」已建立。{description}'
    return output, {'plan': expected, 'output': output}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('遊戲交付紀錄格式不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or question != expected['plan']['request']:
        raise ValueError('回答與保存的遊戲交付紀錄不符。')
    return receipt


def saved_game(db, message_id, context):
    from . import web_game_choice, web_tool_task

    try:
        scope = context.get('context_scope')
        if scope == web_tool_task.SCOPE:
            return web_tool_task.saved_metadata(db, message_id, context).get('game')
        if scope in (SCOPE, web_game_choice.SCOPE):
            from .response_delivery import read_db
            receipt = read_db(db, message_id)
            if receipt is None:
                return None
            if scope == web_game_choice.SCOPE:
                return web_game_choice.proposal(context[web_game_choice.FIELD], receipt['raw_answer'])[1]
            return proposal(context[FIELD], receipt['raw_answer'])[1]
        receipt = local_answer_receipts.checked_row(db, message_id, context, MODE, FIELD, validate)
    except ValueError:
        return None
    return receipt['plan']['game']
