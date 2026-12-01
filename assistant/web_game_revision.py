"""Apply one explicit change to a verified game in the current conversation."""
import re
import unicodedata

from . import local_answer_receipts, web_game, web_game_choice, web_tool_continue, web_tool_task
from scripts.daily_counts import POSITIVE, number


MODE = 'local_web_game_revision'
FIELD = 'web_game_revision'
_SOURCE_ERROR = '找不到同一對話可核對的遊戲。請在上一則遊戲後接續，或指定遊戲編號。'
_DIGITS = rf'(?:[0-9０-９]{{1,2}}|[{POSITIVE}]|[{POSITIVE}]?十[一二三四五六七八九]?)'
_REQUEST = re.compile(
    rf'(?:請)? *(?:把 *)?(?:上一(?:個|款)遊戲|修改 *遊戲 *#(?P<id>[1-9][0-9]{{0,18}})) *(?:的 *)?'
    rf'(?:(?:時限 *|時間 *)?(?:改成|改為) *(?P<seconds>{_DIGITS}) *秒'
    rf'|(?:格數 *)?(?:改成|改為) *(?P<slots>{_DIGITS}) *格'
    rf'|(?:目標分數|目標) *(?:改成|改為) *(?P<goal>{_DIGITS}) *分'
    r'|(?:名稱|名字) *(?:改成|改為) *「(?P<title>[^「」\r\n]{1,40})」)[。.]?'
)


def parse(question):
    if not isinstance(question, str) or len(question) > 128 or not (match := _REQUEST.fullmatch(question)):
        return None
    target = int(match['id']) if match['id'] else None
    if target is not None and target >= 2**63:
        return None
    if (title := match['title']) is not None:
        return (target, 'title', title) if title == title.strip() and title.isprintable() else None
    for field, low, high in (('seconds', 5, 60), ('slots', 2, 9), ('goal', 1, 40)):
        if (raw := match[field]) is not None:
            value = number(unicodedata.normalize('NFKC', raw))
            return (target, field, value) if low <= value <= high else None


def evaluate(plan):
    if (not isinstance(plan, dict) or set(plan) != {'request', 'source_id', 'source_game'}
            or (edit := parse(plan['request'])) is None or type(plan['source_id']) is not int
            or not 1 <= plan['source_id'] < 2**63 or (edit[0] is not None and edit[0] != plan['source_id'])):
        raise ValueError('遊戲修改紀錄與原要求不符。')
    source = plan['source_game']
    if isinstance(source, dict) and web_game.valid_snake_game(source):
        if edit[1] not in ('title', 'goal'):
            raise ValueError('這款貪食蛇可修改名稱或目標分數。')
        game = {**source, edit[1]: edit[2]}
        output = f'「{game["title"]}」新版已建立。{web_game.snake_description(game)}'
        return output, {'plan': plan, 'output': output, 'game': game}
    if isinstance(source, dict) and web_game.valid_memory_game(source):
        if edit[1] != 'title':
            raise ValueError('這款記憶遊戲支援改名稱。要改關卡數，請用新的關卡數製作一款記憶遊戲。')
        game = {**source, 'title': edit[2]}
        output = f'「{game["title"]}」新版已建立。{web_game.memory_description(game)}'
        return output, {'plan': plan, 'output': output, 'game': game}
    if not isinstance(source, dict) or source.get('kind') not in ('reaction_v1', 'reaction_v2'):
        raise ValueError(_SOURCE_ERROR)
    if edit[1] == 'goal':
        raise ValueError('這款反應遊戲可修改名稱、時限或格數。')
    fields = {'kind', 'title', 'seconds'} if source['kind'] == 'reaction_v1' else {'kind', 'title', 'seconds', 'slots'}
    if (set(source) != fields or not isinstance(source['title'], str) or not 1 <= len(source['title']) <= 40
            or source['title'] != source['title'].strip() or not source['title'].isprintable()
            or type(source['seconds']) is not int or not 5 <= source['seconds'] <= 60
            or type(source.get('slots', 4)) is not int or not 2 <= source.get('slots', 4) <= 9):
        raise ValueError(_SOURCE_ERROR)
    game = {**source, 'kind': 'reaction_v2', 'slots': source.get('slots', 4), edit[1]: edit[2]}
    output = f'「{game["title"]}」新版已建立，{game["seconds"]} 秒、{game["slots"]} 格。可試玩或下載 HTML。'
    return output, {'plan': plan, 'output': output, 'game': game}


def validate(receipt, delivered, question):
    if not isinstance(receipt, dict):
        raise ValueError('遊戲修改交付紀錄格式不符。')
    output, expected = evaluate(receipt.get('plan'))
    if output != delivered or expected != receipt or expected['plan']['request'] != question:
        raise ValueError('回答與保存的遊戲修改紀錄不符。')
    return expected


def _source(db, sid, latest, target):
    return db.execute('''SELECT m.id,m.role,CASE WHEN length(CAST(c.payload AS BLOB))<=? THEN c.payload END AS payload,
        r.user_message_id FROM messages m LEFT JOIN answer_contexts c ON c.message_id=m.id
        LEFT JOIN answer_runs r ON r.answer_message_id=m.id
        WHERE m.session_id=? AND m.id<=? AND (? IS NULL OR m.id=?) ORDER BY m.id DESC LIMIT 1''',
        (local_answer_receipts.MAX_JSON_BYTES, sid, latest, target, target)).fetchone()


def _checked_game(db, sid, row, cache):
    # Walk toward older message IDs, comparing each saved source to today's verified row.
    games = {}
    expected = None
    while row is not None:
        mid, role, payload, before = row
        if role != 'assistant' or payload is None:
            raise ValueError(_SOURCE_ERROR)
        if mid in cache:
            game = cache[mid]
            if expected is not None and expected != game:
                raise ValueError(_SOURCE_ERROR)
            cache.update(games)
            return next(iter(games.values()), game)
        context = local_answer_receipts.load_context(payload)
        if not isinstance(context, dict):
            raise ValueError(_SOURCE_ERROR)
        if context.get('response_mode') != MODE:
            if context.get('response_mode') == web_tool_continue.GAME_MODE:
                game = web_tool_continue.saved_result(db, mid, context)['metadata'].get('game')
            elif (context.get('response_mode') == web_game.MODE
                  or context.get('context_scope') in (web_game.SCOPE, web_game_choice.SCOPE, web_tool_task.SCOPE)):
                game = web_game.saved_game(db, mid, context)
            else:
                raise ValueError(_SOURCE_ERROR)
            if game is None or (expected is not None and expected != game):
                raise ValueError(_SOURCE_ERROR)
            cache.update(games)
            cache[mid] = game
            return next(iter(games.values()), game)
        receipt = local_answer_receipts.checked_row(db, mid, context, MODE, FIELD, validate)
        game, plan = receipt['game'], receipt['plan']
        if expected is not None and game != expected:
            raise ValueError(_SOURCE_ERROR)
        if type(before) is not int or not 0 < before < mid:
            raise ValueError(_SOURCE_ERROR)
        games[mid] = game
        row = _source(db, sid, before - 1, parse(plan['request'])[0])
        if row is None or row[0] != plan['source_id']:
            raise ValueError(_SOURCE_ERROR)
        expected = plan['source_game']
    raise ValueError(_SOURCE_ERROR)


def capture(db, sid, question, *, before):
    edit = parse(question)
    if edit is None:
        raise ValueError('請指定遊戲和一個要修改的設定。')
    row = _source(db, sid, before - 1, edit[0])
    game = _checked_game(db, sid, row, {})
    return {'request': question, 'source_id': row[0], 'source_game': game}


def validate_origin(db, sid, user_message_id, plan):
    if capture(db, sid, plan['request'], before=user_message_id) != plan:
        raise ValueError('來源遊戲與保存的修改紀錄不符。')


def saved_game(db, sid, mid, cache):
    try:
        return _checked_game(db, sid, _source(db, sid, mid, mid), cache)
    except ValueError:
        return None
