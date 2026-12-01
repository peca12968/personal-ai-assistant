"""Validate, render and deliver incomplete settings for a local HTML game."""
from . import web_game


LIMITS = {'seconds': (5, 60), 'slots': (2, 9), 'rounds': (3, 8)}
DEFAULTS = {'seconds': 15, 'slots': 4, 'rounds': 4}
UNITS = {'seconds': '秒', 'slots': '格', 'rounds': '關'}
LABELS = {'seconds': '時限', 'slots': '格數', 'rounds': '關卡數'}
_FIELDS = {'reaction_v2': ('seconds', 'slots'), 'memory_v1': ('rounds',)}
_INVALID = '遊戲設定或待補的欄位無法核對。'


def valid_value(key, value):
    low, high = LIMITS[key]
    return type(value) is int and low <= value <= high


def render(draft):
    if not isinstance(draft, dict) or set(draft) != {'game', 'options'}:
        raise ValueError(_INVALID)
    game, options = draft['game'], draft['options']
    keys = _FIELDS.get(game.get('kind')) if isinstance(game, dict) and isinstance(game.get('kind'), str) else None
    if (not keys or set(game) != {'kind', 'title', *keys}
            or not isinstance(title := game['title'], str) or not 1 <= len(title) <= 40
            or title != title.strip() or not title.isprintable() or not isinstance(options, dict)):
        raise ValueError(_INVALID)
    pending = [key for key in keys if game[key] is None]
    if set(options) != set(pending):
        raise ValueError(_INVALID)
    for key in keys:
        if key in pending:
            values = options[key]
            if (not isinstance(values, list) or len(values) == 1 or len(values) > 10
                    or not all(valid_value(key, value) for value in values) or len(values) != len(set(values))):
                raise ValueError(_INVALID)
        elif not valid_value(key, game[key]):
            raise ValueError(_INVALID)
    if pending:
        key = pending[0]
        unit = UNITS[key]
        choices = '或 '.join(f'{value} {unit}' for value in options[key])
        low, high = LIMITS[key]
        prompt = f'{LABELS[key]}要用 {choices}？' if choices else f'請回覆{LABELS[key]}，可用 {low} 至 {high} {unit}。'
        known = '、'.join(f'{game[field]} {UNITS[field]}' for field in keys if field not in pending)
        status = f'已保留「{title}」的{"反應" if game["kind"] == "reaction_v2" else "記憶"}玩法'
        return f'{status}{f"及{known}" if known else ""}。{prompt}', {'tool_pending': pending}
    if game['kind'] == 'memory_v1':
        output = f'「{title}」已建立。{web_game.memory_description(game)}'
    else:
        output = f'「{title}」已建立，{game["seconds"]} 秒、{game["slots"]} 格。可試玩或下載 HTML。'
    return output, {'game': game}
