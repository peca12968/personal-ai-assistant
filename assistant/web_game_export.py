"""Render a checked chat game as a standalone site and optionally save it on disk."""
import hashlib
from html import escape
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import chat_history, web_game, web_game_revision


_PLAYER = Path(__file__).with_name('web_chat') / 'game-player.js'
_SNAKE_PLAYER = _PLAYER.with_name('snake-player.js')


def game_html(store, sid, mid):
    sid = chat_history.session_id(sid)
    if type(mid) is not int or not 1 <= mid < 2**63:
        raise ValueError('請選擇有效的遊戲回答。')
    with store.connect() as db:
        db.execute('BEGIN')
        chat_history.assert_active(db, sid)
        game = web_game_revision.saved_game(db, sid, mid, {})
        if game is None:
            raise ValueError('找不到這段對話中可核對的遊戲版本。')
    title = escape(game['title'])
    style = ''
    if game['kind'] == 'snake_v1':
        instructions = 'snakeInstructions'
        interval = web_game.SNAKE_PACE_MS[game['pace']]
        mount = f'mountSnakeGame(document.getElementById("game"), {game["width"]}, {game["height"]}, {game["goal"]}, {interval});'
        player = _SNAKE_PLAYER.read_text(encoding='utf-8')
        style = '\n.snake-board{display:block;max-width:100%;height:auto;background:#15211f;border-radius:8px}\n' \
                '.snake-controls{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0}'
    else:
        memory = game['kind'] == 'memory_v1'
        instructions = 'memoryInstructions' if memory else 'reactionInstructions'
        mount = (f'mountMemoryGame(document.getElementById("game"), {game["rounds"]});' if memory else
                 f'mountReactionGame(document.getElementById("game"), {game["seconds"]}, {game.get("slots", 4)});')
        player = _PLAYER.read_text(encoding='utf-8')
    return f'''<!doctype html>
<html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{title}</title><style>
:root{{color-scheme:dark;font:18px/1.5 system-ui;background:#121719;color:#eef2ef}}
main{{max-width:32rem;margin:3rem auto;padding:0 1rem}}
button{{font:inherit;padding:.65rem;border:1px solid #506161;border-radius:8px}}
.primary{{background:#8be1be;color:#082419}}
.reaction-targets{{display:grid;grid-template-columns:repeat(2,1fr);gap:.5rem;margin:1rem 0}}
.reaction-targets button{{min-height:4rem}}{style}
</style><main><h1>{title}</h1><p id="instructions"></p><div id="game"></div></main><script>
{player}
document.getElementById('instructions').textContent = {instructions};
{mount}
</script></html>
'''


def _directory(path):
    path.mkdir(exist_ok=True)
    if path.resolve() != path or not path.is_dir():
        raise ValueError('遊戲專案資料夾無法核對。')


def export_project(store, sid, mid):
    data = game_html(store, sid, mid).encode('utf-8')
    digest = hashlib.sha256(data).hexdigest()
    root = store.path.resolve().parent / 'game-projects'
    _directory(root)
    folder = root / f'game-{mid}-{digest[:16]}'
    _directory(folder)
    path = folder / 'index.html'

    if not path.exists():
        with NamedTemporaryFile(dir=folder, prefix='.index-', delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                if os.name == 'nt':
                    temporary.rename(path)  # Windows rename fails if the target already exists.
                else:
                    os.link(temporary, path)
            except FileExistsError:
                pass
            finally:
                temporary.unlink(missing_ok=True)

    if path.resolve() != path or not path.is_file():
        raise ValueError('遊戲專案檔案無法核對。')
    with path.open('rb') as stream:
        if stream.read(len(data) + 1) != data:
            raise ValueError('這份本機遊戲已被修改，保留你的檔案。可另外下載 HTML。')
    return {'path': str(path), 'sha256': digest, 'size_bytes': len(data)}
