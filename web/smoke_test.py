"""Smoke-test the published ASP.NET Core site with an isolated off-mode bridge."""
import argparse
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.html_chat import ChatApp, server_for
from assistant.owned_process import windows_process
from assistant.store import Store


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def site_request(origin, path, *, key=None, body=None, timeout=8, expected=200):
    parsed = urlsplit(origin)
    check(parsed.scheme == 'http' and parsed.hostname == '127.0.0.1' and parsed.port
          and origin == f'http://127.0.0.1:{parsed.port}' and path.startswith('/') and not path.startswith('//'),
          'The web check requires a loopback endpoint')
    headers = {'Origin': origin}
    if key is not None:
        headers['Authorization'] = 'Bearer ' + key
    data = None
    if body is not None:
        data = json.dumps(body).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    opener = build_opener(ProxyHandler({}), _NoRedirect())
    try:
        with opener.open(Request(origin + path, data=data, headers=headers), timeout=timeout) as response:
            code, content = response.status, response.read()
    except HTTPError as error:
        if error.code != expected:
            raise
        with error:
            code, content = error.code, error.read()
    check(code == expected, f'{path} returned {code}, expected {expected}')
    return content


@contextmanager
def isolated_site(app, publish, workspace):
    """Serve a copied publication using only the supplied isolated SQLite store."""
    workspace = Path(workspace).resolve(strict=True)
    database = app.store.path.resolve()
    check(app.controlled and app.mode == 'off' and database.parent == workspace
          and database != (ROOT / 'data' / 'assistant.sqlite3').resolve(),
          'The isolated site requires its own off-mode SQLite store')
    with tempfile.TemporaryDirectory(prefix='assistant-site-', dir=workspace) as folder:
        deployment = Path(folder) / 'site'
        shutil.copytree(publish, deployment, ignore=shutil.ignore_patterns('appsettings.Local.json'))
        runtime = Path(folder) / 'connection'
        runtime.mkdir()
        (deployment / 'appsettings.Local.json').write_text(
            json.dumps({'RuntimePath': str(runtime)}), encoding='utf-8-sig')
        key = secrets.token_urlsafe(36)
        (runtime / 'site.key').write_text(key, encoding='ascii')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            origin = f'http://127.0.0.1:{sock.getsockname()[1]}'

        with server_for(app) as (target, token):
            (runtime / 'bridge.json').write_text(json.dumps({'address': target, 'key': token}), encoding='utf-8')
            command = ['dotnet', 'PersonalAssistant.Web.dll', '--urls', origin]
            env = {name: value for name, value in os.environ.items() if name.upper() != 'RUNTIMEPATH'}
            with windows_process(command, cwd=deployment, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
                deadline = time.monotonic() + 30
                while True:
                    try:
                        status = json.loads(site_request(origin, '/api/status?power=1', key=key))
                        check(status['mode'] == 'off' and not status.get('running'), 'Compute was enabled on startup')
                        break
                    except (URLError, TimeoutError):
                        if process.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError('The published site did not start') from None
                        time.sleep(.2)
                yield origin, key


def smoke(publish):
    with tempfile.TemporaryDirectory(prefix='assistant-iis-smoke-') as folder:
        store = Store(Path(folder) / 'assistant.sqlite3')
        sid = store.new_session()
        app = ChatApp(store, controlled=True)
        with isolated_site(app, publish, folder) as (origin, key):
            def call(path, data=None, *, authorized=True, expected=200):
                return site_request(origin, path, key=key if authorized else None, body=data, expected=expected)

            page = call('/', authorized=False)
            check(b'id="chat-power"' in page and b'id="training-power"' in page, 'Power switches are missing')
            for route, name in (('/', 'index.html'), ('/chat.js', 'chat.js'), ('/chat.css', 'chat.css')):
                expected = (ROOT / 'web' / 'wwwroot' / name).read_bytes()
                check((page if route == '/' else call(route, authorized=False)) == expected,
                      f'{name} does not match the unified web source')
            for name in ('game-player.js', 'snake-player.js'):
                expected = (ROOT / 'assistant' / 'web_chat' / name).read_bytes()
                check(call('/' + name) == expected, f'{name} does not match the core resource')
            with zipfile.ZipFile(io.BytesIO(call('/chrome-attachment.zip'))) as package:
                for name in ('manifest.json', 'popup.html', 'popup.js'):
                    expected = (ROOT / 'web' / 'chrome-extension' / name).read_bytes()
                    check(package.read(name) == expected, f'{name} does not match the extension resource')
            call('/api/status?power=1', authorized=False, expected=401)
            connected = json.loads(call('/api/connect', {}))
            check(connected['connected'], 'Desktop connection failed')
            query = urlencode({'sid': sid})
            call('/api/view?' + query)
            received = json.loads(call('/api/ask', {'sid': sid, 'question': '請計算 12+3。', 'zero_model_tokens': True}))
            deadline = time.monotonic() + 15
            while True:
                current = json.loads(call('/api/status'))
                check(current['id'] == received['id'], 'Saved job did not match accepted job')
                if not current['running']:
                    check(current['stage'] == 'done', 'Offline calculation failed')
                    break
                check(time.monotonic() < deadline, 'Offline calculation timed out')
                time.sleep(.1)
            check('15' in store.messages(sid)[-1]['content'], 'Offline result was not saved to SQLite')
            with store.connect() as db:
                mode, = db.execute('SELECT mode FROM model_power WHERE id=1').fetchone()
            check(mode == 'off', 'Compute mode changed during offline chat')
    print('Published IIS assets, desktop authorization, bridge status and SQLite offline chat passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('publish', type=Path)
    smoke(parser.parse_args().publish.resolve())
