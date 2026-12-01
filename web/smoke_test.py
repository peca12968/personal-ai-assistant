"""Smoke-test the published ASP.NET Core site with an isolated off-mode bridge."""
import argparse
import io
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.html_chat import ChatApp, server_for
from assistant.owned_process import windows_process
from assistant.store import Store


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def smoke(publish):
    with tempfile.TemporaryDirectory(prefix='assistant-iis-smoke-') as folder:
        runtime = Path(folder)
        key = secrets.token_urlsafe(36)
        (runtime / 'site.key').write_text(key, encoding='ascii')
        store = Store(runtime / 'assistant.sqlite3')
        sid = store.new_session()
        app = ChatApp(store, controlled=True)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            origin = f'http://127.0.0.1:{sock.getsockname()[1]}'

        opener = build_opener(ProxyHandler({}))

        def call(path, data=None, *, authorized=True, expected=200):
            headers = {'Origin': origin}
            if authorized:
                headers['Authorization'] = 'Bearer ' + key
            if data is not None:
                data = json.dumps(data).encode('utf-8')
                headers['Content-Type'] = 'application/json'
            try:
                with opener.open(Request(origin + path, data=data, headers=headers), timeout=8) as response:
                    code, body = response.status, response.read()
            except HTTPError as error:
                code, body = error.code, error.read()
            check(code == expected, f'{path} returned {code}, expected {expected}')
            return body

        with server_for(app) as (target, token):
            (runtime / 'bridge.json').write_text(json.dumps({'address': target, 'key': token}), encoding='utf-8')
            command = ['dotnet', 'PersonalAssistant.Web.dll', '--urls', origin, '--RuntimePath', str(runtime)]
            with windows_process(command, cwd=publish, env=dict(os.environ),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
                deadline = time.monotonic() + 30
                while True:
                    try:
                        page = call('/', authorized=False)
                        break
                    except (URLError, TimeoutError):
                        if process.poll() is not None or time.monotonic() > deadline:
                            raise RuntimeError('The published site did not start') from None
                        time.sleep(.2)
                check(b'id="chat-power"' in page and b'id="training-power"' in page, 'Power switches are missing')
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
                status = json.loads(call('/api/status?power=1'))
                check(status['mode'] == 'off' and not status.get('running'), 'Compute was enabled on startup')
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
