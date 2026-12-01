import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import publish


class PublishEncodingTests(unittest.TestCase):
    def test_manual_save_updates_only_the_local_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'project'
            remote = Path(tmp) / 'origin.git'
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            subprocess.run(['git', 'init', '--bare', '-q', str(remote)], check=True)
            def git(*args):
                return subprocess.check_output(['git', *args], cwd=root).strip()
            git('config', 'user.name', 'Test')
            git('config', 'user.email', 'test@example.invalid')
            git('commit', '--allow-empty', '-qm', 'initial')
            git('remote', 'add', 'origin', str(remote))
            (root / 'README.md').write_text('local update', encoding='utf8')
            (root / 'private.sqlite3').write_bytes(b'personal')
            with patch.object(publish, 'ROOT', root), patch.object(publish, 'validate_project'), \
                    patch.object(sys, 'argv', ['publish.py']):
                publish.main()
            self.assertEqual(git('show', 'HEAD:README.md'), b'local update')
            self.assertEqual(git('ls-tree', '-r', '--name-only', 'HEAD'), b'README.md')
            self.assertEqual(git('--git-dir', str(remote), 'for-each-ref'), b'')
            head = git('rev-parse', 'HEAD').decode()
            (root / 'README.md').write_text('newer work', encoding='utf8')
            with patch.object(publish, 'ROOT', root), patch.object(publish, 'validate_project'), \
                    patch.object(sys, 'argv', ['publish.py', '--verify-head', head]), \
                    self.assertRaisesRegex(RuntimeError, 'working tree changed'):
                publish.main()
            self.assertEqual(git('diff', '--cached', '--name-only'), b'')
            self.assertEqual(git('rev-parse', 'HEAD').decode(), head)

    def test_nested_cli_chinese_diagnostics_decode_without_shell_environment_setup(self):
        text = '已確認不成立。'
        code = (
            'import subprocess,sys; '
            'message=sys.argv[1]; '
            'result=subprocess.run([sys.executable,"-c",'
            '"import sys;sys.stderr.write(sys.argv[1])",message],'
            'capture_output=True,encoding="utf-8",check=True); '
            'assert result.stderr==message; sys.stdout.write(result.stderr)'
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(publish, 'ROOT', Path(tmp)), \
                patch.object(os, 'environ', {**os.environ, 'PYTHONUTF8': '0'}):
            self.assertEqual(publish.run(sys.executable, '-c', code, text, capture=True), text)
            self.assertEqual(os.environ['PYTHONUTF8'], '0')
