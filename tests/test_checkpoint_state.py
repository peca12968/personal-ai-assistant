import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.learning import checkpoint_state as checkpoint
from scripts.learning import qwen27_checkpoints as qwen


class CheckpointStorageTests(unittest.TestCase):
    def test_failed_reference_commit_preserves_last_complete_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reference.json'
            checkpoint.commit_bytes(path, b'first committed reference')
            with patch.object(checkpoint.os, 'replace', side_effect=OSError('simulated write failure')):
                with self.assertRaises(OSError):
                    checkpoint.commit_bytes(path, b'uncommitted')
            self.assertEqual(path.read_bytes(), b'first committed reference')
            self.assertEqual(list(path.parent.iterdir()), [path])
            checkpoint.commit_bytes(path, b'next committed reference')
            self.assertEqual(path.read_bytes(), b'next committed reference')

    def test_reader_uses_only_the_pinned_digest_and_ignores_partial_files(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            sha = checkpoint.digest(b'expected bytes')
            (folder/'newer.partial').write_bytes(b'expected bytes')
            with self.assertRaises(FileNotFoundError):
                checkpoint.read(folder, sha, {})
            (folder/(sha+'.safetensors')).write_bytes(b'damaged')
            with self.assertRaisesRegex(ValueError, 'digest mismatch'):
                checkpoint.read(folder, sha, {})
            with self.assertRaisesRegex(ValueError, 'identifier'):
                checkpoint.read(folder, '../elsewhere', {})

    def test_27b_checkpoint_pointer_write_error_keeps_the_last_committed_step(self):
        manifest = {'items': [{'id': 'synthetic'}]}
        signals = []
        fake_torch = SimpleNamespace(get_rng_state=lambda: None,
                                     cuda=SimpleNamespace(get_rng_state=lambda device: None))
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory)
            folder = batch / qwen.DIRECTORY
            previous = b'first checkpoint'
            previous_sha = checkpoint.digest(previous)
            checkpoint.commit_bytes(folder / (previous_sha + '.safetensors'), previous)
            marker = folder / 'current.json'
            initial = {'format': qwen.FORMAT, 'step': 1, 'sha256': previous_sha, 'manifest_sha256': qwen.digest(manifest)}
            write = checkpoint.commit_bytes
            write(marker, json.dumps(initial).encode())
            fit = qwen.FitCheckpoints(batch, previous_sha, lambda: signals.append('source checked'))
            fit.verify_manifest(manifest)
            fit.binding = {'steps': 8}
            fit.weights = {}

            next_bytes = b'next checkpoint'
            next_sha = checkpoint.digest(next_bytes)

            def publish(target, tensors, metadata):
                checkpoint.commit_bytes(target / (next_sha + '.safetensors'), next_bytes)
                return next_sha

            def blocked(destination, raw):
                if destination == marker:
                    raise OSError(28, 'fixture disk full')
                write(destination, raw)

            steps = [{'loss': 2, 'gradient': 1}, {'loss': 1, 'gradient': 1}]
            with (patch.dict(sys.modules, {'torch': fake_torch}), patch.object(checkpoint, 'publish', side_effect=publish)):
                with patch.object(checkpoint, 'commit_bytes', side_effect=blocked):
                    with self.assertRaisesRegex(qwen.WriteInterrupted, '系統錯誤 28'):
                        fit.commit(steps)
                self.assertEqual(qwen.current(batch, manifest), initial)
                self.assertEqual(fit.head, initial)
                self.assertTrue((folder / (next_sha + '.safetensors')).is_file())
                fit.commit(steps)
            self.assertEqual(qwen.current(batch, manifest), {**initial, 'step': 2, 'sha256': next_sha})
            self.assertEqual(signals, ['source checked', 'source checked'])

    def test_27b_preflight_matches_encoded_examples_and_device_before_loading_weights(self):
        manifest = {'items': [{'id': 'synthetic'}]}
        examples = [([1, 2, 3], [3])]
        with tempfile.TemporaryDirectory() as directory, patch.object(qwen, 'version', return_value='fixture'):
            batch = Path(directory)
            fresh = qwen.FitCheckpoints(batch, None, lambda: None)
            fresh.verify_manifest(manifest)
            fresh.verify_examples(examples, 8)
            path = batch / qwen.DIRECTORY
            path.mkdir()
            original = b'fixed checkpoint bytes'
            sha = checkpoint.digest(original)
            content = path / (sha + '.safetensors')
            content.write_bytes(original)
            (path / 'current.json').write_text(json.dumps({'format': qwen.FORMAT, 'step': 1,
                                                           'sha256': sha, 'manifest_sha256': fresh.manifest_sha256}))
            record = {'binding': {**fresh.binding, 'initial': 'a' * 64, 'cuda': '12.8', 'capability': [12, 0],
                                  'device_name': 'Expected GPU'},
                      'schema': 'cuda_adamw_boundary_v1', 'format': qwen.FORMAT, 'names': ['param'],
                      'history': [{'loss': 1.0, 'gradient': 1.0}]}
            tensors = dict.fromkeys(('torch_rng', 'cuda_rng', 'weight/param', 'step/param', 'exp_avg/param', 'exp_avg_sq/param'))
            fake_torch = SimpleNamespace(version=SimpleNamespace(cuda='12.8'), cuda=SimpleNamespace(
                get_device_capability=lambda index: (12, 0), get_device_name=lambda index: 'Another GPU'))
            with patch.object(checkpoint, 'decode', return_value=(tensors, record)) as decode:
                changed = qwen.FitCheckpoints(batch, sha, lambda: None)
                changed.verify_manifest(manifest)
                with self.assertRaisesRegex(qwen.Unverified, '訓練分詞'):
                    changed.verify_examples([([1, 2, 4], [4])], 8)
                resume = qwen.FitCheckpoints(batch, sha, lambda: None)
                resume.verify_manifest(manifest)
                content.write_bytes(b'later change after reading the pinned file')
                resume.verify_examples(examples, 8)
                self.assertEqual(decode.call_args.args, (original,))
                with patch.dict(sys.modules, {'torch': fake_torch}):
                    with self.assertRaisesRegex(qwen.Unverified, '顯示卡不符'):
                        resume.verify_device()
                with self.assertRaisesRegex(qwen.Unverified, '檔案指紋'):
                    qwen.FitCheckpoints(batch, sha, lambda: None).verify_manifest(manifest)
