"""Save and restore the committed optimizer boundary of a 27B fit."""
from contextlib import contextmanager
from importlib.metadata import version
import json
import math
from pathlib import Path
import re

from assistant.acceptance import strict_json
from assistant.learning_queue import digest
from scripts.learning import checkpoint_state


DIRECTORY = 'fit-checkpoints'
FORMAT = 'qwen27_fixed_order_v1'
UNVERIFIED_EXIT = 3
WRITE_INTERRUPTED_EXIT = 4
_FILES = ('qwen27_worker.py', 'qwen27_inputs.py', 'qwen27_checkpoints.py', 'checkpoint_state.py')
_STATE = ('weight', 'step', 'exp_avg', 'exp_avg_sq')
_RUNTIME_KEYS = {'initial', 'cuda', 'capability', 'device_name'}


class Unverified(ValueError):
    """The selected checkpoint cannot be restored in this worker."""


class WriteInterrupted(OSError):
    """A fit could not save an output at a resumable boundary."""


@contextmanager
def fit_output(label):
    try:
        yield
    except OSError as exc:
        code = getattr(exc, 'winerror', None) or exc.errno
        detail = f'系統錯誤 {code}。' if type(code) is int else ''
        raise WriteInterrupted(f'無法保存{label}。{detail}') from exc


def total_steps(count):
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError('微調檢查點需綁定一至八筆確認更正。')
    return count * max(2, (8 + count - 1) // count)


def _valid_sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _folder(batch):
    folder = batch / DIRECTORY
    if folder.resolve() != batch.resolve() / DIRECTORY or (folder.exists() and not folder.is_dir()):
        raise ValueError('無法核對微調檢查點的位置。')
    return folder


def current(batch, manifest):
    folder = _folder(batch)
    marker = folder / 'current.json'
    if not marker.exists() and not marker.is_symlink():
        return None
    if marker.resolve() != folder.resolve() / marker.name:
        raise ValueError('無法核對微調檢查點的提交位置。')
    with marker.open('rb') as stream:
        raw = stream.read(1025)
    if len(raw) > 1024:
        raise ValueError('微調檢查點的提交紀錄過長。')
    head = strict_json(raw)
    if (not isinstance(head, dict) or set(head) != {'format', 'manifest_sha256', 'sha256', 'step'}
            or head['format'] != FORMAT or head['manifest_sha256'] != digest(manifest)
            or not _valid_sha(head['sha256']) or type(head['step']) is not int
            or not 0 < head['step'] <= total_steps(len(manifest['items']))):
        raise ValueError('微調檢查點與原批次或步數不符。')
    content = folder / (head['sha256'] + '.safetensors')
    if (content.resolve() != folder.resolve() / content.name or not content.is_file()
            or not 0 < content.stat().st_size <= checkpoint_state.MAX_BYTES):
        raise ValueError('微調檢查點內容遺失或無法核對。')
    return head


class FitCheckpoints:
    def __init__(self, batch, expected_sha256, check_sources):
        self.batch = batch
        self.folder = _folder(batch)
        self.expected_sha256 = expected_sha256
        self.check_sources = check_sources

    def verify_manifest(self, manifest):
        try:
            head = current(self.batch, manifest)
        except (OSError, ValueError, RecursionError) as exc:
            raise Unverified('微調檢查點的提交紀錄或檔案指紋無法核對。') from exc
        if (head['sha256'] if head else None) != self.expected_sha256:
            raise Unverified('微調檢查點已變更，請重新查看批次。')
        try:
            self.loaded = checkpoint_state.read_bytes(self.folder, head['sha256']) if head else None
        except (OSError, ValueError) as exc:
            raise Unverified('微調檢查點的檔案指紋無法核對。') from exc
        self.head = head
        self.resumed_after = head['step'] if head else 0
        self.manifest = manifest
        self.manifest_sha256 = digest(manifest)

    def verify_examples(self, examples, total):
        self.binding = {
            'device': 'cuda:0', 'manifest_sha256': self.manifest_sha256,
            'examples_sha256': digest(examples), 'steps': total,
            'sources': {name: checkpoint_state.digest((Path(__file__).parent / name).read_bytes()) for name in _FILES},
            'packages': {name: version(name) for name in ('torch', 'transformers', 'peft', 'tokenizers', 'safetensors')},
        }
        if self.loaded is None:
            return
        try:
            tensors, record = checkpoint_state.decode(self.loaded)
        except (ValueError, RecursionError) as exc:
            raise Unverified('微調檢查點的張量或描述無法讀取。') from exc
        self.loaded = None
        bound = record.get('binding') if isinstance(record, dict) else None
        if (not isinstance(bound, dict) or set(bound) != self.binding.keys() | _RUNTIME_KEYS
                or any(bound[key] != value for key, value in self.binding.items()) or not _valid_sha(bound['initial'])
                or record.get('schema') != 'cuda_adamw_boundary_v1' or record.get('format') != FORMAT):
            raise Unverified('微調檢查點的訓練分詞、配方、程式或套件版本不符。')
        if self.manifest.get('parent_adapter') and bound['initial'] != self.manifest['parent_adapter']['trained_weights_sha256']:
            raise Unverified('微調檢查點的原 LoRA 參數不符。')
        history = record.get('history')
        names = record.get('names')
        step = self.head['step']
        if (not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names) or not isinstance(history, list) or len(history) != step
                or any(not isinstance(row, dict) or set(row) != {'loss', 'gradient'}
                       or type(row['loss']) not in (int, float) or not math.isfinite(row['loss']) or row['loss'] < 0
                       or type(row['gradient']) not in (int, float) or not math.isfinite(row['gradient'])
                       or row['gradient'] <= 0 for row in history)):
            raise Unverified('微調檢查點的參數名稱或更新歷程不符。')
        expected = {'torch_rng', 'cuda_rng'} | {key + '/' + name for key in _STATE for name in names}
        if set(tensors) != expected:
            raise Unverified('微調檢查點的權重、AdamW 或亂數欄位不全。')
        self.loaded = (tensors, record)

    def verify_device(self):
        import torch

        runtime = {'cuda': torch.version.cuda, 'capability': list(torch.cuda.get_device_capability(0)),
                   'device_name': torch.cuda.get_device_name(0)}
        if self.loaded is not None:
            tensors, record = self.loaded
            if any(record['binding'][key] != value for key, value in runtime.items()):
                raise Unverified('微調檢查點的 CUDA 版本或顯示卡不符。')
            for name in record['names']:
                counter = tensors['step/' + name]
                if counter.ndim != 0 or counter.dtype != torch.float32 or counter.item() != self.head['step']:
                    raise Unverified('微調檢查點的 AdamW 步數不符。')
            try:
                torch.Generator().set_state(tensors['torch_rng'])
                torch.Generator(device='cuda:0').set_state(tensors['cuda_rng'])
            except (TypeError, RuntimeError) as exc:
                raise Unverified('微調檢查點的亂數狀態不符。') from exc
        self.binding.update(runtime)

    def restore(self, model, optimizer, initial):
        import torch

        self.weights = checkpoint_state.parameters(model, optimizer, 'cuda:0')
        self.optimizer = optimizer
        self.binding['initial'] = initial
        if self.loaded is None:
            return []
        tensors, record = self.loaded
        self.loaded = None
        if optimizer.state or self.binding != record['binding'] or record['names'] != list(self.weights):
            raise Unverified('微調檢查點與重載的原參數、欄位或最佳化器不符。')
        for name, param in self.weights.items():
            for key in ('weight', 'exp_avg', 'exp_avg_sq'):
                value = tensors[key + '/' + name]
                if value.shape != param.shape or value.dtype != param.dtype or not torch.isfinite(value).all():
                    raise Unverified('微調檢查點的參數或 AdamW 狀態不符。')
        self.check_sources()
        states = {name: {key: tensors[key + '/' + name].to(param.device) if key != 'step' else tensors[key + '/' + name]
                         for key in _STATE[1:]} for name, param in self.weights.items()}
        with torch.no_grad():
            for name, param in self.weights.items():
                param.copy_(tensors['weight/' + name])
                optimizer.state[param] = states[name]
        torch.set_rng_state(tensors['torch_rng'])
        torch.cuda.set_rng_state(tensors['cuda_rng'], 'cuda:0')
        return record['history']

    def commit(self, steps):
        import torch

        prior = self.head
        if len(steps) != (prior['step'] if prior else 0) + 1 or len(steps) > self.binding['steps']:
            raise ValueError('微調檢查點只能提交下一個完整更新。')
        tensors = {'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state('cuda:0')}
        for name, param in self.weights.items():
            tensors['weight/' + name] = param.detach().cpu().contiguous()
            state = self.optimizer.state[param]
            if set(state) != set(_STATE[1:]):
                raise ValueError('微調檢查點的 AdamW 欄位不符。')
            tensors.update({key + '/' + name: value.detach().cpu().contiguous() for key, value in state.items()})
        record = {'schema': 'cuda_adamw_boundary_v1', 'format': FORMAT, 'binding': self.binding,
                  'names': list(self.weights), 'history': steps}
        with fit_output('微調檢查點內容'):
            sha = checkpoint_state.publish(self.folder, tensors, record)
        self.check_sources()
        head = {'format': FORMAT, 'manifest_sha256': self.manifest_sha256, 'sha256': sha, 'step': len(steps)}
        with fit_output('微調檢查點的提交紀錄'):
            try:
                observed = current(self.batch, self.manifest)
            except (ValueError, RecursionError) as exc:
                raise Unverified('無法核對微調檢查點的上一步。') from exc
            if observed != prior:
                raise Unverified('微調檢查點的上一步已變更。')
            checkpoint_state.commit_bytes(self.folder / 'current.json', json.dumps(head, sort_keys=True).encode('ascii'))
        self.head = head
