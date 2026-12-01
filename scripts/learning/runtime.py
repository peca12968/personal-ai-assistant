"""Web-authorized model tasks and process-held advisory GPU leases."""
from contextvars import ContextVar
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
import secrets
from threading import Event, RLock
import time

ROOT = Path(__file__).resolve().parents[2]
GPU_LOCK = ROOT / 'data/learning/gpu.lock'
LOCAL_LOOKUP = 'lookup'
_WEB_TASK = ContextVar('web_model_task', default=None)
_EVALUATION_OBSERVER = ContextVar('evaluation_observer', default=None)
_EVALUATION_REPORTS = ContextVar('evaluation_reports', default=None)
CHAT_STAGES = {
    'chat_context', 'chat_checking', 'chat_launch', 'chat_runtime', 'chat_assets',
    'chat_preflight', 'chat_tokenizing', 'chat_loading', 'chat_prefill', 'chat_generating',
    'chat_completing', 'chat_finalizing',
}
EVALUATION_STAGES = {'chat_context', 'chat_checking', 'chat_launch', 'chat_loading',
                     'chat_tokenizing', 'chat_completing', 'chat_finalizing'}


class ModelPowerRequired(PermissionError):
    pass


def require_web_model(*modes):
    task = _WEB_TASK.get()
    if (task is None or task.mode not in ('chat', 'training') or task.mode not in modes or task.cancel.is_set()
            or (task.power_check is not None and not task.power_check())):
        raise ModelPowerRequired('請由你在 IIS 網頁打開對應開關，再從該頁面送出工作。')
    return task


def web_lookup_allowed(*, lookup_only=False):
    task = _WEB_TASK.get()
    modes = (LOCAL_LOOKUP,) if lookup_only else ('chat', LOCAL_LOOKUP)
    return (task is not None and task.mode in modes and not task.cancel.is_set()
            and (task.mode != 'chat' or _EVALUATION_OBSERVER.get() is None))


def web_chat_routes_allowed():
    task = _WEB_TASK.get()
    return task is not None and task.mode == 'chat' and web_lookup_allowed()


class WebModelTask:
    def __init__(self, mode, cancel=None, *, on_progress=None, retain_model=False, power_check=None):
        if mode not in ('chat', 'training', LOCAL_LOOKUP):
            raise ValueError('無效的網頁模型授權。')
        self.mode = mode
        self.cancel = cancel if cancel is not None else Event()
        self.on_progress = on_progress
        self.power_check = power_check
        self.retain_model = retain_model and mode == 'chat'
        self.token_usage = {'input_tokens': 0, 'output_tokens': 0, 'model_calls': 0}
        self.inference_timing = {}
        self.lock = RLock()
        self.terminators = set()
        self.phase_starts = [('queued', time.monotonic())]
        self.stop_requested = None
        self.load_percent = None
        self.input_budget = None

    @contextmanager
    def activate(self):
        context = _WEB_TASK.set(self)
        try:
            yield
        finally:
            _WEB_TASK.reset(context)

    def force_stop(self):
        self.cancel.set()
        failure = None
        with self.lock:
            if self.stop_requested is None:
                self.stop_requested = time.monotonic()
            for terminate in self.terminators:
                try:
                    terminate()
                except OSError as exc:
                    failure = exc
        if failure is not None:
            raise failure


def web_model_task(mode, cancel=None, *, on_progress=None):
    return WebModelTask(mode, cancel, on_progress=on_progress).activate()


@contextmanager
def observe_evaluation_stages(callback):
    token = _EVALUATION_OBSERVER.set(callback)
    try:
        yield
    finally:
        _EVALUATION_OBSERVER.reset(token)


@contextmanager
def capture_evaluation_reports():
    reports = []
    token = _EVALUATION_REPORTS.set(reports)
    try:
        yield reports
    finally:
        _EVALUATION_REPORTS.reset(token)


def report_chat_stage(stage, *, input_budget=None):
    task = _WEB_TASK.get()
    if task is None or stage not in CHAT_STAGES:
        return
    observer = _EVALUATION_OBSERVER.get()
    if task.mode == 'training' or (task.mode == 'chat' and observer is not None):
        if observer is not None and stage in EVALUATION_STAGES and not task.cancel.is_set():
            observer(stage)
        return
    with task.lock:
        if task.cancel.is_set() or task.phase_starts[-1][0] == stage:
            return
        task.phase_starts.append((stage, time.monotonic()))
        task.load_percent = None
        task.input_budget = input_budget
    if task.on_progress is not None:
        task.on_progress(stage)
    return True


def report_chat_load(fraction):
    task = _WEB_TASK.get()
    if task is None or task.mode != 'chat' or type(fraction) not in (int, float) or not 0.01 <= fraction <= 1:
        return
    percent = int(fraction * 100)
    with task.lock:
        if not task.cancel.is_set() and task.phase_starts[-1][0] == 'chat_loading':
            if task.load_percent is None or percent > task.load_percent:
                task.load_percent = percent


def chat_timing():
    task = _WEB_TASK.get()
    if task is None or task.mode not in ('chat', LOCAL_LOOKUP):
        return None
    with task.lock:
        points = list(task.phase_starts)
        if len(points) < 2:
            return None
        ended = task.stop_requested if task.stop_requested is not None else time.monotonic()
        inference = dict(task.inference_timing) if task.inference_timing and not task.cancel.is_set() else None
    origin = points[0][1]
    offsets = [round((stamp - origin) * 1000) for _, stamp in points]
    total = round((ended - origin) * 1000)
    durations = [finish - start for start, finish in zip(offsets, offsets[1:] + [total], strict=True)]
    timing = {'total_ms': total, 'stages': [{'stage': name, 'elapsed_ms': duration}
                                          for (name, _), duration in zip(points, durations, strict=True)]}
    if inference is not None:
        timing['inference'] = inference
    return timing


def _reported_inference_timing(timings):
    if not isinstance(timings, dict):
        return None
    values = {'input_ms': timings.get('prompt_ms'), 'generation_ms': timings.get('predicted_ms')}
    if any(type(value) not in (int, float) or not 0 <= value < 2**53 for value in values.values()):
        return None
    return {key: round(value) for key, value in values.items()}


def report_chat_usage(input_tokens, output_tokens, *, timings=None):
    task = _WEB_TASK.get()
    if task is None or task.cancel.is_set():
        return
    reports = _EVALUATION_REPORTS.get()
    if task.mode != 'chat' and (reports is None or task.mode != 'training'):
        return
    inference = _reported_inference_timing(timings)
    if reports is not None:
        reports.append((input_tokens, output_tokens, inference))
    if task.mode != 'chat':
        return
    if task.inference_timing is not None:
        if inference is None:
            task.inference_timing = None
        else:
            for key, value in inference.items():
                task.inference_timing[key] = task.inference_timing.get(key, 0) + value
    if task.token_usage is None:
        return
    if type(input_tokens) is not int or type(output_tokens) is not int or min(input_tokens, output_tokens) <= 0:
        task.token_usage = None
        return
    task.token_usage['input_tokens'] += input_tokens
    task.token_usage['output_tokens'] += output_tokens
    task.token_usage['model_calls'] += 1


def chat_token_usage():
    task = _WEB_TASK.get()
    if (task is not None and task.mode == 'chat' and not task.cancel.is_set()
            and task.token_usage is not None and task.token_usage['model_calls']):
        return dict(task.token_usage)
    return None


@contextmanager
def owned_web_process(terminate, start):
    task = _WEB_TASK.get()
    if task is None:
        start()
        yield
        return
    with task.lock:
        require_web_model(task.mode)
        task.terminators.add(terminate)
        try:
            start()
        except BaseException:
            task.terminators.discard(terminate)
            raise
    try:
        yield
    finally:
        with task.lock:
            task.terminators.discard(terminate)


@contextmanager
def model_launch_ticket(folder, mode):
    require_web_model(mode)
    marker = Path(folder) / {'training': 'fit-admission.json', 'chat': 'chat-admission.json'}[mode]
    proof = secrets.token_hex(32)
    with marker.open('x', encoding='ascii') as stream:
        json.dump({'digest': hashlib.sha256(proof.encode('ascii')).hexdigest(),
                   'expires': time.time() + 120}, stream)
    try:
        yield proof
    finally:
        marker.unlink(missing_ok=True)


def consume_model_launch_ticket(folder, mode, proof):
    marker = Path(folder) / {'training': 'fit-admission.json', 'chat': 'chat-admission.json'}[mode]
    try:
        if len(proof) != 64 or any(c not in '0123456789abcdef' for c in proof):
            raise ValueError('invalid proof')
        with marker.open(encoding='ascii') as stream:
            record = json.loads(stream.read(512))
        if time.time() >= record['expires'] or not secrets.compare_digest(
                record['digest'], hashlib.sha256(proof.encode('ascii')).hexdigest()):
            raise ValueError('invalid ticket')
        marker.unlink()  # Atomic one-time consumption before loading weights.
    except (KeyError, OSError, ValueError, TypeError) as exc:
        raise ModelPowerRequired('請由網頁的對應開關啟動這個工作。') from exc


def fit_launch_ticket(folder):
    return model_launch_ticket(folder, 'training')


def consume_fit_ticket(folder, proof):
    consume_model_launch_ticket(folder, 'training', proof)


@contextmanager
def gpu_lease(path=None):
    path = Path(path) if path is not None else GPU_LOCK
    if path.resolve() == GPU_LOCK.resolve():
        require_web_model('chat', 'training')
    path.parent.mkdir(parents=True, exist_ok=True)
    # The OS lock is automatically released if the process dies. Do not unlink:
    # another process may already have an open handle to the same file.
    with path.open('a+b') as stream:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            acquire = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            release = lambda: msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            acquire = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            release = lambda: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        try:
            acquire()
        except OSError as exc:
            raise RuntimeError('Another local learning/inference process holds the GPU lease') from exc
        try:
            yield
        finally:
            stream.seek(0)
            release()
