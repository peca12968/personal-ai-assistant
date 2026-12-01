"""Run a Windows subprocess in a job that closes the complete process tree."""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
from math import ceil
import os
import subprocess
import time
from scripts.learning.runtime import owned_web_process


class BasicLimits(c.Structure):
    _fields_ = [('process_time', c.c_longlong), ('job_time', c.c_longlong), ('flags', w.DWORD),
                ('min_working', c.c_size_t), ('max_working', c.c_size_t), ('active', w.DWORD),
                ('affinity', c.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]


class ExtendedLimits(c.Structure):
    _fields_ = [('basic', BasicLimits), ('io', c.c_ulonglong * 6),
                ('memory', c.c_size_t * 4)]


class Accounting(c.Structure):
    _fields_ = [('times', c.c_longlong * 4), ('faults', w.DWORD), ('total', w.DWORD),
                ('active', w.DWORD), ('terminated', w.DWORD)]


class ProcessListHeader(c.Structure):
    _fields_ = [('assigned', w.DWORD), ('listed', w.DWORD)]


def _job_process_ids(api, job, deadline):
    capacity = 16
    offset = c.sizeof(ProcessListHeader)
    while True:
        buffer = c.create_string_buffer(offset + capacity * c.sizeof(c.c_size_t))
        header = ProcessListHeader.from_buffer(buffer)
        ready = api.QueryInformationJobObject(job, 3, buffer, len(buffer), None)
        if ready and header.listed == header.assigned <= capacity:
            return tuple((c.c_size_t * header.listed).from_buffer(buffer, offset))
        if not ready and (error := c.get_last_error()) not in (122, 234):
            raise c.WinError(error)
        if time.monotonic() >= deadline:
            raise TimeoutError('無法取得完整的本機程序清單。')
        capacity = max(capacity * 2, header.assigned)


def _retain_job_processes(api, job, handles, deadline):
    for pid in _job_process_ids(api, job, deadline):
        if pid in handles:
            continue
        # Retain only waitable handles for members of this anonymous job.
        handle = api.OpenProcess(0x00100000 | 0x1000, False, pid)
        if not handle:
            error = c.get_last_error()
            if error == 87:  # The listed process may already have exited.
                continue
            raise c.WinError(error)
        try:
            belongs = w.BOOL()
            if not api.IsProcessInJob(handle, job, c.byref(belongs)):
                raise c.WinError(c.get_last_error())
            if belongs:
                handles[pid] = handle
                handle = None
        finally:
            if handle:
                api.CloseHandle(handle)


def _wait_job_processes(api, handles, deadline):
    # Job accounting can empty before a terminated process signals its handle.
    for handle in handles.values():
        remaining = max(0, ceil((deadline - time.monotonic()) * 1000))
        result = api.WaitForSingleObject(handle, remaining)
        if result == 258:
            raise TimeoutError('無法確認本機子程序已結束。')
        if result != 0:
            raise c.WinError(c.get_last_error())


@contextmanager
def windows_process(command, *, hidden=True, **options):
    if os.name != 'nt':
        raise OSError('此本機程序需要 Windows。')
    api = c.WinDLL('kernel32', use_last_error=True)
    signatures = {
        'CreateJobObjectW': ([c.c_void_p, w.LPCWSTR], w.HANDLE),
        'SetInformationJobObject': ([w.HANDLE, c.c_int, c.c_void_p, w.DWORD], w.BOOL),
        'AssignProcessToJobObject': ([w.HANDLE, w.HANDLE], w.BOOL),
        'QueryInformationJobObject': ([w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p], w.BOOL),
        'TerminateJobObject': ([w.HANDLE, w.UINT], w.BOOL),
        'OpenProcess': ([w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
        'IsProcessInJob': ([w.HANDLE, w.HANDLE, c.POINTER(w.BOOL)], w.BOOL),
        'WaitForSingleObject': ([w.HANDLE, w.DWORD], w.DWORD),
        'CloseHandle': ([w.HANDLE], w.BOOL),
    }
    for name, (args, result) in signatures.items():
        function = getattr(api, name)
        function.argtypes, function.restype = args, result
    resume = c.WinDLL('ntdll').NtResumeProcess
    resume.argtypes, resume.restype = [w.HANDLE], w.LONG
    job = api.CreateJobObjectW(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    handles = {}
    try:
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not api.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits)):
            raise c.WinError(c.get_last_error())
        # Suspend until the job owns even children spawned by a venv redirector.
        flags = 0x4 | (subprocess.CREATE_NO_WINDOW if hidden else 0)
        process = subprocess.Popen(command, creationflags=flags, **options)

        def terminate():
            try:
                _retain_job_processes(api, job, handles, time.monotonic() + 10)
            finally:
                if not api.TerminateJobObject(job, 1):
                    raise c.WinError(c.get_last_error())

        try:
            handle = int(process._handle)
            if not api.AssignProcessToJobObject(job, handle):
                raise c.WinError(c.get_last_error())
            def start():
                if resume(handle) != 0:
                    raise OSError('Windows 無法啟動已受控的本機程序。')

            with owned_web_process(terminate, start):
                yield process
        finally:
            terminate()
            if process.poll() is None:
                try:
                    process.kill()  # Also handles an unassigned, suspended process.
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 10
            process.wait(timeout=max(0, deadline - time.monotonic()))
            status = Accounting()
            while True:
                if not api.QueryInformationJobObject(job, 1, c.byref(status), c.sizeof(status), None):
                    raise c.WinError(c.get_last_error())
                if status.active == 0:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('無法確認本機程序樹已結束。')
                time.sleep(0.03)
            _wait_job_processes(api, handles, deadline)
    finally:
        for member in handles.values():
            api.CloseHandle(member)
        api.CloseHandle(job)
