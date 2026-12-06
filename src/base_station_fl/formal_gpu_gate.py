"""A single host-wide Windows lease for this project's formal GPU entry points."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from threading import Lock


# This project runs formal work on one physical GPU. Use the same OS name for
# every stage, user session and checkout, irrespective of the experiment path.
MUTEX_NAME = r"Global\BaseStationFL.FormalGpu"
_PROCESS_LOCK = Lock()
_WAIT_OBJECT_0 = 0
_WAIT_ABANDONED = 0x80
_WAIT_TIMEOUT = 0x102
_WAIT_FAILED = 0xFFFFFFFF


class FormalGpuBusy(RuntimeError):
    """Another formal job already owns the GPU lease."""


@dataclass(frozen=True)
class GpuLease:
    recovered_abandoned_mutex: bool


@contextmanager
def _mutex_handle():
    if os.name != "nt":
        raise RuntimeError("Formal GPU launch requires the verified Windows mutex")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.ReleaseMutex.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield kernel, handle
    finally:
        if not kernel.CloseHandle(handle):
            raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def formal_gpu_lease():
    """Hold the OS lease through all formal work, or fail before entering it."""
    # Win32 mutexes allow reentry by an owner thread. Reject concurrent and nested
    # launches within the same process as well as contention across processes.
    if not _PROCESS_LOCK.acquire(blocking=False):
        raise FormalGpuBusy("A formal GPU job is already active in this process")
    try:
        with _mutex_handle() as (kernel, handle):
            acquired = kernel.WaitForSingleObject(handle, 0)
            if acquired == _WAIT_TIMEOUT:
                raise FormalGpuBusy("Another formal job owns the shared Windows GPU lease")
            if acquired == _WAIT_FAILED:
                raise ctypes.WinError(ctypes.get_last_error())
            if acquired not in (_WAIT_OBJECT_0, _WAIT_ABANDONED):
                raise RuntimeError(f"Unexpected formal GPU wait status: {acquired:#x}")
            try:
                # The arm's SQLite and in-flight checks remain authoritative.
                yield GpuLease(acquired == _WAIT_ABANDONED)
            finally:
                if not kernel.ReleaseMutex(handle):
                    raise ctypes.WinError(ctypes.get_last_error())
    finally:
        _PROCESS_LOCK.release()
