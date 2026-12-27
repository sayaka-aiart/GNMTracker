"""Scoped priority for capture, inference and output workers."""

import ctypes as ct
import sys
import threading
from contextlib import contextmanager


def _raise_worker_priority():
    """Promote only a normal Windows worker by one step, never the process."""
    if sys.platform != "win32" or threading.current_thread() is threading.main_thread():
        return None
    try:
        kernel = ct.WinDLL("kernel32")
        kernel.GetCurrentThread.restype = ct.c_void_p
        kernel.GetThreadPriority.argtypes = (ct.c_void_p,)
        kernel.SetThreadPriority.argtypes = (ct.c_void_p, ct.c_int)
        handle = kernel.GetCurrentThread()
        if kernel.GetThreadPriority(handle) == 0 and kernel.SetThreadPriority(handle, 1):
            return kernel, handle
    except (AttributeError, OSError):
        pass
    return None


@contextmanager
def frame_worker():
    """Keep short capture, inference and playout deadlines under CPU contention."""
    priority = _raise_worker_priority()
    try:
        yield
    finally:
        if priority is not None:
            kernel, handle = priority
            kernel.SetThreadPriority(handle, 0)
