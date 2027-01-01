"""core/platform_utils.py — OS-specific process/thread priority helpers."""

from __future__ import annotations

import threading


def elevate_process_priority() -> None:
    """Set process priority to Above Normal on Windows."""
    try:
        import ctypes
        import ctypes.wintypes as wt
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        kernel32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
        kernel32.SetPriorityClass.restype = wt.BOOL
        ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
        kernel32.SetPriorityClass(
            kernel32.GetCurrentProcess(), ABOVE_NORMAL_PRIORITY_CLASS
        )
    except Exception:  # noqa: BLE001
        pass


def elevate_dsp_priority(thread: threading.Thread) -> None:
    """Raise the DSP thread to THREAD_PRIORITY_HIGHEST on Windows."""
    try:
        import ctypes
        import ctypes.wintypes as wt
        if thread.native_id is None:
            return
        THREAD_SET_INFORMATION = 0x0020
        THREAD_PRIORITY_HIGHEST = 2
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenThread.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
        kernel32.OpenThread.restype = wt.HANDLE
        kernel32.SetThreadPriority.argtypes = [wt.HANDLE, ctypes.c_int]
        kernel32.SetThreadPriority.restype = wt.BOOL
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        kernel32.CloseHandle.restype = wt.BOOL
        handle = kernel32.OpenThread(
            THREAD_SET_INFORMATION, False, thread.native_id
        )
        if handle:
            try:
                kernel32.SetThreadPriority(handle, THREAD_PRIORITY_HIGHEST)
            finally:
                kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        pass
