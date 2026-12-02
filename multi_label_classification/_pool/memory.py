from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path


def _current_rss_bytes() -> int | None:
    if sys.platform.startswith("linux"):
        try:
            resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
            return resident_pages * int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            process = kernel32.GetCurrentProcess()
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            ok = psapi.GetProcessMemoryInfo(
                process,
                ctypes.byref(counters),
                counters.cb,
            )
            return int(counters.WorkingSetSize) if ok else None
        except (AttributeError, OSError, TypeError):
            return None
    return None


@dataclass(frozen=True)
class MemoryAudit:
    cpu_rss_before_bytes: int | None
    cpu_rss_after_bytes: int | None
    cpu_peak_rss_bytes: int | None
    gpu_peak_allocated_bytes: int | None


class PeakMemoryMonitor:
    def __init__(self, poll_interval_seconds: float = 0.01, *, enable_cuda: bool = False):
        if poll_interval_seconds <= 0.0:
            raise ValueError("poll_interval_seconds must be positive")
        self.poll_interval_seconds = poll_interval_seconds
        self.enable_cuda = bool(enable_cuda)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._before: int | None = None
        self._after: int | None = None
        self._peak: int | None = None
        self._torch = None

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.poll_interval_seconds):
            value = _current_rss_bytes()
            if value is not None:
                self._peak = value if self._peak is None else max(self._peak, value)

    def __enter__(self):
        if self.enable_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    # Initialize the CUDA context before the CPU RSS baseline.
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    self._torch = torch
            except (ImportError, RuntimeError):
                self._torch = None
        self._before = _current_rss_bytes()
        self._peak = self._before
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 5.0 * self.poll_interval_seconds))
        self._after = _current_rss_bytes()
        if self._after is not None:
            self._peak = self._after if self._peak is None else max(self._peak, self._after)
        return False

    def audit(self) -> MemoryAudit:
        gpu_peak = None
        if self._torch is not None:
            try:
                self._torch.cuda.synchronize()
                gpu_peak = int(self._torch.cuda.max_memory_allocated())
            except RuntimeError:
                gpu_peak = None
        return MemoryAudit(
            cpu_rss_before_bytes=self._before,
            cpu_rss_after_bytes=self._after,
            cpu_peak_rss_bytes=self._peak,
            gpu_peak_allocated_bytes=gpu_peak,
        )
