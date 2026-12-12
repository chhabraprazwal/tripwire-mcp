"""OS process RAM, in-process VRAM, and outbound cloud-socket audit guard (R5)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import ipaddress
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, TypeVar
from urllib.parse import urlparse

T = TypeVar("T")

MAX_RAM_MB: float = 16384.0
MAX_VRAM_MB: float = 4096.0

_GPU_DLL_NAMES_WIN = (
    "nvml.dll",
    "nvcuda.dll",
    "DirectML.dll",
    "vulkan-1.dll",
    "amdocl64.dll",
)
_GPU_DLL_PREFIXES_WIN = ("cudart64_", "cublas64_", "cudnn", "torch_cuda")
_GPU_SO_PATTERNS_POSIX = (
    "libnvidia-ml.so",
    "libcuda.so",
    "libcudart.so",
    "libcublas.so",
    "libvulkan.so",
    "libdirectml.so",
)


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return True
    cleaned = host.strip().lower()
    if cleaned in ("localhost", "127.0.0.1", "::1", "::ffff:127.0.0.1"):
        return True
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def measure_peak_ram_mb() -> float:
    """Query OS process peak working set / RSS in MiB without spawning external tools."""
    if os.name == "nt":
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

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        h_proc = kernel32.GetCurrentProcess()

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)

        fn = None
        try:
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            fn = psapi.GetProcessMemoryInfo
        except OSError:
            fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)

        if fn is not None:
            fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            fn.restype = wintypes.BOOL
            if fn(h_proc, ctypes.byref(pmc), pmc.cb):
                return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 3)

        # Fallback: VirtualQuery / memory info unavailable
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return round(float(usage.ru_maxrss) / (1024.0 * 1024.0), 3)
    return round(float(usage.ru_maxrss) / 1024.0, 3)


def _list_loaded_modules_windows() -> list[str]:
    loaded: list[str] = []
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    for name in _GPU_DLL_NAMES_WIN:
        if kernel32.GetModuleHandleW(name):
            loaded.append(name.lower())

    try:
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        enum_mods = getattr(psapi, "EnumProcessModules", None)
        get_base = getattr(psapi, "GetModuleBaseNameW", None)
        if enum_mods and get_base:
            h_proc = kernel32.GetCurrentProcess()
            arr = (wintypes.HMODULE * 1024)()
            needed = wintypes.DWORD(0)
            enum_mods.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.HMODULE),
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
            ]
            enum_mods.restype = wintypes.BOOL
            get_base.argtypes = [
                wintypes.HANDLE,
                wintypes.HMODULE,
                wintypes.LPWSTR,
                wintypes.DWORD,
            ]
            get_base.restype = wintypes.DWORD
            if enum_mods(h_proc, arr, ctypes.sizeof(arr), ctypes.byref(needed)):
                count = min(1024, needed.value // ctypes.sizeof(wintypes.HMODULE))
                buf = ctypes.create_unicode_buffer(260)
                for idx in range(count):
                    if get_base(h_proc, arr[idx], buf, 260) > 0:
                        mod_name = buf.value.lower()
                        if mod_name not in loaded:
                            loaded.append(mod_name)
    except OSError:
        pass
    return loaded


def _query_nvml_process_vram_mb(nvml_lib_name: str) -> float:
    """Query current process GPU memory via already-loaded NVML shared library."""
    try:
        nvml = ctypes.CDLL(nvml_lib_name)
    except OSError:
        return 0.0

    class NvmlProcessInfo(ctypes.Structure):
        _fields_ = [
            ("pid", ctypes.c_uint),
            ("usedGpuMemory", ctypes.c_uint64),
        ]

    init_fn = getattr(nvml, "nvmlInit_v2", getattr(nvml, "nvmlInit", None))
    count_fn = getattr(nvml, "nvmlDeviceGetCount_v2", getattr(nvml, "nvmlDeviceGetCount", None))
    handle_fn = getattr(
        nvml,
        "nvmlDeviceGetHandleByIndex_v2",
        getattr(nvml, "nvmlDeviceGetHandleByIndex", None),
    )
    proc_fns = [
        getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v3", None),
        getattr(nvml, "nvmlDeviceGetComputeRunningProcesses_v2", None),
        getattr(nvml, "nvmlDeviceGetComputeRunningProcesses", None),
        getattr(nvml, "nvmlDeviceGetGraphicsRunningProcesses_v3", None),
        getattr(nvml, "nvmlDeviceGetGraphicsRunningProcesses", None),
    ]
    if not (init_fn and count_fn and handle_fn):
        return 0.0

    if init_fn() != 0:
        return 0.0

    dev_count = ctypes.c_uint(0)
    if count_fn(ctypes.byref(dev_count)) != 0:
        return 0.0

    pid = os.getpid()
    total_bytes = 0
    for idx in range(dev_count.value):
        dev = ctypes.c_void_p()
        if handle_fn(idx, ctypes.byref(dev)) != 0:
            continue
        for pfn in proc_fns:
            if pfn is None:
                continue
            info_count = ctypes.c_uint(64)
            infos = (NvmlProcessInfo * 64)()
            rc = pfn(dev, ctypes.byref(info_count), infos)
            if rc == 0:
                for i in range(min(info_count.value, 64)):
                    if infos[i].pid == pid and infos[i].usedGpuMemory not in (0, 0xFFFFFFFFFFFFFFFF):
                        total_bytes += int(infos[i].usedGpuMemory)
                break
    return round(float(total_bytes) / (1024.0 * 1024.0), 3)


def measure_peak_vram_mb() -> float:
    """Check in-process loaded GPU/NVML modules; report 0.0 MB when CPU-only (zero subprocesses)."""
    if os.name == "nt":
        mods = _list_loaded_modules_windows()
        if "nvml.dll" in mods:
            return _query_nvml_process_vram_mb("nvml.dll")
        has_gpu = any(
            m in _GPU_DLL_NAMES_WIN or any(m.startswith(pref) for pref in _GPU_DLL_PREFIXES_WIN)
            for m in mods
        )
        if not has_gpu:
            return 0.0
        return _query_nvml_process_vram_mb("nvml.dll")

    maps_path = Path("/proc/self/maps")
    loaded_so: list[str] = []
    if maps_path.exists():
        try:
            text = maps_path.read_text(encoding="utf-8", errors="ignore").lower()
            for pat in _GPU_SO_PATTERNS_POSIX:
                if pat in text:
                    loaded_so.append(pat)
        except OSError:
            pass
    if "libnvidia-ml.so" in loaded_so:
        return _query_nvml_process_vram_mb("libnvidia-ml.so.1")
    return 0.0


class _ActiveAuditState:
    def __init__(self, block_outbound: bool = False) -> None:
        self.block_outbound = block_outbound
        self.outbound_cloud_calls: int = 0
        self.blocked_targets: list[str] = []


_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_ACTIVE_GUARDS: list[_ActiveAuditState] = []


def _tripwire_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if not _ACTIVE_GUARDS:
        return

    violation_target: str | None = None
    if event == "socket.connect" and len(args) >= 2:
        addr = args[1]
        if isinstance(addr, tuple) and len(addr) >= 1 and isinstance(addr[0], str):
            host = addr[0]
            if not _is_loopback_host(host):
                violation_target = f"socket.connect:{host}"
    elif event == "http.client.connect" and len(args) >= 2:
        host = str(args[1])
        if not _is_loopback_host(host):
            violation_target = f"http.client.connect:{host}"
    elif event == "urllib.Request" and len(args) >= 1:
        url = str(args[0])
        parsed = urlparse(url)
        if parsed.scheme.lower() in ("http", "https", "ws", "wss", "ftp"):
            if not _is_loopback_host(parsed.hostname):
                violation_target = f"urllib.Request:{parsed.hostname}"

    if violation_target is not None:
        with _HOOK_LOCK:
            guards = list(_ACTIVE_GUARDS)
        for g in guards:
            g.outbound_cloud_calls += 1
            g.blocked_targets.append(violation_target)
        if any(g.block_outbound for g in guards):
            raise PermissionError(f"Tripwire footprint guard blocked outbound network call: {violation_target}")


def _ensure_audit_hook() -> None:
    global _HOOK_INSTALLED
    with _HOOK_LOCK:
        if not _HOOK_INSTALLED:
            sys.addaudithook(_tripwire_audit_hook)
            _HOOK_INSTALLED = True


class FootprintGuard:
    """Context manager measuring RAM/VRAM and auditing zero external cloud calls."""

    def __init__(self, enforce: bool = True, block_outbound: bool = True) -> None:
        self.enforce = enforce
        self.block_outbound = block_outbound
        self._state = _ActiveAuditState(block_outbound=block_outbound)
        self.peak_ram_mb: float = 0.0
        self.peak_vram_mb: float = 0.0
        self.outbound_cloud_calls: int = 0
        self.blocked_targets: list[str] = []

    def __enter__(self) -> "FootprintGuard":
        _ensure_audit_hook()
        with _HOOK_LOCK:
            _ACTIVE_GUARDS.append(self._state)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with _HOOK_LOCK:
            if self._state in _ACTIVE_GUARDS:
                _ACTIVE_GUARDS.remove(self._state)
        self.peak_ram_mb = measure_peak_ram_mb()
        self.peak_vram_mb = measure_peak_vram_mb()
        self.outbound_cloud_calls = self._state.outbound_cloud_calls
        self.blocked_targets = list(self._state.blocked_targets)

        if exc_type is None and self.enforce:
            if self.peak_ram_mb > MAX_RAM_MB:
                raise AssertionError(
                    f"Peak RAM {self.peak_ram_mb} MB exceeds R5 limit {MAX_RAM_MB} MB"
                )
            if self.peak_vram_mb > MAX_VRAM_MB:
                raise AssertionError(
                    f"Peak VRAM {self.peak_vram_mb} MB exceeds R5 limit {MAX_VRAM_MB} MB"
                )
            if self.outbound_cloud_calls != 0:
                raise AssertionError(
                    f"Detected {self.outbound_cloud_calls} outbound cloud calls: {self.blocked_targets}"
                )

    def metrics(self) -> dict[str, Any]:
        return {
            "peak_ram_mb": self.peak_ram_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "outbound_cloud_calls": self.outbound_cloud_calls,
        }


def run_with_footprint(
    fn: Callable[..., T],
    *args: Any,
    enforce: bool = True,
    block_outbound: bool = True,
    **kwargs: Any,
) -> tuple[T, dict[str, Any]]:
    """Execute `fn(*args, **kwargs)` under FootprintGuard and return `(result, footprint_dict)`."""
    guard = FootprintGuard(enforce=enforce, block_outbound=block_outbound)
    with guard:
        result = fn(*args, **kwargs)
    return result, guard.metrics()


__all__ = [
    "MAX_RAM_MB",
    "MAX_VRAM_MB",
    "measure_peak_ram_mb",
    "measure_peak_vram_mb",
    "FootprintGuard",
    "run_with_footprint",
]
