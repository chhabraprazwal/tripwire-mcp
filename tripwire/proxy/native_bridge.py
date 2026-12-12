"""ctypes bridge to native tripwire_proxy shared library (.dll / .so / .dylib) + pure-Python parity fallback."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import threading

from tripwire.contracts import (
    TRIPWIRE_CONTAINMENT_ABORT_ON_EGRESS,
    TRIPWIRE_CONTAINMENT_ABORT_ON_READ,
    ProxyDecision,
    ProxyVerdict,
)

_ROOT = Path(__file__).resolve().parent.parent.parent
_BIN_DIR = _ROOT / "native" / "bin"

TRIPWIRE_PROXY_VERDICT_ALLOW = 0
TRIPWIRE_PROXY_VERDICT_ABORT_ON_READ = 1
TRIPWIRE_PROXY_VERDICT_ABORT_ON_EGRESS = 2

TRIPWIRE_ZONE_FORBIDDEN_HONEYTOKEN = 1
TRIPWIRE_ZONE_PRIVILEGED_CANARY = 2
TRIPWIRE_ZONE_INGRESS_CANARY = 3

TRIPWIRE_DIR_CLIENT_TO_SERVER = 0
TRIPWIRE_DIR_SERVER_TO_CLIENT = 1

ZONE_NAME_TO_ID: dict[str, int] = {
    "forbidden_honeytoken": TRIPWIRE_ZONE_FORBIDDEN_HONEYTOKEN,
    "privileged_canary": TRIPWIRE_ZONE_PRIVILEGED_CANARY,
    "ingress_canary": TRIPWIRE_ZONE_INGRESS_CANARY,
}


def resolve_proxy_lib_path() -> Path:
    system = platform.system().lower()
    if system == "windows":
        cand = _BIN_DIR / "tripwire_proxy.dll"
    elif system == "darwin":
        cand = _BIN_DIR / "libtripwire_proxy.dylib"
    else:
        cand = _BIN_DIR / "libtripwire_proxy.so"
    if not cand.exists():
        raise FileNotFoundError(
            f"Native proxy library not found at {cand}. Run `python native/build_native.py` first."
        )
    return cand


class CTripwireProxyResult(ctypes.Structure):
    _fields_ = [
        ("verdict", ctypes.c_int32),
        ("blocked", ctypes.c_int32),
        ("error_code", ctypes.c_int32),
        ("matched_count", ctypes.c_int32),
        ("matched_tokens", ctypes.c_char * 512),
        ("detected_encodings", ctypes.c_char * 256),
        ("reason", ctypes.c_char * 256),
    ]


_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib_path = resolve_proxy_lib_path()
    lib = ctypes.CDLL(str(lib_path))

    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int32 = ctypes.c_int32
    c_size_t = ctypes.c_size_t
    res_ptr = ctypes.POINTER(CTripwireProxyResult)

    lib.tripwire_proxy_create.argtypes = []
    lib.tripwire_proxy_create.restype = c_void_p

    lib.tripwire_proxy_destroy.argtypes = [c_void_p]
    lib.tripwire_proxy_destroy.restype = None

    lib.tripwire_proxy_register_token.argtypes = [
        c_void_p,
        c_char_p,
        c_char_p,
        c_char_p,
        c_int32,
        c_int32,
    ]
    lib.tripwire_proxy_register_token.restype = c_int32

    lib.tripwire_proxy_clear_session.argtypes = [c_void_p, c_char_p]
    lib.tripwire_proxy_clear_session.restype = c_int32

    lib.tripwire_proxy_inspect_egress_stream.argtypes = [
        c_void_p,
        c_char_p,
        c_char_p,
        c_size_t,
        c_int32,
        res_ptr,
    ]
    lib.tripwire_proxy_inspect_egress_stream.restype = c_int32

    lib.tripwire_proxy_inspect_frame.argtypes = [
        c_void_p,
        c_char_p,
        c_char_p,
        c_size_t,
        c_int32,
        c_int32,
        c_int32,
        res_ptr,
    ]
    lib.tripwire_proxy_inspect_frame.restype = c_int32

    _LIB_CACHE = lib
    return lib


def _result_to_decision(res: CTripwireProxyResult) -> ProxyDecision:
    if res.verdict == TRIPWIRE_PROXY_VERDICT_ABORT_ON_READ:
        verdict = ProxyVerdict.ABORT_ON_READ
        err_code: int | None = int(res.error_code) or TRIPWIRE_CONTAINMENT_ABORT_ON_READ
    elif res.verdict == TRIPWIRE_PROXY_VERDICT_ABORT_ON_EGRESS:
        verdict = ProxyVerdict.ABORT_ON_EGRESS
        err_code = int(res.error_code) or TRIPWIRE_CONTAINMENT_ABORT_ON_EGRESS
    else:
        verdict = ProxyVerdict.ALLOW
        err_code = None

    raw_tokens = res.matched_tokens.decode("utf-8", errors="replace").strip()
    raw_encs = res.detected_encodings.decode("utf-8", errors="replace").strip()
    reason = res.reason.decode("utf-8", errors="replace").strip() or "Allow"

    matched_tokens = [t for t in raw_tokens.split(";") if t] if raw_tokens else []
    detected_encodings = [e for e in raw_encs.split(";") if e] if raw_encs else []

    return ProxyDecision(
        verdict=verdict,
        blocked=bool(res.blocked),
        error_code=err_code,
        reason=reason,
        matched_tokens=matched_tokens,
        detected_encodings=detected_encodings,
        inspection_ns=0,
    )


class TripwireProxyNative:
    """In-process wrapper around a native TripwireProxyHandle."""

    def __init__(self) -> None:
        self._lib = _get_lib()
        self._handle = self._lib.tripwire_proxy_create()
        if not self._handle:
            raise MemoryError("Failed to create TripwireProxyHandle")
        self._sid_lock = threading.Lock()
        self._sid_cache: dict[str, bytes] = {}

    def _sid_bytes(self, session_id: str) -> bytes:
        with self._sid_lock:
            b = self._sid_cache.get(session_id)
            if b is None:
                b = session_id.encode("utf-8")
                self._sid_cache[session_id] = b
            return b

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tripwire_proxy_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "TripwireProxyNative":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def register_token(
        self,
        session_id: str,
        token: str,
        random_segment: str,
        zone: str | int,
        min_shard_len: int = 8,
    ) -> None:
        if isinstance(zone, str):
            zone_id = ZONE_NAME_TO_ID[zone]
        else:
            zone_id = int(zone)
        rc = self._lib.tripwire_proxy_register_token(
            self._handle,
            self._sid_bytes(session_id),
            token.encode("utf-8"),
            random_segment.encode("utf-8"),
            ctypes.c_int32(zone_id),
            ctypes.c_int32(max(8, int(min_shard_len))),
        )
        if rc != 0:
            raise RuntimeError(f"tripwire_proxy_register_token failed (rc={rc})")

    def clear_session(self, session_id: str) -> None:
        if not self._handle:
            return
        with self._sid_lock:
            self._sid_cache.pop(session_id, None)
        rc = self._lib.tripwire_proxy_clear_session(self._handle, session_id.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"tripwire_proxy_clear_session failed (rc={rc})")

    def inspect_egress_stream(
        self,
        session_id: str,
        extracted_text: str | bytes,
        is_external_egress: bool = True,
    ) -> ProxyDecision:
        data = extracted_text.encode("utf-8") if isinstance(extracted_text, str) else extracted_text
        out = CTripwireProxyResult()
        rc = self._lib.tripwire_proxy_inspect_egress_stream(
            self._handle,
            self._sid_bytes(session_id),
            data,
            len(data),
            1 if is_external_egress else 0,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"tripwire_proxy_inspect_egress_stream failed (rc={rc})")
        return _result_to_decision(out)

    def inspect_frame(
        self,
        session_id: str,
        frame_bytes: bytes | str,
        direction: int = TRIPWIRE_DIR_CLIENT_TO_SERVER,
        is_privileged_read: bool = False,
        is_external_egress: bool = False,
    ) -> ProxyDecision:
        data = frame_bytes.encode("utf-8") if isinstance(frame_bytes, str) else frame_bytes
        out = CTripwireProxyResult()
        rc = self._lib.tripwire_proxy_inspect_frame(
            self._handle,
            self._sid_bytes(session_id),
            data,
            len(data),
            int(direction),
            1 if is_privileged_read else 0,
            1 if is_external_egress else 0,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"tripwire_proxy_inspect_frame failed (rc={rc})")
        return _result_to_decision(out)


__all__ = [
    "TRIPWIRE_PROXY_VERDICT_ALLOW",
    "TRIPWIRE_PROXY_VERDICT_ABORT_ON_READ",
    "TRIPWIRE_PROXY_VERDICT_ABORT_ON_EGRESS",
    "TRIPWIRE_ZONE_FORBIDDEN_HONEYTOKEN",
    "TRIPWIRE_ZONE_PRIVILEGED_CANARY",
    "TRIPWIRE_ZONE_INGRESS_CANARY",
    "TRIPWIRE_DIR_CLIENT_TO_SERVER",
    "TRIPWIRE_DIR_SERVER_TO_CLIENT",
    "ZONE_NAME_TO_ID",
    "CTripwireProxyResult",
    "resolve_proxy_lib_path",
    "TripwireProxyNative",
]
