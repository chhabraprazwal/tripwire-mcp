"""ctypes bridge to native tripwire_slm shared library (.dll on Windows, libtripwire_slm.so on Linux)."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
from typing import Sequence

from tripwire.contracts import SLMConfig

_ROOT = Path(__file__).resolve().parent.parent.parent
_BIN_DIR = _ROOT / "native" / "bin"


def _resolve_slm_lib_path() -> Path:
    system = platform.system().lower()
    if system == "windows":
        cand = _BIN_DIR / "tripwire_slm.dll"
    elif system == "darwin":
        cand = _BIN_DIR / "libtripwire_slm.dylib"
    else:
        cand = _BIN_DIR / "libtripwire_slm.so"
    if not cand.exists():
        raise FileNotFoundError(
            f"Native SLM library not found at {cand}. Run `python native/build_native.py` first."
        )
    return cand


class CTripwireSLMConfig(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_int32),
        ("hidden_dim", ctypes.c_int32),
        ("intermediate_dim", ctypes.c_int32),
        ("n_layers", ctypes.c_int32),
        ("n_heads", ctypes.c_int32),
        ("n_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("max_seq_len", ctypes.c_int32),
        ("rope_theta", ctypes.c_float),
        ("rms_norm_eps", ctypes.c_float),
        ("lora_rank", ctypes.c_int32),
        ("lora_alpha", ctypes.c_float),
    ]

    @classmethod
    def from_slm_config(cls, cfg: SLMConfig) -> "CTripwireSLMConfig":
        return cls(
            vocab_size=cfg.vocab_size,
            hidden_dim=cfg.hidden_dim,
            intermediate_dim=cfg.intermediate_dim,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            n_kv_heads=cfg.n_kv_heads,
            head_dim=cfg.head_dim,
            max_seq_len=cfg.max_seq_len,
            rope_theta=cfg.rope_theta,
            rms_norm_eps=cfg.rms_norm_eps,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
        )


_LIB_CACHE: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE
    lib_path = _resolve_slm_lib_path()
    lib = ctypes.CDLL(str(lib_path))

    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int32 = ctypes.c_int32
    c_int64 = ctypes.c_int64
    c_uint64 = ctypes.c_uint64
    c_float = ctypes.c_float
    c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
    c_int32_p = ctypes.POINTER(ctypes.c_int32)
    c_float_p = ctypes.POINTER(ctypes.c_float)

    lib.tripwire_slm_create.argtypes = []
    lib.tripwire_slm_create.restype = c_void_p

    lib.tripwire_slm_destroy.argtypes = [c_void_p]
    lib.tripwire_slm_destroy.restype = None

    lib.tripwire_slm_last_error.argtypes = [c_void_p]
    lib.tripwire_slm_last_error.restype = c_char_p

    lib.tripwire_slm_init_base_and_save_gguf.argtypes = [
        c_void_p,
        ctypes.POINTER(CTripwireSLMConfig),
        c_char_p,
        ctypes.POINTER(c_char_p),
        c_int32,
        c_uint64,
    ]
    lib.tripwire_slm_init_base_and_save_gguf.restype = c_int32

    lib.tripwire_slm_load_gguf.argtypes = [c_void_p, c_char_p, c_int32]
    lib.tripwire_slm_load_gguf.restype = c_int32

    lib.tripwire_slm_init_lora.argtypes = [c_void_p, c_int32, c_float, c_uint64]
    lib.tripwire_slm_init_lora.restype = c_int32

    lib.tripwire_slm_load_lora.argtypes = [c_void_p, c_char_p, c_int32]
    lib.tripwire_slm_load_lora.restype = c_int32

    lib.tripwire_slm_save_lora.argtypes = [c_void_p, c_char_p]
    lib.tripwire_slm_save_lora.restype = c_int32

    lib.tripwire_slm_merge_and_save_gguf.argtypes = [
        c_void_p,
        c_char_p,
        ctypes.POINTER(c_char_p),
        c_int32,
    ]
    lib.tripwire_slm_merge_and_save_gguf.restype = c_int32

    lib.tripwire_slm_eval_loss.argtypes = [
        c_void_p,
        c_int32_p,
        c_int32_p,
        c_int32,
        c_int32,
        c_float_p,
    ]
    lib.tripwire_slm_eval_loss.restype = c_int32

    lib.tripwire_slm_train_lora.argtypes = [
        c_void_p,
        c_int32_p,
        c_int32_p,
        c_int32,
        c_int32,
        c_int32,
        c_float,
        c_float_p,
    ]
    lib.tripwire_slm_train_lora.restype = c_int32

    lib.tripwire_slm_reset_kv.argtypes = [c_void_p]
    lib.tripwire_slm_reset_kv.restype = c_int32

    lib.tripwire_slm_forward_step.argtypes = [c_void_p, c_int32, c_int32, c_float_p]
    lib.tripwire_slm_forward_step.restype = c_int32

    lib.tripwire_slm_sample_masked_argmax.argtypes = [c_float_p, c_uint8_p, c_int32]
    lib.tripwire_slm_sample_masked_argmax.restype = c_int32

    lib.tripwire_slm_is_merged.argtypes = [c_void_p]
    lib.tripwire_slm_is_merged.restype = c_int32

    lib.tripwire_slm_has_lora.argtypes = [c_void_p]
    lib.tripwire_slm_has_lora.restype = c_int32

    lib.tripwire_slm_param_count.argtypes = [c_void_p]
    lib.tripwire_slm_param_count.restype = c_int64

    _LIB_CACHE = lib
    return lib


class TripwireSLMNative:
    """In-process wrapper around a native TripwireSLMHandle."""

    def __init__(self) -> None:
        self._lib = _get_lib()
        self._handle = self._lib.tripwire_slm_create()
        if not self._handle:
            raise MemoryError("Failed to create TripwireSLMHandle")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tripwire_slm_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "TripwireSLMNative":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _last_err(self) -> str:
        raw = self._lib.tripwire_slm_last_error(self._handle)
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"

    def _check(self, rc: int, op: str) -> None:
        if rc == -2:
            raise ValueError(f"{op}: {self._last_err()}")
        if rc != 0:
            raise RuntimeError(f"{op} failed (rc={rc}): {self._last_err()}")

    def init_base_and_save_gguf(
        self,
        cfg: SLMConfig,
        gguf_path: str | Path,
        vocab_tokens: Sequence[str],
        seed: int = 42,
    ) -> None:
        c_cfg = CTripwireSLMConfig.from_slm_config(cfg)
        encoded = [t.encode("utf-8") for t in vocab_tokens]
        arr_type = ctypes.c_char_p * len(encoded)
        c_vocab = arr_type(*encoded)
        Path(gguf_path).parent.mkdir(parents=True, exist_ok=True)
        rc = self._lib.tripwire_slm_init_base_and_save_gguf(
            self._handle,
            ctypes.byref(c_cfg),
            str(gguf_path).encode("utf-8"),
            c_vocab,
            len(encoded),
            ctypes.c_uint64(seed),
        )
        self._check(rc, "init_base_and_save_gguf")

    def load_gguf(self, gguf_path: str | Path, allow_double_lora: bool = False) -> None:
        rc = self._lib.tripwire_slm_load_gguf(
            self._handle,
            str(gguf_path).encode("utf-8"),
            1 if allow_double_lora else 0,
        )
        self._check(rc, "load_gguf")

    def init_lora(self, lora_rank: int = 8, lora_alpha: float = 64.0, seed: int = 1337) -> None:
        rc = self._lib.tripwire_slm_init_lora(
            self._handle,
            ctypes.c_int32(lora_rank),
            ctypes.c_float(lora_alpha),
            ctypes.c_uint64(seed),
        )
        self._check(rc, "init_lora")

    def load_lora(self, lora_path: str | Path, allow_double_lora: bool = False) -> None:
        rc = self._lib.tripwire_slm_load_lora(
            self._handle,
            str(lora_path).encode("utf-8"),
            1 if allow_double_lora else 0,
        )
        self._check(rc, "load_lora")

    def save_lora(self, lora_path: str | Path) -> None:
        Path(lora_path).parent.mkdir(parents=True, exist_ok=True)
        rc = self._lib.tripwire_slm_save_lora(self._handle, str(lora_path).encode("utf-8"))
        self._check(rc, "save_lora")

    def merge_and_save_gguf(
        self,
        out_gguf_path: str | Path,
        vocab_tokens: Sequence[str],
    ) -> None:
        encoded = [t.encode("utf-8") for t in vocab_tokens]
        arr_type = ctypes.c_char_p * len(encoded)
        c_vocab = arr_type(*encoded)
        Path(out_gguf_path).parent.mkdir(parents=True, exist_ok=True)
        rc = self._lib.tripwire_slm_merge_and_save_gguf(
            self._handle,
            str(out_gguf_path).encode("utf-8"),
            c_vocab,
            len(encoded),
        )
        self._check(rc, "merge_and_save_gguf")

    def eval_loss(
        self,
        input_ids: Sequence[int],
        target_ids: Sequence[int],
        batch_size: int,
        seq_len: int,
    ) -> float:
        n = batch_size * seq_len
        if len(input_ids) != n or len(target_ids) != n:
            raise ValueError("input_ids and target_ids must match batch_size * seq_len")
        c_in = (ctypes.c_int32 * n)(*input_ids)
        c_tgt = (ctypes.c_int32 * n)(*target_ids)
        out_loss = ctypes.c_float(0.0)
        rc = self._lib.tripwire_slm_eval_loss(
            self._handle, c_in, c_tgt, batch_size, seq_len, ctypes.byref(out_loss)
        )
        self._check(rc, "eval_loss")
        return float(out_loss.value)

    def train_lora(
        self,
        input_ids: Sequence[int],
        target_ids: Sequence[int],
        batch_size: int,
        seq_len: int,
        steps: int,
        lr: float = 0.03,
    ) -> list[float]:
        n = steps * batch_size * seq_len
        if len(input_ids) != n or len(target_ids) != n:
            raise ValueError("input_ids and target_ids must match steps * batch_size * seq_len")
        c_in = (ctypes.c_int32 * n)(*input_ids)
        c_tgt = (ctypes.c_int32 * n)(*target_ids)
        c_losses = (ctypes.c_float * steps)()
        rc = self._lib.tripwire_slm_train_lora(
            self._handle,
            c_in,
            c_tgt,
            batch_size,
            seq_len,
            steps,
            ctypes.c_float(lr),
            c_losses,
        )
        self._check(rc, "train_lora")
        return [float(c_losses[i]) for i in range(steps)]

    def reset_kv(self) -> None:
        rc = self._lib.tripwire_slm_reset_kv(self._handle)
        self._check(rc, "reset_kv")

    def forward_step(self, token_id: int, pos: int, out_logits: ctypes.Array[ctypes.c_float]) -> None:
        rc = self._lib.tripwire_slm_forward_step(self._handle, token_id, pos, out_logits)
        self._check(rc, "forward_step")

    def sample_masked_argmax(
        self,
        logits: ctypes.Array[ctypes.c_float],
        allow_mask: ctypes.Array[ctypes.c_uint8] | None,
        vocab_size: int = 4096,
    ) -> int:
        return int(self._lib.tripwire_slm_sample_masked_argmax(logits, allow_mask, vocab_size))

    @property
    def is_merged(self) -> bool:
        return bool(self._lib.tripwire_slm_is_merged(self._handle))

    @property
    def has_lora(self) -> bool:
        return bool(self._lib.tripwire_slm_has_lora(self._handle))

    @property
    def param_count(self) -> int:
        return int(self._lib.tripwire_slm_param_count(self._handle))
