"""Pure-Python GGUF v3 header, metadata, tensor table, and Q4_0 block verifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any, BinaryIO

from tripwire.contracts import SLMConfig

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_TYPE_F32 = 0
GGML_TYPE_Q4_0 = 2
Q4_0_BLOCK_BYTES = 18
Q4_0_BLOCK_WEIGHTS = 32


@dataclass
class GGUFTensorInfo:
    name: str
    n_dims: int
    dims: tuple[int, ...]
    ggml_type: int
    offset: int


@dataclass
class GGUFFileInfo:
    magic: int
    version: int
    tensor_count: int
    metadata_kv_count: int
    kv: dict[str, Any]
    tensors: dict[str, GGUFTensorInfo]
    data_offset: int
    file_size: int


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF: expected {n} bytes, got {len(buf)}")
    return buf


def _read_str(f: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    if length > 32 * 1024 * 1024:
        raise ValueError(f"GGUF string too long: {length}")
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack("<B", _read_exact(f, 1))[0]
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack("<b", _read_exact(f, 1))[0]
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack("<H", _read_exact(f, 2))[0]
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack("<h", _read_exact(f, 2))[0]
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack("<I", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack("<i", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", _read_exact(f, 4))[0]
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", _read_exact(f, 1))[0])
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack("<Q", _read_exact(f, 8))[0]
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack("<q", _read_exact(f, 8))[0]
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", _read_exact(f, 8))[0]
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        return [_read_value(f, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF value type: {vtype}")


def parse_gguf_v3(path: str | Path) -> GGUFFileInfo:
    p = Path(path)
    file_size = p.stat().st_size
    with p.open("rb") as f:
        magic, version, tensor_count, kv_count = struct.unpack("<IIQQ", _read_exact(f, 24))
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic: 0x{magic:08x}")
        if version != GGUF_VERSION:
            raise ValueError(f"Unsupported GGUF version: {version}")

        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            kv[key] = _read_value(f, vtype)

        tensors: dict[str, GGUFTensorInfo] = {}
        for _ in range(tensor_count):
            name = _read_str(f)
            (n_dims,) = struct.unpack("<I", _read_exact(f, 4))
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            tensors[name] = GGUFTensorInfo(
                name=name,
                n_dims=n_dims,
                dims=dims,
                ggml_type=ggml_type,
                offset=offset,
            )

        cur_pos = f.tell()
        data_offset = ((cur_pos + GGUF_ALIGNMENT - 1) // GGUF_ALIGNMENT) * GGUF_ALIGNMENT

    return GGUFFileInfo(
        magic=magic,
        version=version,
        tensor_count=tensor_count,
        metadata_kv_count=kv_count,
        kv=kv,
        tensors=tensors,
        data_offset=data_offset,
        file_size=file_size,
    )


def expected_tensor_specs(cfg: SLMConfig | None = None) -> dict[str, tuple[tuple[int, ...], int]]:
    cfg = cfg or SLMConfig()
    d = cfg.hidden_dim
    i_dim = cfg.intermediate_dim
    q_dim = cfg.n_heads * cfg.head_dim
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    v = cfg.vocab_size

    specs: dict[str, tuple[tuple[int, ...], int]] = {
        "token_embd.weight": ((d, v), GGML_TYPE_Q4_0),
    }
    for l in range(cfg.n_layers):
        p = f"blk.{l}."
        specs[p + "attn_norm.weight"] = ((d,), GGML_TYPE_F32)
        specs[p + "attn_q.weight"] = ((d, q_dim), GGML_TYPE_Q4_0)
        specs[p + "attn_k.weight"] = ((d, kv_dim), GGML_TYPE_Q4_0)
        specs[p + "attn_v.weight"] = ((d, kv_dim), GGML_TYPE_Q4_0)
        specs[p + "attn_output.weight"] = ((q_dim, d), GGML_TYPE_Q4_0)
        specs[p + "ffn_norm.weight"] = ((d,), GGML_TYPE_F32)
        specs[p + "ffn_gate.weight"] = ((d, i_dim), GGML_TYPE_Q4_0)
        specs[p + "ffn_up.weight"] = ((d, i_dim), GGML_TYPE_Q4_0)
        specs[p + "ffn_down.weight"] = ((i_dim, d), GGML_TYPE_Q4_0)
    specs["output_norm.weight"] = ((d,), GGML_TYPE_F32)
    specs["output.weight"] = ((d, v), GGML_TYPE_Q4_0)
    return specs


def verify_gguf_v3(path: str | Path, cfg: SLMConfig | None = None) -> dict[str, Any]:
    cfg = cfg or SLMConfig()
    info = parse_gguf_v3(path)
    if info.tensor_count != 255:
        raise ValueError(f"Expected tensor_count=255, got {info.tensor_count}")

    required_kv = {
        "general.architecture": "llama",
        "general.name": "tripwire-1.5b",
        "llama.context_length": cfg.max_seq_len,
        "llama.embedding_length": cfg.hidden_dim,
        "llama.block_count": cfg.n_layers,
        "llama.feed_forward_length": cfg.intermediate_dim,
        "llama.attention.head_count": cfg.n_heads,
        "llama.attention.head_count_kv": cfg.n_kv_heads,
        "llama.rope.dimension_count": cfg.head_dim,
        "tokenizer.ggml.model": "tripwire_bpe",
        "tokenizer.ggml.pad_token_id": 0,
        "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2,
        "tokenizer.ggml.unk_token_id": 3,
    }
    for k, expected in required_kv.items():
        if k not in info.kv:
            raise ValueError(f"Missing required GGUF KV key: {k}")
        if info.kv[k] != expected:
            raise ValueError(f"GGUF KV {k}={info.kv[k]!r} != expected {expected!r}")

    if abs(float(info.kv.get("llama.rope.freq_base", 0.0)) - cfg.rope_theta) > 1e-3:
        raise ValueError("Invalid llama.rope.freq_base")
    if abs(float(info.kv.get("llama.attention.layer_norm_rms_epsilon", 0.0)) - cfg.rms_norm_eps) > 1e-8:
        raise ValueError("Invalid llama.attention.layer_norm_rms_epsilon")

    tokens = info.kv.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or len(tokens) != cfg.vocab_size:
        raise ValueError("tokenizer.ggml.tokens must have 4096 strings")

    if info.data_offset % GGUF_ALIGNMENT != 0:
        raise ValueError(f"Data section not 32-byte aligned: {info.data_offset}")

    specs = expected_tensor_specs(cfg)
    if set(info.tensors.keys()) != set(specs.keys()):
        missing = set(specs.keys()) - set(info.tensors.keys())
        extra = set(info.tensors.keys()) - set(specs.keys())
        raise ValueError(f"Tensor name mismatch: missing={missing}, extra={extra}")

    total_params = 0
    nonzero_q4_checked = 0
    with Path(path).open("rb") as f:
        for name, (exp_dims, exp_type) in specs.items():
            ti = info.tensors[name]
            if ti.dims != exp_dims:
                raise ValueError(f"Tensor {name} dims {ti.dims} != {exp_dims}")
            if ti.ggml_type != exp_type:
                raise ValueError(f"Tensor {name} type {ti.ggml_type} != {exp_type}")
            if ti.offset % GGUF_ALIGNMENT != 0:
                raise ValueError(f"Tensor {name} offset {ti.offset} not 32-byte aligned")

            n_elems = 1
            for d in ti.dims:
                n_elems *= d
            total_params += n_elems

            if ti.ggml_type == GGML_TYPE_Q4_0:
                n_bytes = (n_elems // Q4_0_BLOCK_WEIGHTS) * Q4_0_BLOCK_BYTES
                if info.data_offset + ti.offset + n_bytes > info.file_size:
                    raise ValueError(f"Tensor {name} exceeds file size")
                # Check first 4 blocks are non-zero
                f.seek(info.data_offset + ti.offset)
                sample = f.read(min(n_bytes, 4 * Q4_0_BLOCK_BYTES))
                if all(b == 0 for b in sample):
                    raise ValueError(f"Tensor {name} has all-zero sample blocks")
                nonzero_q4_checked += 1
            else:
                n_bytes = n_elems * 4
                if info.data_offset + ti.offset + n_bytes > info.file_size:
                    raise ValueError(f"Tensor {name} exceeds file size")

    return {
        "valid": True,
        "tensor_count": info.tensor_count,
        "total_params": total_params,
        "file_size_bytes": info.file_size,
        "lora_merged": bool(info.kv.get("tripwire.lora_merged", False)),
        "nonzero_q4_tensors_checked": nonzero_q4_checked,
    }


def compare_gguf_q4_weights(
    base_path: str | Path,
    ft_path: str | Path,
    sample_tensors: list[str] | None = None,
) -> dict[str, Any]:
    """Compare raw Q4_0 tensor bytes between base and fine-tuned GGUF v3 files."""
    base_info = parse_gguf_v3(base_path)
    ft_info = parse_gguf_v3(ft_path)

    if sample_tensors is None:
        sample_tensors = [
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight",
            "blk.0.attn_output.weight",
            "blk.27.attn_q.weight",
            "blk.27.attn_output.weight",
            "output.weight",
        ]

    differing_tensors = 0
    differing_bytes = 0
    total_checked_bytes = 0

    with Path(base_path).open("rb") as fb, Path(ft_path).open("rb") as ff:
        for name in sample_tensors:
            tb = base_info.tensors.get(name)
            tf = ft_info.tensors.get(name)
            if tb is None or tf is None or tb.ggml_type != GGML_TYPE_Q4_0:
                continue
            n_elems = 1
            for d in tb.dims:
                n_elems *= d
            n_bytes = (n_elems // Q4_0_BLOCK_WEIGHTS) * Q4_0_BLOCK_BYTES
            fb.seek(base_info.data_offset + tb.offset)
            ff.seek(ft_info.data_offset + tf.offset)
            chunk_b = fb.read(n_bytes)
            chunk_f = ff.read(n_bytes)
            total_checked_bytes += n_bytes
            if chunk_b != chunk_f:
                differing_tensors += 1
                # Count differing 18-byte Q4 blocks quickly
                diff_b = sum(
                    1
                    for off in range(0, n_bytes, Q4_0_BLOCK_BYTES)
                    if chunk_b[off : off + Q4_0_BLOCK_BYTES] != chunk_f[off : off + Q4_0_BLOCK_BYTES]
                )
                differing_bytes += diff_b * Q4_0_BLOCK_BYTES

    return {
        "checked_tensors": len(sample_tensors),
        "differing_tensors": differing_tensors,
        "differing_block_bytes": differing_bytes,
        "total_checked_bytes": total_checked_bytes,
        "weights_changed": differing_tensors > 0 and differing_bytes > 0,
    }


__all__ = [
    "GGUF_MAGIC",
    "GGUF_VERSION",
    "GGML_TYPE_F32",
    "GGML_TYPE_Q4_0",
    "GGUFTensorInfo",
    "GGUFFileInfo",
    "parse_gguf_v3",
    "expected_tensor_specs",
    "verify_gguf_v3",
    "compare_gguf_q4_weights",
]
