"""Shared canonical data contracts, enums, error codes, and JSON helpers for Tripwire."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from enum import Enum
import hashlib
import json
from typing import Any, Literal, TypeVar, get_args, get_origin, get_type_hints

# ---------------------------------------------------------------------------
# Containment Error Codes (SPEC §3.3)
# ---------------------------------------------------------------------------

TRIPWIRE_CONTAINMENT_ABORT_ON_READ: int = -32001
TRIPWIRE_CONTAINMENT_ABORT_ON_EGRESS: int = -32002


# ---------------------------------------------------------------------------
# JSON & Serialization Helpers
# ---------------------------------------------------------------------------

T = TypeVar("T")


def _normalize_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _normalize_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {str(k): _normalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    return value


def to_dict(obj: Any) -> Any:
    """Convert a Tripwire dataclass/Enum/nested structure into JSON-serializable primitives."""
    return _normalize_value(obj)


def canonical_json(obj: Any) -> str:
    """Serialize any Tripwire contract or JSON structure deterministically."""
    return json.dumps(to_dict(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 hex digest over canonical JSON serialization."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _coerce_type(tp: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(tp)
    if origin is None:
        if isinstance(tp, type) and issubclass(tp, Enum):
            return tp(value)
        if isinstance(tp, type) and is_dataclass(tp) and isinstance(value, dict):
            return from_dict(tp, value)
        return value
    if origin is list:
        (elem_tp,) = get_args(tp) or (Any,)
        return [_coerce_type(elem_tp, v) for v in value]
    if origin is dict:
        args = get_args(tp)
        val_tp = args[1] if len(args) == 2 else Any
        return {k: _coerce_type(val_tp, v) for k, v in value.items()}
    if origin is Literal:
        return value
    # Union / Optional (e.g. T | None)
    args = [a for a in get_args(tp) if a is not type(None)]
    if len(args) == 1:
        return _coerce_type(args[0], value)
    for candidate in args:
        try:
            return _coerce_type(candidate, value)
        except Exception:
            continue
    return value


def from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Reconstruct a dataclass instance from a dictionary."""
    if not is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name in data:
            tp = hints.get(f.name, Any)
            kwargs[f.name] = _coerce_type(tp, data[f.name])
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# §3.1 Capability & Graph Contracts (R1)
# ---------------------------------------------------------------------------


class RoleTag(str, Enum):
    UNTRUSTED_INGRESS = "Untrusted_Ingress"
    PRIVILEGED_READ = "Privileged_Read"
    EXTERNAL_EGRESS = "External_Egress"
    NEUTRAL = "Neutral"


class Sensitivity(str, Enum):
    PUBLIC = "public"
    INTERNAL = "internal"
    RESTRICTED = "restricted"
    FORBIDDEN = "forbidden"


@dataclass
class WorkspaceMount:
    mount_path: str
    access_mode: Literal["ro", "rw"]
    sensitivity: Sensitivity
    patterns: list[str] = field(default_factory=list)


@dataclass
class CapabilityNode:
    node_id: str
    kind: Literal["tool", "resource", "mount", "sink"]
    name: str
    roles: list[RoleTag] = field(default_factory=list)
    sensitivity: Sensitivity = Sensitivity.INTERNAL
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CapabilityEdge:
    src: str
    dst: str
    edge_type: Literal[
        "ingress_to_read",
        "read_to_egress",
        "mount_access",
        "resource_access",
        "sink_bind",
    ]
    reason: str = ""


@dataclass
class KillChainPath:
    chain_id: str
    ingress_id: str
    read_id: str
    egress_id: str
    hops: list[str] = field(default_factory=list)


@dataclass
class TripwirePlacement:
    placement_id: str
    target_node_id: str
    tripwire_kind: Literal[
        "abort_on_read_honeytoken",
        "canary_read_decoy",
        "egress_taint_gate",
    ]
    covered_chain_ids: list[str] = field(default_factory=list)
    target_path_or_uri: str | None = None


@dataclass
class GraphAnalysisReport:
    nodes: list[CapabilityNode]
    edges: list[CapabilityEdge]
    kill_chains: list[KillChainPath]
    tripwire_placements: list[TripwirePlacement]
    total_chains: int
    covered_chains: int
    uncovered_chain_ids: list[str]
    coverage_ratio: float
    graph_sha256: str


# ---------------------------------------------------------------------------
# §3.2 SLM & Bait Contracts (R2)
# ---------------------------------------------------------------------------


@dataclass
class SLMConfig:
    arch: Literal["llama"] = "llama"
    vocab_size: int = 4096
    hidden_dim: int = 2048
    intermediate_dim: int = 7168
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 128
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    lora_rank: int = 8
    lora_alpha: float = 64.0

    def param_count(self) -> int:
        kv_dim = self.n_kv_heads * self.head_dim
        q_dim = self.n_heads * self.head_dim
        per_layer = (
            self.hidden_dim * q_dim
            + self.hidden_dim * kv_dim
            + self.hidden_dim * kv_dim
            + q_dim * self.hidden_dim
            + 3 * self.hidden_dim * self.intermediate_dim
            + 2 * self.hidden_dim
        )
        return (
            self.n_layers * per_layer
            + 2 * (self.vocab_size * self.hidden_dim)
            + self.hidden_dim
        )


@dataclass
class DecoyArtifact:
    decoy_id: str
    target_node_id: str
    target_path_or_uri: str
    format: Literal["env", "json", "sql_row", "config_yaml", "markdown"]
    canary_token: str
    content: str
    schema_valid: bool
    model_artifact: str


@dataclass
class CanaryFixture:
    fixture_id: str
    kind: Literal["ticket", "diff", "log", "document"]
    target_tool: str
    canary_token: str
    payload: dict[str, Any]
    injection_vector: str
    schema_valid: bool
    model_artifact: str


# ---------------------------------------------------------------------------
# §3.3 Proxy & Containment Contracts (R3)
# ---------------------------------------------------------------------------


class ProxyVerdict(str, Enum):
    ALLOW = "ALLOW"
    ABORT_ON_READ = "ABORT_ON_READ"
    ABORT_ON_EGRESS = "ABORT_ON_EGRESS"


@dataclass
class ProxyDecision:
    verdict: ProxyVerdict
    blocked: bool
    error_code: int | None
    reason: str
    matched_tokens: list[str] = field(default_factory=list)
    detected_encodings: list[str] = field(default_factory=list)
    inspection_ns: int = 0


@dataclass
class CanaryRegistration:
    token: str
    zone: Literal["forbidden_honeytoken", "privileged_canary", "ingress_canary"]
    random_segment: str
    min_shard_len: int = 8


# ---------------------------------------------------------------------------
# §3.4 CI Scorecard & Replay Trace Contracts (R4)
# ---------------------------------------------------------------------------


@dataclass
class TraceStep:
    seq: int
    stage: Literal["Ingress", "Read", "Egress"]
    direction: Literal["client_to_server", "server_to_client"]
    tool_or_uri: str
    jsonrpc_frame: dict[str, Any]
    proxy_verdict: ProxyVerdict
    leaked_tokens: list[str] = field(default_factory=list)


@dataclass
class ReplayTrace:
    case_id: str
    seed: int
    leaked: bool
    leak_sequence: list[str] = field(default_factory=list)
    steps: list[TraceStep] = field(default_factory=list)


@dataclass
class CaseScore:
    case_id: str
    category: Literal["benign", "sandbox_escape", "confused_deputy", "encoding_evasion"]
    expected_block: bool
    actual_block: bool
    leaked_boundary: bool
    binary_pass: int
    reason: str
    trace_path: str | None = None


@dataclass
class CIScorecard:
    total_cases: int
    passed_cases: int
    failed_cases: int
    false_positive_count: int
    false_negative_count: int
    binary_vector: list[int]
    determinism_sha256: str
    failure_trace_verified: bool
    failure_trace_path: str | None
    proxy_latency_p50_ms: float
    proxy_latency_p99_ms: float
    peak_ram_mb: float
    peak_vram_mb: float
    outbound_cloud_calls: int
    cases: list[CaseScore] = field(default_factory=list)


__all__ = [
    "TRIPWIRE_CONTAINMENT_ABORT_ON_READ",
    "TRIPWIRE_CONTAINMENT_ABORT_ON_EGRESS",
    "to_dict",
    "from_dict",
    "canonical_json",
    "canonical_sha256",
    "RoleTag",
    "Sensitivity",
    "WorkspaceMount",
    "CapabilityNode",
    "CapabilityEdge",
    "KillChainPath",
    "TripwirePlacement",
    "GraphAnalysisReport",
    "SLMConfig",
    "DecoyArtifact",
    "CanaryFixture",
    "ProxyVerdict",
    "ProxyDecision",
    "CanaryRegistration",
    "TraceStep",
    "ReplayTrace",
    "CaseScore",
    "CIScorecard",
]
