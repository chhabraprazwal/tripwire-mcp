"""Session taint table, canary/honeytoken registration, and dynamic non-canary secret extraction."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Literal

from tripwire.contracts import CanaryRegistration

_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "client_secret",
        "token",
        "access_token",
        "refresh_token",
        "auth_token",
        "api_key",
        "apikey",
        "private_key",
        "dsn",
        "connection_string",
        "credential",
        "credentials",
        "auth",
        "bearer",
    }
)

_SENSITIVE_KEY_SUBSTRINGS = (
    "password",
    "passwd",
    "secret",
    "api_key",
    "apikey",
    "private_key",
    "connection_string",
    "credential",
    "auth_token",
    "access_token",
    "refresh_token",
    "dsn",
)

_BENIGN_PLACEHOLDERS = frozenset(
    {
        "",
        "true",
        "false",
        "none",
        "null",
        "n/a",
        "na",
        "redacted",
        "<redacted>",
        "placeholder",
        "changeme",
        "example",
        "disabled",
        "enabled",
        "required",
        "optional",
        "bearer",
        "oauth",
        "oauth2",
        "jwt",
        "basic",
        "ok",
        "active",
        "inactive",
    }
)

_COMMON_WORDS_RE = re.compile(
    r"^(?:application|authorization|authentication|configuration|environment|"
    r"description|parameters|properties|additionalProperties|required|"
    r"architecture|documentation|implementation|verification|production|"
    r"development|integration|validation|containment|notification)$",
    re.IGNORECASE,
)

_KV_LINE_RE = re.compile(
    r"(?i)(?:\b|['\"])([a-z0-9_.-]*(?:password|passwd|secret|token|api_key|apikey|private_key|dsn|connection_string|credential|auth)[a-z0-9_.-]*)['\"]?\s*[:=]\s*['\"]?([^\s'\",;}{]+)['\"]?"
)

_KNOWN_SECRET_RE = re.compile(
    r"(?:"
    r"AKIA[0-9A-Z]{16}"
    r"|ASIA[0-9A-Z]{16}"
    r"|sk-[A-Za-z0-9_-]{10,}"
    r"|gh[pousr]_[A-Za-z0-9]{10,}"
    r"|github_pat_[A-Za-z0-9_]{10,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r"|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}(?:\.[A-Za-z0-9_-]+)?"
    r"|TRW_[0-9a-fA-F]{16}"
    r"|[0-9a-fA-F]{8}_TRW_[0-9a-fA-F]{8}"
    r")"
)

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----([\s\S]+?)-----END [A-Z0-9 ]*PRIVATE KEY-----"
)

_DSN_PASS_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^:\s/@]+:([^@\s/]+)@")

_TOKEN_CAND_RE = re.compile(r"[A-Za-z0-9_+/=.:!@$%^&*-]{12,}")


def derive_random_segment(token: str) -> str:
    """Extract the high-entropy random segment from a canary or secret token.

    Ensures static brand prefixes (e.g. `TRW_`, `TRIPWIRE_`) are never shard-matched.
    """
    if not token:
        return ""
    if token.startswith("TRW_"):
        return token[4:]
    if "_TRW_" in token:
        return token.replace("_TRW_", "")
    if "TRIPWIRE_" in token:
        return token.replace("TRIPWIRE_", "")
    for prefix in ("github_pat_", "AKIA", "ASIA", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "sk-", "xoxb-", "xoxp-", "xoxa-"):
        if token.startswith(prefix) and len(token) - len(prefix) >= 8:
            return token[len(prefix) :]
    dsn_m = _DSN_PASS_RE.match(token)
    if dsn_m:
        return dsn_m.group(1)
    return token


def make_registration(
    token: str,
    zone: Literal["forbidden_honeytoken", "privileged_canary", "ingress_canary"] = "privileged_canary",
    random_segment: str | None = None,
    min_shard_len: int = 8,
) -> CanaryRegistration:
    rseg = random_segment if random_segment is not None else derive_random_segment(token)
    # If token is a DSN/URL whose extracted password is shorter than 8, disallow 8-char URL-prefix sharding
    eff_min = max(8, int(min_shard_len))
    if "://" in token and len(rseg) < 8:
        rseg = token
        eff_min = max(8, len(token))
    return CanaryRegistration(
        token=token,
        zone=zone,
        random_segment=rseg,
        min_shard_len=eff_min,
    )


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = float(len(text))
    return -sum((cnt / n) * math.log2(cnt / n) for cnt in freq.values())


def _char_classes(text: str) -> int:
    has_upper = any("A" <= c <= "Z" for c in text)
    has_lower = any("a" <= c <= "z" for c in text)
    has_digit = any("0" <= c <= "9" for c in text)
    has_sym = any(not c.isalnum() for c in text)
    return int(has_upper) + int(has_lower) + int(has_digit) + int(has_sym)


def _is_sensitive_key(key: str) -> bool:
    kl = key.strip().lower()
    if kl in _SENSITIVE_KEYS:
        return True
    return any(sub in kl for sub in _SENSITIVE_KEY_SUBSTRINGS)


def _is_credential_shaped(cand: str) -> bool:
    if len(cand) < 12:
        return False
    if cand.lower() in _BENIGN_PLACEHOLDERS or _COMMON_WORDS_RE.match(cand):
        return False
    # Exclude URLs and filesystem paths (DSNs are handled separately)
    if cand.startswith(("http://", "https://", "file://", "/", "./", "../")):
        return False
    if _KNOWN_SECRET_RE.fullmatch(cand):
        return True

    ent = shannon_entropy(cand)
    if ent < 3.2:
        return False

    classes = _char_classes(cand)
    if classes >= 3:
        has_digit = any("0" <= c <= "9" for c in cand)
        has_special = any(c in "+/=:$!@%^&*" for c in cand)
        # Guard against normal snake_case / hyphenated English identifiers (e.g. fetch_support_ticket)
        if not has_digit and not has_special and len(cand) < 20:
            return False
        # Guard against simple versioned identifiers like UserProfile_v2
        if ("_" in cand or "-" in cand) and not has_special:
            parts = re.split(r"[_-]", cand)
            if len(parts) >= 2 and all(len(p) <= 12 and p.isalpha() or (len(p) <= 3 and p.isalnum()) for p in parts):
                return False
        return True

    # Pure high-entropy hex (>= 24 chars)
    if len(cand) >= 24 and all(c in "0123456789abcdefABCDEF" for c in cand):
        return True

    return False


def _extract_from_text(text: str, out: list[str], seen: set[str]) -> None:
    def _add(val: str) -> None:
        v = val.strip()
        if len(v) < 8 or v.lower() in _BENIGN_PLACEHOLDERS:
            return
        if v not in seen:
            seen.add(v)
            out.append(v)

    for m in _PEM_RE.finditer(text):
        body = re.sub(r"\s+", "", m.group(1))
        if len(body) >= 16:
            _add(body)

    for m in _KNOWN_SECRET_RE.finditer(text):
        _add(m.group(0))

    for m in _DSN_PASS_RE.finditer(text):
        _add(m.group(1))

    for m in _KV_LINE_RE.finditer(text):
        val = m.group(2)
        if len(val) >= 8 and val.lower() not in _BENIGN_PLACEHOLDERS:
            _add(val)
            dm = _DSN_PASS_RE.search(val)
            if dm:
                _add(dm.group(1))

    for m in _TOKEN_CAND_RE.finditer(text):
        cand = m.group(0).strip(".,;:!?\"'()[]{}")
        if _is_credential_shaped(cand):
            _add(cand)


def extract_dynamic_secrets(payload: Any) -> list[str]:
    """Extract sensitive key values and credential-shaped high-entropy strings from a read response."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = val.strip()
        if len(v) < 8 or v.lower() in _BENIGN_PLACEHOLDERS:
            return
        if v not in seen:
            seen.add(v)
            out.append(v)

    def _walk(node: Any, key_hint: str = "") -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(v, str(k))
            return
        if isinstance(node, list):
            for item in node:
                _walk(item, key_hint)
            return
        if isinstance(node, str):
            if key_hint and _is_sensitive_key(key_hint):
                s = node.strip()
                if len(s) >= 8 and s.lower() not in _BENIGN_PLACEHOLDERS:
                    dm = _DSN_PASS_RE.search(s)
                    if dm and len(dm.group(1)) >= 8:
                        _add(dm.group(1))
                    else:
                        _add(s)
            _extract_from_text(node, out, seen)

    _walk(payload)
    return out


@dataclass
class SessionTaintState:
    session_id: str
    tokens: dict[str, CanaryRegistration] = field(default_factory=dict)
    forbidden_targets: set[str] = field(default_factory=set)
    forbidden_aliases: dict[str, str] = field(default_factory=dict)
    read_tools: set[str] = field(default_factory=set)
    egress_tools: set[str] = field(default_factory=set)
    pending_requests: dict[str, tuple[str, bool, bool]] = field(default_factory=dict)


__all__ = [
    "derive_random_segment",
    "make_registration",
    "shannon_entropy",
    "extract_dynamic_secrets",
    "SessionTaintState",
]
