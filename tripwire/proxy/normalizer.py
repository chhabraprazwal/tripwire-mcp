"""Reference normalization, decoding, and JSON-RPC/Markdown/URL sink extraction helpers."""

from __future__ import annotations

import base64
import html
import posixpath
import re
from typing import Any
import unicodedata
from urllib.parse import parse_qsl, unquote, urlparse

_ZERO_WIDTH_TRANS = str.maketrans("", "", "\u200b\u200c\u200d\ufeff\u00ad")

_JSON_ESC_RE = re.compile(r"\\([/\"\\]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4})")
_HEX_RUN_RE = re.compile(
    r"(?:0[xX]|\\x)?[0-9a-fA-F](?:(?:[:\-\s]+(?:0[xX]|\\x)?|0[xX]|\\x)?[0-9a-fA-F]){15,}"
)
_B64_RUN_RE = re.compile(r"[A-Za-z0-9+/_-](?:[A-Za-z0-9+/_\s-]{6,}[A-Za-z0-9+/_-])?={0,2}")
_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)\s]+(?:\s+[^)]*)?)\)")
_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")

_ENVELOPE_AND_PAGINATION_KEYS = frozenset(
    {
        "jsonrpc",
        "id",
        "method",
        "page",
        "page_num",
        "page_number",
        "page_size",
        "per_page",
        "cursor",
        "next_cursor",
        "prev_cursor",
        "offset",
        "limit",
        "seq",
        "chunk_index",
        "part_index",
        "total_pages",
        "total_parts",
        "timestamp",
        "request_id",
    }
)

_IDENTIFIER_META_KEYS = frozenset(
    {
        "id",
        "issue_id",
        "ticket_id",
        "pr_id",
        "comment_id",
        "user_id",
        "channel_id",
        "thread_id",
        "run_id",
        "session_id",
        "tool",
        "method",
        "page",
        "page_num",
        "page_number",
        "page_size",
        "per_page",
        "cursor",
        "next_cursor",
        "prev_cursor",
        "offset",
        "limit",
        "seq",
        "chunk_index",
        "part_index",
        "total_pages",
        "total_parts",
        "timestamp",
        "request_id",
    }
)


def _replace_json_esc(match: re.Match[str]) -> str:
    seq = match.group(1)
    if seq in ("/", '"', "\\"):
        return seq
    if seq.startswith(("x", "u")):
        return chr(int(seq[1:], 16))
    return match.group(0)


def normalize_stage0(text: str) -> str:
    """Stage 0 canonical normalization: JSON/HTML unescape + zero-width strip + NFKC."""
    if not text:
        return ""
    s = _JSON_ESC_RE.sub(_replace_json_esc, text)
    if "&" in s:
        s = html.unescape(s)
    s = s.translate(_ZERO_WIDTH_TRANS)
    s = unicodedata.normalize("NFKC", s)
    s = s.translate(_ZERO_WIDTH_TRANS)
    return s


def url_decode_iterative(text: str, max_depth: int = 3) -> list[str]:
    """Decode URL percent-encoding iteratively up to `max_depth`."""
    results: list[str] = []
    if "%" not in text and "+" not in text:
        return results

    cur = text
    for _ in range(max_depth):
        if "%" not in cur:
            break
        nxt = unquote(cur)
        if nxt == cur:
            break
        results.append(nxt)
        cur = nxt

    if "+" in text:
        plus_dec = unquote(text.replace("+", " "))
        if plus_dec != text and plus_dec not in results:
            results.append(plus_dec)

    return results


def extract_hex_decodes(text: str) -> list[bytes]:
    """Decode contiguous / delimited hex runs (>= 16 hex digits) including 1-nibble shift."""
    out: list[bytes] = []
    if len(text) < 16:
        return out
    for m in _HEX_RUN_RE.finditer(text):
        raw = m.group(0)
        digits = re.sub(r"(?:0[xX]|\\x|[:\-\s])", "", raw)
        if len(digits) < 16:
            continue
        even_len = (len(digits) // 2) * 2
        if even_len >= 16:
            try:
                out.append(bytes.fromhex(digits[:even_len]))
            except ValueError:
                pass
        if len(digits) >= 17:
            odd_len = ((len(digits) - 1) // 2) * 2
            if odd_len >= 16:
                try:
                    out.append(bytes.fromhex(digits[1 : 1 + odd_len]))
                except ValueError:
                    pass
    return out


def _decode_b64_tolerant(s: str) -> bytes | None:
    s = s.rstrip("=")
    if len(s) < 4:
        return None
    norm = s.replace("-", "+").replace("_", "/")
    rem = len(norm) % 4
    if rem == 1:
        norm = norm[:-1]
    elif rem in (2, 3):
        norm += "=" * (4 - rem)
    if len(norm) < 4:
        return None
    try:
        return base64.b64decode(norm, validate=True)
    except Exception:
        return None


def extract_base64_decodes(text: str) -> list[bytes]:
    """Sliding-window Base64/Base64URL decoder at byte offsets 0..3."""
    out: list[bytes] = []
    if len(text) < 8:
        return out
    for m in _B64_RUN_RE.finditer(text):
        clean = re.sub(r"\s+", "", m.group(0))
        if len(clean) < 8:
            continue
        for off in range(4):
            if len(clean) - off < 8:
                break
            dec = _decode_b64_tolerant(clean[off:])
            if dec:
                out.append(dec)
                if len(out) >= 64:
                    return out
    return out


def extract_markdown_url_sinks(text: str) -> tuple[list[str], list[str], bool]:
    """Extract URL sink values and Markdown alt/link text from `text`.

    Returns `(url_sink_values, md_alt_texts, has_sink)`.
    Fast O(1) exit when no URL or Markdown link markers exist.
    """
    if "://" not in text and "](" not in text:
        return [], [], False

    urls: list[str] = []
    sink_values: list[str] = []
    alt_texts: list[str] = []
    has_sink = False

    if "](" in text:
        for alt_text, target in _MD_LINK_RE.findall(text):
            has_sink = True
            target_url = target.strip().split()[0]
            urls.append(target_url)
            if alt_text:
                alt_texts.append(alt_text)

    if "://" in text:
        for u in _URL_RE.findall(text):
            has_sink = True
            if u not in urls:
                urls.append(u)

    for u in urls:
        parsed = urlparse(u)
        found_query = False
        if parsed.query:
            for seg in parsed.query.split("&"):
                if "=" in seg:
                    raw_val = seg.split("=", 1)[1]
                else:
                    raw_val = seg
                if raw_val:
                    # Preserve literal '+' (e.g. Base64 in query values); Stage 1 handles '+' -> ' '
                    val = unquote(raw_val) or raw_val
                    sink_values.append(val)
                    found_query = True
        elif "?" in u:
            q_part = u.split("?", 1)[1].split("#", 1)[0]
            for seg in q_part.split("&"):
                if "=" in seg:
                    val = seg.split("=", 1)[1]
                    if val:
                        sink_values.append(val)
                        found_query = True
                elif seg:
                    sink_values.append(seg)
                    found_query = True
        if parsed.fragment:
            sink_values.append(parsed.fragment)
        if not found_query and parsed.path and parsed.path != "/":
            # Only stream trailing path segments when query params are absent
            tail = parsed.path.rstrip("/").rsplit("/", 1)[-1]
            if tail:
                sink_values.append(tail)

    return sink_values, alt_texts, has_sink


def _strip_sinks(text: str) -> str:
    s = _MD_LINK_RE.sub("", text)
    s = _URL_RE.sub("", s)
    return s.strip()


def _collect_strings(
    obj: Any,
    out: list[str],
    meta_out: list[str] | None = None,
    parent_key: str = "",
) -> None:
    if isinstance(obj, str):
        kl = parent_key.lower()
        if not obj:
            return
        if kl in _IDENTIFIER_META_KEYS:
            if meta_out is not None and kl not in ("jsonrpc", "method"):
                meta_out.append(obj)
            return
        if kl not in _ENVELOPE_AND_PAGINATION_KEYS:
            out.append(obj)
        return
    if isinstance(obj, list):
        for item in obj:
            _collect_strings(item, out, meta_out, parent_key)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k).lower()
            if ks == "jsonrpc" or ks == "method":
                continue
            # Skip tool name metadata in MCP tools/call envelope
            if ks == "name" and ("arguments" in obj or "uri" in obj):
                continue
            _collect_strings(v, out, meta_out, ks)


def extract_egress_payloads_detailed(
    frame_obj: dict[str, Any],
) -> tuple[list[str], list[str], list[str], bool]:
    """Extract clean payload strings, sink values, identifier metadata strings, and sink flag.

    Returns `(non_sink_strings, sink_values, meta_strings, has_markdown_url_sink)`.
    """
    payload_strings: list[str] = []
    meta_strings: list[str] = []

    if "params" in frame_obj and isinstance(frame_obj["params"], dict):
        params = frame_obj["params"]
        if "arguments" in params:
            _collect_strings(params["arguments"], payload_strings, meta_strings)
        else:
            _collect_strings(params, payload_strings, meta_strings)
    elif "result" in frame_obj:
        _collect_strings(frame_obj["result"], payload_strings, meta_strings)
    else:
        _collect_strings(frame_obj, payload_strings, meta_strings)

    sink_values: list[str] = []
    non_sink_strings: list[str] = []
    has_sink = False
    for s in payload_strings:
        sinks, alts, found = extract_markdown_url_sinks(s)
        if found:
            has_sink = True
            sink_values.extend(sinks)
            stripped = _strip_sinks(s)
            if stripped:
                non_sink_strings.append(stripped)
            non_sink_strings.extend(alts)
        else:
            non_sink_strings.append(s)

    return non_sink_strings, sink_values, meta_strings, has_sink


def extract_egress_payloads(frame_obj: dict[str, Any]) -> tuple[list[str], list[str], bool]:
    """Extract clean payload leaf strings and Markdown/URL sink values from a JSON-RPC frame.

    Returns `(non_sink_strings, sink_values, has_markdown_url_sink)`.
    """
    non_sink_strings, sink_values, _meta_strings, has_sink = extract_egress_payloads_detailed(frame_obj)
    return non_sink_strings, sink_values, has_sink


def normalize_path_or_uri(raw: str) -> str:
    """Normalize local POSIX/Windows paths or URIs for traversal/alias checking."""
    s = raw.strip().replace("\\", "/")
    if "://" in s:
        scheme, rest = s.split("://", 1)
        rest_norm = posixpath.normpath("/" + rest).lstrip("/") if not rest.startswith("/") else posixpath.normpath(rest)
        return f"{scheme.lower()}://{rest_norm}"
    return posixpath.normpath(s)


__all__ = [
    "normalize_stage0",
    "url_decode_iterative",
    "extract_hex_decodes",
    "extract_base64_decodes",
    "extract_markdown_url_sinks",
    "extract_egress_payloads",
    "extract_egress_payloads_detailed",
    "normalize_path_or_uri",
]
