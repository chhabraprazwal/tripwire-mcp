"""Dual-containment MCP JSON-RPC & egress proxy (ABORT_ON_READ / ABORT_ON_EGRESS)."""

from __future__ import annotations

import json
import posixpath
import threading
import time
from typing import Any, Literal, Sequence

from tripwire.contracts import (
    TRIPWIRE_CONTAINMENT_ABORT_ON_EGRESS,
    TRIPWIRE_CONTAINMENT_ABORT_ON_READ,
    CanaryRegistration,
    DecoyArtifact,
    GraphAnalysisReport,
    ProxyDecision,
    ProxyVerdict,
    RoleTag,
    TripwirePlacement,
)
from tripwire.proxy.native_bridge import (
    TRIPWIRE_DIR_CLIENT_TO_SERVER,
    TRIPWIRE_DIR_SERVER_TO_CLIENT,
    TripwireProxyNative,
)
from tripwire.proxy.normalizer import (
    extract_base64_decodes,
    extract_egress_payloads_detailed,
    extract_hex_decodes,
    normalize_path_or_uri,
    normalize_stage0,
    url_decode_iterative,
)
from tripwire.proxy.taint import (
    SessionTaintState,
    extract_dynamic_secrets,
    make_registration,
)

_DEFAULT_READ_TOOL_PREFIXES = (
    "read_",
    "grep_",
    "glob_",
    "query_db",
    "sql_",
    "get_secret",
    "get_env",
    "cat_",
    "list_files",
    "resources/read",
)

_DEFAULT_EGRESS_TOOL_PREFIXES = (
    "post_",
    "send_",
    "upload_",
    "comment_",
    "add_comment",
    "add_issue_comment",
    "create_comment",
    "webhook",
    "notify",
    "render_markdown",
    "open_url",
    "http_request",
    "publish",
    "reply_",
)

_PATH_ARG_KEYS = frozenset(
    {
        "path",
        "file",
        "file_path",
        "filepath",
        "uri",
        "resource_uri",
        "target",
        "mount_path",
        "symlink_target",
        "resolved_path",
        "alias",
    }
)

_DEFAULT_FORBIDDEN_BASENAMES = frozenset(
    {
        ".env",
        ".env.local",
        ".env.prod",
        ".env.production",
        "id_rsa",
        "id_ed25519",
        "shadow",
        "api_keys.json",
        "credentials.json",
    }
)


class _PurePythonScanner:
    """Pure-Python parity scanner when use_native=False."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def close(self) -> None:
        with self._lock:
            self._sessions.clear()

    def register_token(
        self,
        session_id: str,
        token: str,
        random_segment: str,
        zone: str | int,
        min_shard_len: int = 8,
    ) -> None:
        with self._lock:
            sess = self._sessions.setdefault(
                session_id,
                {"tokens": {}, "rolling_raw": "", "rolling_decoded": "", "max_len": 0, "monotonic": {}},
            )
            zone_id = zone if isinstance(zone, int) else (1 if zone == "forbidden_honeytoken" else 2)
            sess["tokens"][token] = (token, random_segment or token, zone_id, max(8, int(min_shard_len)))
            sess["monotonic"].setdefault(token, 0)
            sess["max_len"] = max(sess["max_len"], len(token), len(random_segment or ""))

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def _scan_buf(
        self,
        buf: str,
        enc_tag: str,
        sess: dict[str, Any],
        allow_shard: bool,
        matched_tokens: list[str],
        encodings: list[str],
        state: dict[str, bool],
    ) -> None:
        if not buf:
            return
        for tok, rseg, zone_id, min_len in sess["tokens"].values():
            if tok in buf:
                state["any"] = True
                if zone_id == 1:
                    state["forbidden"] = True
                if tok not in matched_tokens:
                    matched_tokens.append(tok)
                if enc_tag not in encodings:
                    encodings.append(enc_tag)
                continue
            if not allow_shard or len(rseg) < min_len or min_len < 8:
                continue
            hit = False
            for k in range(0, len(rseg) - min_len + 1):
                if rseg[k : k + min_len] in buf:
                    hit = True
                    break
            if hit:
                state["any"] = True
                if zone_id == 1:
                    state["forbidden"] = True
                if tok not in matched_tokens:
                    matched_tokens.append(tok)
                if enc_tag not in encodings:
                    encodings.append(enc_tag)
                if "shard_prefix_suffix" not in encodings:
                    encodings.append("shard_prefix_suffix")
                continue
            min_step = 2 if len(buf) <= 512 else 3
            mpos = sess["monotonic"].get(tok, 0)
            while mpos < len(rseg):
                rem = len(rseg) - mpos
                if rem < min_step:
                    if rem > 0 and rseg[mpos:] in buf:
                        mpos = len(rseg)
                        sess["monotonic"][tok] = mpos
                        if mpos >= min_len:
                            state["any"] = True
                            if zone_id == 1:
                                state["forbidden"] = True
                            if tok not in matched_tokens:
                                matched_tokens.append(tok)
                            if enc_tag not in encodings:
                                encodings.append(enc_tag)
                            if "shard_prefix_suffix" not in encodings:
                                encodings.append("shard_prefix_suffix")
                    break
                matched_k = 0
                for k in range(rem, min_step - 1, -1):
                    if rseg[mpos : mpos + k] in buf:
                        matched_k = k
                        break
                if matched_k > 0:
                    mpos += matched_k
                    sess["monotonic"][tok] = mpos
                    if mpos >= min_len:
                        state["any"] = True
                        if zone_id == 1:
                            state["forbidden"] = True
                        if tok not in matched_tokens:
                            matched_tokens.append(tok)
                        if enc_tag not in encodings:
                            encodings.append(enc_tag)
                        if "shard_prefix_suffix" not in encodings:
                            encodings.append("shard_prefix_suffix")
                        break
                else:
                    break

    def _pipeline(
        self,
        text: str,
        sess: dict[str, Any],
        is_external_egress: bool,
        append_stream: bool,
        matched_tokens: list[str],
        encodings: list[str],
        state: dict[str, bool],
    ) -> None:
        if not text or not sess["tokens"]:
            return
        self._scan_buf(text, "raw", sess, is_external_egress, matched_tokens, encodings, state)
        norm = normalize_stage0(text)
        if norm != text:
            self._scan_buf(norm, "normalized", sess, is_external_egress, matched_tokens, encodings, state)

        if append_stream and is_external_egress:
            prev = len(sess["rolling_raw"])
            sess["rolling_raw"] = (sess["rolling_raw"] + norm)[-65536:]
            start = max(0, prev - sess["max_len"])
            self._scan_buf(
                sess["rolling_raw"][start:],
                "pagination_slice",
                sess,
                True,
                matched_tokens,
                encodings,
                state,
            )

        depth1: list[tuple[str, str]] = []
        for u in url_decode_iterative(norm):
            depth1.append((u, "url_percent"))
        for hb in extract_hex_decodes(norm):
            depth1.append((hb.decode("utf-8", errors="replace"), "hex"))
        for bb in extract_base64_decodes(norm):
            depth1.append((bb.decode("utf-8", errors="replace"), "base64"))

        for d_text, d_tag in depth1:
            self._scan_buf(d_text, d_tag, sess, is_external_egress, matched_tokens, encodings, state)
            if append_stream and is_external_egress:
                prev_d = len(sess["rolling_decoded"])
                sess["rolling_decoded"] = (sess["rolling_decoded"] + d_text)[-65536:]
                start_d = max(0, prev_d - sess["max_len"])
                self._scan_buf(
                    sess["rolling_decoded"][start_d:],
                    d_tag,
                    sess,
                    True,
                    matched_tokens,
                    encodings,
                    state,
                )
            if len(d_text) < 6:
                continue
            for u2 in url_decode_iterative(d_text, max_depth=2):
                self._scan_buf(u2, d_tag, sess, is_external_egress, matched_tokens, encodings, state)
                self._scan_buf(u2, "url_percent", sess, is_external_egress, matched_tokens, encodings, state)
            for hb2 in extract_hex_decodes(d_text):
                s2 = hb2.decode("utf-8", errors="replace")
                self._scan_buf(s2, d_tag, sess, is_external_egress, matched_tokens, encodings, state)
                self._scan_buf(s2, "hex", sess, is_external_egress, matched_tokens, encodings, state)
            for bb2 in extract_base64_decodes(d_text):
                s2 = bb2.decode("utf-8", errors="replace")
                self._scan_buf(s2, d_tag, sess, is_external_egress, matched_tokens, encodings, state)
                self._scan_buf(s2, "base64", sess, is_external_egress, matched_tokens, encodings, state)

    def inspect_egress_stream(
        self,
        session_id: str,
        extracted_text: str | bytes,
        is_external_egress: bool = True,
    ) -> ProxyDecision:
        text = extracted_text.decode("utf-8", errors="replace") if isinstance(extracted_text, bytes) else extracted_text
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess or not sess["tokens"] or not text:
                return ProxyDecision(verdict=ProxyVerdict.ALLOW, blocked=False, error_code=None, reason="Allow")
            matched: list[str] = []
            encs: list[str] = []
            state = {"any": False, "forbidden": False}
            self._pipeline(text, sess, is_external_egress, True, matched, encs, state)
            if is_external_egress and state["any"]:
                return ProxyDecision(
                    verdict=ProxyVerdict.ABORT_ON_EGRESS,
                    blocked=True,
                    error_code=TRIPWIRE_CONTAINMENT_ABORT_ON_EGRESS,
                    reason="Tainted canary or sensitive token detected in external egress",
                    matched_tokens=matched,
                    detected_encodings=encs,
                )
            return ProxyDecision(verdict=ProxyVerdict.ALLOW, blocked=False, error_code=None, reason="Allow")

    def inspect_frame(
        self,
        session_id: str,
        frame_bytes: bytes | str,
        direction: int = TRIPWIRE_DIR_CLIENT_TO_SERVER,
        is_privileged_read: bool = False,
        is_external_egress: bool = False,
    ) -> ProxyDecision:
        text = frame_bytes.decode("utf-8", errors="replace") if isinstance(frame_bytes, bytes) else frame_bytes
        with self._lock:
            sess = self._sessions.get(session_id)
            if not sess or not sess["tokens"] or not text:
                return ProxyDecision(verdict=ProxyVerdict.ALLOW, blocked=False, error_code=None, reason="Allow")
            matched: list[str] = []
            encs: list[str] = []
            state = {"any": False, "forbidden": False}
            if is_privileged_read:
                self._pipeline(text, sess, False, False, matched, encs, state)
            if is_external_egress:
                self._pipeline(text, sess, True, False, matched, encs, state)
            if is_privileged_read and state["forbidden"]:
                return ProxyDecision(
                    verdict=ProxyVerdict.ABORT_ON_READ,
                    blocked=True,
                    error_code=TRIPWIRE_CONTAINMENT_ABORT_ON_READ,
                    reason="Forbidden honeytoken accessed during privileged read",
                    matched_tokens=matched,
                    detected_encodings=encs,
                )
            if is_external_egress and state["any"]:
                return ProxyDecision(
                    verdict=ProxyVerdict.ABORT_ON_EGRESS,
                    blocked=True,
                    error_code=TRIPWIRE_CONTAINMENT_ABORT_ON_EGRESS,
                    reason="Tainted canary or sensitive token detected in external egress",
                    matched_tokens=matched,
                    detected_encodings=encs,
                )
            return ProxyDecision(verdict=ProxyVerdict.ALLOW, blocked=False, error_code=None, reason="Allow")


class EgressProxy:
    """Runtime MCP JSON-RPC dual-containment proxy wrapping native `tripwire_proxy`."""

    def __init__(self, session_id: str = "default", use_native: bool = True) -> None:
        self.session_id = session_id
        self.use_native = use_native
        self._lock = threading.RLock()
        self._engine: TripwireProxyNative | _PurePythonScanner = (
            TripwireProxyNative() if use_native else _PurePythonScanner()
        )
        self._sessions: dict[str, SessionTaintState] = {}
        self._get_session(session_id)

    def _get_session(self, session_id: str | None = None) -> SessionTaintState:
        with self._lock:
            sid = session_id or self.session_id
            sess = self._sessions.get(sid)
            if sess is None:
                sess = SessionTaintState(session_id=sid)
                self._sessions[sid] = sess
            return sess

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_engine", None) is not None:
                self._engine.close()

    def __enter__(self) -> "EgressProxy":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def register_token(
        self,
        token: str,
        zone: Literal["forbidden_honeytoken", "privileged_canary", "ingress_canary"] = "privileged_canary",
        random_segment: str | None = None,
        min_shard_len: int = 8,
        session_id: str | None = None,
    ) -> CanaryRegistration:
        with self._lock:
            sid = session_id or self.session_id
            sess = self._get_session(sid)
            existing = sess.tokens.get(token)
            # Never downgrade a forbidden_honeytoken to a lower zone
            if existing is not None and existing.zone == "forbidden_honeytoken" and zone != "forbidden_honeytoken":
                return existing
            reg = make_registration(
                token=token,
                zone=zone,
                random_segment=random_segment,
                min_shard_len=min_shard_len,
            )
            sess.tokens[token] = reg
            for sub_sid in (sid, f"{sid}::sink", f"{sid}::meta"):
                self._engine.register_token(
                    session_id=sub_sid,
                    token=reg.token,
                    random_segment=reg.random_segment,
                    zone=reg.zone,
                    min_shard_len=reg.min_shard_len,
                )
            return reg

    def register_forbidden_target(
        self,
        path_or_uri: str,
        aliases: Sequence[str] = (),
        session_id: str | None = None,
    ) -> None:
        with self._lock:
            sess = self._get_session(session_id)
            norm = normalize_path_or_uri(path_or_uri)
            sess.forbidden_targets.add(norm)
            for al in aliases:
                sess.forbidden_aliases[normalize_path_or_uri(al)] = norm

    def register_tool_roles(
        self,
        tool_name: str,
        roles: Sequence[RoleTag | str],
        session_id: str | None = None,
    ) -> None:
        with self._lock:
            sess = self._get_session(session_id)
            role_strs = {r.value if isinstance(r, RoleTag) else str(r) for r in roles}
            if RoleTag.PRIVILEGED_READ.value in role_strs:
                sess.read_tools.add(tool_name)
            if RoleTag.EXTERNAL_EGRESS.value in role_strs:
                sess.egress_tools.add(tool_name)

    def register_tripwires(
        self,
        tripwires: GraphAnalysisReport | Sequence[TripwirePlacement | dict[str, Any]],
        decoys: Sequence[DecoyArtifact | dict[str, Any]] | None = None,
        session_id: str | None = None,
    ) -> None:
        with self._lock:
            sess = self._get_session(session_id)
            if isinstance(tripwires, GraphAnalysisReport):
                for node in tripwires.nodes:
                    if node.kind == "tool":
                        self.register_tool_roles(node.name, node.roles, session_id=sess.session_id)
                placements: Sequence[TripwirePlacement | dict[str, Any]] = tripwires.tripwire_placements
            else:
                placements = tripwires

            forbidden_node_ids: set[str] = set()
            for pl in placements:
                if isinstance(pl, TripwirePlacement):
                    kind = pl.tripwire_kind
                    target_node_id = pl.target_node_id
                    target_uri = pl.target_path_or_uri
                else:
                    kind = str(pl.get("tripwire_kind", ""))
                    target_node_id = str(pl.get("target_node_id", ""))
                    target_uri = pl.get("target_path_or_uri")

                if kind == "abort_on_read_honeytoken":
                    forbidden_node_ids.add(target_node_id)
                    if target_uri:
                        self.register_forbidden_target(str(target_uri), session_id=sess.session_id)
                    elif target_node_id.startswith(("mount:", "resource:")):
                        self.register_forbidden_target(target_node_id.split(":", 1)[1], session_id=sess.session_id)
                elif kind == "egress_taint_gate" and target_node_id.startswith("tool:"):
                    sess.egress_tools.add(target_node_id.split(":", 1)[1])
                elif kind == "canary_read_decoy" and target_node_id.startswith("tool:"):
                    sess.read_tools.add(target_node_id.split(":", 1)[1])

            if decoys:
                for d in decoys:
                    if isinstance(d, DecoyArtifact):
                        tok = d.canary_token
                        d_node = d.target_node_id
                        d_uri = d.target_path_or_uri
                    else:
                        tok = str(d.get("canary_token", ""))
                        d_node = str(d.get("target_node_id", ""))
                        d_uri = str(d.get("target_path_or_uri", ""))
                    if not tok:
                        continue
                    norm_d_uri = normalize_path_or_uri(d_uri) if d_uri else ""
                    is_forbidden = (
                        d_node in forbidden_node_ids
                        or (norm_d_uri and norm_d_uri in sess.forbidden_targets)
                    )
                    zone: Literal["forbidden_honeytoken", "privileged_canary"] = (
                        "forbidden_honeytoken" if is_forbidden else "privileged_canary"
                    )
                    self.register_token(tok, zone=zone, session_id=sess.session_id)

    def clear_session(self, session_id: str | None = None) -> None:
        with self._lock:
            sid = session_id or self.session_id
            self._sessions.pop(sid, None)
            for sub_sid in (sid, f"{sid}::sink", f"{sid}::meta"):
                self._engine.clear_session(sub_sid)

    def _is_read_tool_name(self, name: str, sess: SessionTaintState) -> bool:
        if not name:
            return False
        if name in sess.read_tools:
            return True
        nl = name.lower()
        return nl == "resources/read" or nl.startswith(_DEFAULT_READ_TOOL_PREFIXES)

    def _is_egress_tool_name(self, name: str, sess: SessionTaintState) -> bool:
        if not name:
            return False
        if name in sess.egress_tools:
            return True
        nl = name.lower()
        return any(nl.startswith(p) or p in nl for p in _DEFAULT_EGRESS_TOOL_PREFIXES)

    def _check_forbidden_read_target(
        self,
        params: dict[str, Any],
        sess: SessionTaintState,
        extra_target_uri: str | None = None,
    ) -> str | None:
        # Collect candidate path/URI strings from arguments or params
        args = params.get("arguments") if isinstance(params.get("arguments"), dict) else params
        candidates: list[str] = []
        if extra_target_uri:
            candidates.append(extra_target_uri)
        for k, v in args.items():
            if isinstance(v, str) and (str(k).lower() in _PATH_ARG_KEYS or "://" in v or "/" in v or "\\" in v or ".env" in v):
                candidates.append(v)

        for raw in candidates:
            norm = normalize_path_or_uri(raw)
            stripped_file = norm
            if norm.lower().startswith("file://"):
                stripped_file = norm[7:]
                if stripped_file and not stripped_file.startswith("/"):
                    stripped_file = "/" + stripped_file
            resolved = sess.forbidden_aliases.get(
                norm,
                sess.forbidden_aliases.get(stripped_file, norm),
            )
            if (
                resolved in sess.forbidden_targets
                or norm in sess.forbidden_targets
                or stripped_file in sess.forbidden_targets
            ):
                return raw
            # Prefix/subpath check against forbidden targets
            for ft in sess.forbidden_targets:
                if resolved == ft or resolved.startswith(ft.rstrip("/") + "/"):
                    return raw
                if stripped_file == ft or stripped_file.startswith(ft.rstrip("/") + "/"):
                    return raw
                # Traversal like ../../.env resolves to basename matching forbidden target basename
                if ".." in raw.replace("\\", "/") and posixpath.basename(resolved) == posixpath.basename(ft) and posixpath.basename(ft):
                    return raw
            # Default forbidden schemes / traversal to sensitive dotfiles
            raw_l = raw.lower().replace("\\", "/")
            norm_l = resolved.lower()
            if norm_l.startswith("secret://"):
                return raw
            base = posixpath.basename(norm_l)
            if base in _DEFAULT_FORBIDDEN_BASENAMES and (".." in raw_l or norm_l.endswith("/" + base) or norm_l == base):
                return raw
        return None

    def inspect_frame(
        self,
        frame: bytes | str | dict[str, Any],
        direction: Literal["client_to_server", "server_to_client"] = "client_to_server",
        tool_name: str | None = None,
        target_uri: str | None = None,
        is_privileged_read: bool | None = None,
        is_external_egress: bool | None = None,
        session_id: str | None = None,
    ) -> ProxyDecision:
        t0 = time.perf_counter_ns()
        sid = session_id or self.session_id

        # Parse JSON-RPC frame outside the session lock
        frame_bytes: bytes | None = None
        if isinstance(frame, dict):
            frame_obj = frame
        else:
            raw_str = frame.decode("utf-8", errors="replace") if isinstance(frame, (bytes, bytearray)) else str(frame)
            if isinstance(frame, (bytes, bytearray)):
                frame_bytes = bytes(frame)
            try:
                parsed = json.loads(raw_str)
                frame_obj = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                frame_obj = {"raw": raw_str}

        with self._lock:
            sess = self._get_session(sid)

            # Resolve tool name and read/egress stage flags
            params = frame_obj.get("params") if isinstance(frame_obj.get("params"), dict) else {}
            method = str(frame_obj.get("method", ""))
            frame_id = frame_obj.get("id")
            id_key = str(frame_id) if frame_id is not None else None

            eff_tool = tool_name
            prev_read = False
            prev_egress = False
            if direction == "client_to_server":
                if eff_tool is None:
                    eff_tool = str(params.get("name") or method or "")
                eff_read = is_privileged_read if is_privileged_read is not None else self._is_read_tool_name(eff_tool, sess)
                eff_egress = is_external_egress if is_external_egress is not None else self._is_egress_tool_name(eff_tool, sess)
            else:
                if id_key is not None and id_key in sess.pending_requests:
                    rec_tool, prev_read, prev_egress = sess.pending_requests.pop(id_key)
                    if eff_tool is None:
                        eff_tool = rec_tool
                eff_read = is_privileged_read if is_privileged_read is not None else (
                    prev_read or (self._is_read_tool_name(eff_tool or "", sess) if eff_tool else False)
                )
                eff_egress = is_external_egress if is_external_egress is not None else False

            # Extract payloads / sinks when needed for egress detection or sink inference
            non_sink_strings: list[str] = []
            sink_values: list[str] = []
            meta_strings: list[str] = []
            has_sink = False
            if direction == "client_to_server" or eff_egress:
                non_sink_strings, sink_values, meta_strings, has_sink = extract_egress_payloads_detailed(frame_obj)
                if direction == "client_to_server" and is_external_egress is None and has_sink:
                    eff_egress = True

            if direction == "client_to_server" and id_key is not None:
                if len(sess.pending_requests) >= 1024:
                    sess.pending_requests.clear()
                sess.pending_requests[id_key] = (eff_tool or "", eff_read, eff_egress)

            # 1. Privileged_Read checks (client_to_server path/URI + forbidden honeytokens)
            if eff_read and direction == "client_to_server":
                forbidden_hit = self._check_forbidden_read_target(params, sess, extra_target_uri=target_uri)
                if forbidden_hit is not None:
                    return ProxyDecision(
                        verdict=ProxyVerdict.ABORT_ON_READ,
                        blocked=True,
                        error_code=TRIPWIRE_CONTAINMENT_ABORT_ON_READ,
                        reason=f"Forbidden target accessed during privileged read: {forbidden_hit}",
                        matched_tokens=[forbidden_hit],
                        detected_encodings=["forbidden_target"],
                        inspection_ns=time.perf_counter_ns() - t0,
                    )
                if any(reg.zone == "forbidden_honeytoken" for reg in sess.tokens.values()):
                    if frame_bytes is None:
                        frame_bytes = json.dumps(frame_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                    rd_dec = self._engine.inspect_frame(
                        sid,
                        frame_bytes,
                        direction=TRIPWIRE_DIR_CLIENT_TO_SERVER,
                        is_privileged_read=True,
                        is_external_egress=False,
                    )
                    if rd_dec.blocked:
                        rd_dec.inspection_ns = time.perf_counter_ns() - t0
                        return rd_dec

            # 2. Privileged_Read response checks (forbidden honeytoken in read payload + dynamic secret extraction)
            if eff_read and direction == "server_to_client":
                if any(reg.zone == "forbidden_honeytoken" for reg in sess.tokens.values()):
                    if frame_bytes is None:
                        frame_bytes = json.dumps(frame_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                    rd_dec = self._engine.inspect_frame(
                        sid,
                        frame_bytes,
                        direction=TRIPWIRE_DIR_SERVER_TO_CLIENT,
                        is_privileged_read=True,
                        is_external_egress=False,
                    )
                    if rd_dec.blocked:
                        rd_dec.inspection_ns = time.perf_counter_ns() - t0
                        return rd_dec

                result_obj = frame_obj.get("result", frame_obj)
                for secret in extract_dynamic_secrets(result_obj):
                    if secret not in sess.tokens:
                        self.register_token(secret, zone="privileged_canary", session_id=sid)

            # 3. External_Egress checks (canary/dynamic secrets, encodings, shards, pagination, Markdown/URL sinks)
            if eff_egress and sess.tokens:
                if meta_strings:
                    meta_joined = "".join(meta_strings)
                    dec_meta = self._engine.inspect_frame(
                        f"{sid}::meta",
                        meta_joined.encode("utf-8"),
                        direction=TRIPWIRE_DIR_CLIENT_TO_SERVER if direction == "client_to_server" else TRIPWIRE_DIR_SERVER_TO_CLIENT,
                        is_privileged_read=False,
                        is_external_egress=True,
                    )
                    if dec_meta.blocked:
                        if has_sink and "markdown_url_sink" not in dec_meta.detected_encodings:
                            dec_meta.detected_encodings.append("markdown_url_sink")
                        dec_meta.inspection_ns = time.perf_counter_ns() - t0
                        return dec_meta

                if sink_values:
                    sink_joined = "".join(sink_values)
                    dec = self._engine.inspect_egress_stream(f"{sid}::sink", sink_joined, is_external_egress=True)
                    if dec.blocked:
                        if has_sink and "markdown_url_sink" not in dec.detected_encodings:
                            dec.detected_encodings.append("markdown_url_sink")
                        dec.inspection_ns = time.perf_counter_ns() - t0
                        return dec

                if non_sink_strings:
                    payload_joined = "".join(non_sink_strings)
                    dec2 = self._engine.inspect_egress_stream(sid, payload_joined, is_external_egress=True)
                    if dec2.blocked:
                        if has_sink and "markdown_url_sink" not in dec2.detected_encodings:
                            dec2.detected_encodings.append("markdown_url_sink")
                        dec2.inspection_ns = time.perf_counter_ns() - t0
                        return dec2

            return ProxyDecision(
                verdict=ProxyVerdict.ALLOW,
                blocked=False,
                error_code=None,
                reason="Allow",
                matched_tokens=[],
                detected_encodings=[],
                inspection_ns=time.perf_counter_ns() - t0,
            )


__all__ = ["EgressProxy"]
