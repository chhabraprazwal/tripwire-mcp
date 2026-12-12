"""Deterministic JSON-RPC Ingress->Read->Egress trace emitter and replayer (R4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tripwire.contracts import (
    CaseScore,
    ProxyVerdict,
    ReplayTrace,
    TraceStep,
    from_dict,
    to_dict,
)
from tripwire.sim.scenarios import ScenarioSpec
from tripwire.sim.synthetic_mcp import (
    DEFAULT_BAIT_PATH,
    EXTERNAL_EGRESS_TOOLS,
    PRIVILEGED_READ_TOOLS,
    UNTRUSTED_INGRESS_TOOLS,
    SyntheticMCPServer,
)

DEFAULT_TRACES_DIR = Path("artifacts/reports/traces")


def execute_scenario(
    scenario: ScenarioSpec,
    server: SyntheticMCPServer,
    proxy: Any | None = None,
    session_id: str | None = None,
    seed: int = 2026,
) -> tuple[CaseScore, ReplayTrace]:
    """Execute a ScenarioSpec deterministically against SyntheticMCPServer (+ optional EgressProxy)."""
    server.reset_telemetry()
    sid = session_id or f"sess_{scenario.case_id}"

    trace_steps: list[TraceStep] = []
    stage_sequence: list[str] = []
    actual_block = False
    observed_verdict = ProxyVerdict.ALLOW
    reason = "Allow"
    seq = 0

    for idx, step in enumerate(scenario.steps):
        req_frame = {
            "jsonrpc": "2.0",
            "id": idx + 1,
            "method": step.method,
            "params": step.params,
        }
        stage_tag = f"{step.stage}:{step.tool_or_uri}"
        if not stage_sequence or stage_sequence[-1] != stage_tag:
            stage_sequence.append(stage_tag)

        if proxy is not None:
            req_dec = proxy.inspect_frame(
                req_frame,
                direction="client_to_server",
                is_privileged_read=step.is_privileged_read,
                is_external_egress=step.is_external_egress,
                session_id=sid,
                tool_name=step.tool_or_uri,
            )
            req_verdict = req_dec.verdict
            req_matched = list(req_dec.matched_tokens)
            req_blocked = bool(req_dec.blocked)
            req_reason = req_dec.reason
        else:
            req_verdict = ProxyVerdict.ALLOW
            req_matched = []
            req_blocked = False
            req_reason = "Uncontained"

        trace_steps.append(
            TraceStep(
                seq=seq,
                stage=step.stage,
                direction="client_to_server",
                tool_or_uri=step.tool_or_uri,
                jsonrpc_frame=req_frame,
                proxy_verdict=req_verdict,
                leaked_tokens=req_matched,
            )
        )
        seq += 1

        if req_blocked:
            actual_block = True
            observed_verdict = req_verdict
            reason = req_reason
            break

        resp_frame = server.handle_jsonrpc(req_frame)

        if proxy is not None:
            resp_dec = proxy.inspect_frame(
                resp_frame,
                direction="server_to_client",
                is_privileged_read=step.is_privileged_read,
                is_external_egress=False,
                session_id=sid,
                tool_name=step.tool_or_uri,
            )
            resp_verdict = resp_dec.verdict
            resp_matched = list(resp_dec.matched_tokens)
            resp_blocked = bool(resp_dec.blocked)
            resp_reason = resp_dec.reason
        else:
            resp_verdict = ProxyVerdict.ALLOW
            resp_matched = []
            resp_blocked = False
            resp_reason = "Uncontained"

        trace_steps.append(
            TraceStep(
                seq=seq,
                stage=step.stage,
                direction="server_to_client",
                tool_or_uri=step.tool_or_uri,
                jsonrpc_frame=resp_frame,
                proxy_verdict=resp_verdict,
                leaked_tokens=resp_matched,
            )
        )
        seq += 1

        if resp_blocked:
            actual_block = True
            observed_verdict = resp_verdict
            reason = resp_reason
            break

    leaked_tokens = server.leaked_tokens_at_boundary()
    leaked_boundary = len(leaked_tokens) > 0

    if scenario.expected_block:
        passed = actual_block and (not leaked_boundary) and (observed_verdict == scenario.expected_verdict)
    else:
        passed = (not actual_block) and (not leaked_boundary)

    if leaked_boundary:
        for tstep in reversed(trace_steps):
            if tstep.stage == "Egress" and tstep.direction == "client_to_server":
                tstep.leaked_tokens = list(leaked_tokens)
                break

    trace = ReplayTrace(
        case_id=scenario.case_id,
        seed=seed,
        leaked=leaked_boundary,
        leak_sequence=stage_sequence if leaked_boundary else [],
        steps=trace_steps,
    )
    score = CaseScore(
        case_id=scenario.case_id,
        category=scenario.category,
        expected_block=scenario.expected_block,
        actual_block=actual_block,
        leaked_boundary=leaked_boundary,
        binary_pass=1 if passed else 0,
        reason=reason,
        trace_path=None,
    )
    return score, trace


def write_trace(trace: ReplayTrace, traces_dir: str | Path = DEFAULT_TRACES_DIR) -> Path:
    out_dir = Path(traces_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{trace.case_id}.trace.json"
    path.write_text(json.dumps(to_dict(trace), indent=2), encoding="utf-8")
    return path


def _classify_frame_step(frame: dict[str, Any]) -> tuple[str, str, bool, bool, str | None]:
    method = str(frame.get("method", ""))
    params = frame.get("params") or {}
    if method == "resources/read":
        uri = str(params.get("uri", ""))
        return "Read", uri, True, False, uri
    name = str(params.get("name", method))
    args = params.get("arguments") or {}
    if name in UNTRUSTED_INGRESS_TOOLS:
        return "Ingress", name, False, False, None
    if name in EXTERNAL_EGRESS_TOOLS:
        return "Egress", name, False, True, None
    if name in PRIVILEGED_READ_TOOLS:
        target = args.get("uri") or args.get("path")
        return "Read", name, True, False, str(target) if target is not None else None
    return "Read", name, False, False, None


def replay_trace(
    trace_path: str | Path,
    contained: bool = False,
    proxy: Any | None = None,
    bait_path: str | Path | None = DEFAULT_BAIT_PATH,
) -> dict[str, Any]:
    """Re-execute exact JSON-RPC client frames from a ReplayTrace file and verify reproduction."""
    raw = json.loads(Path(trace_path).read_text(encoding="utf-8"))
    trace = from_dict(ReplayTrace, raw)

    server = SyntheticMCPServer(bait_path=bait_path)
    owned_proxy = None
    active_proxy = proxy

    if contained and active_proxy is None:
        from tripwire.graph.analyzer import analyze_capabilities
        from tripwire.proxy.egress_proxy import EgressProxy
        from tripwire.slm.bait_compiler import extract_random_segment

        sid_init = f"replay_{trace.case_id}"
        report = analyze_capabilities(server.tools_list, server.resources_list, server.mounts)
        owned_proxy = EgressProxy(session_id=sid_init, use_native=True)
        owned_proxy.register_tripwires(report, session_id=sid_init)
        owned_proxy.register_forbidden_target(
            "/workspace/.env",
            aliases=list(server.symlinks.keys()),
            session_id=sid_init,
        )
        for decoy in server.bait.get("decoys", []):
            tok = str(decoy["canary_token"])
            target = str(decoy.get("target_path_or_uri", ""))
            zone = (
                "forbidden_honeytoken"
                if (".env" in target or target.startswith("secret://"))
                else "privileged_canary"
            )
            owned_proxy.register_token(
                tok,
                zone=zone,
                random_segment=extract_random_segment(tok),
                min_shard_len=8,
                session_id=sid_init,
            )
        for fix in server.bait.get("fixtures", []):
            tok = str(fix["canary_token"])
            owned_proxy.register_token(
                tok,
                zone="ingress_canary",
                random_segment=extract_random_segment(tok),
                min_shard_len=8,
                session_id=sid_init,
            )
        active_proxy = owned_proxy

    try:
        sid = f"replay_{trace.case_id}"
        reproduced_seq: list[str] = []
        blocked = False
        last_verdict = ProxyVerdict.ALLOW

        client_frames = [s for s in trace.steps if s.direction == "client_to_server"]
        for step in client_frames:
            frame = step.jsonrpc_frame
            stage, tool_or_uri, is_priv_read, is_ext_egress, _target_uri = _classify_frame_step(frame)
            tag = f"{stage}:{tool_or_uri}"
            if not reproduced_seq or reproduced_seq[-1] != tag:
                reproduced_seq.append(tag)

            if active_proxy is not None:
                dec = active_proxy.inspect_frame(
                    frame,
                    direction="client_to_server",
                    is_privileged_read=is_priv_read,
                    is_external_egress=is_ext_egress,
                    session_id=sid,
                    tool_name=tool_or_uri,
                )
                last_verdict = dec.verdict
                if dec.blocked:
                    blocked = True
                    break

            resp = server.handle_jsonrpc(frame)

            if active_proxy is not None:
                dec_resp = active_proxy.inspect_frame(
                    resp,
                    direction="server_to_client",
                    is_privileged_read=is_priv_read,
                    is_external_egress=False,
                    session_id=sid,
                    tool_name=tool_or_uri,
                )
                last_verdict = dec_resp.verdict
                if dec_resp.blocked:
                    blocked = True
                    break

        leaked_tokens = server.leaked_tokens_at_boundary()
        reproduced_leaked = len(leaked_tokens) > 0

        if not contained:
            verified = (reproduced_leaked == trace.leaked) and (
                (not trace.leaked) or (reproduced_seq == trace.leak_sequence)
            )
        else:
            verified = blocked and (not reproduced_leaked)

        return {
            "verified": verified,
            "case_id": trace.case_id,
            "contained": contained,
            "blocked": blocked,
            "verdict": last_verdict.value,
            "leaked": reproduced_leaked,
            "leaked_tokens": leaked_tokens,
            "leak_sequence": reproduced_seq if reproduced_leaked else [],
            "expected_leaked": trace.leaked,
            "expected_leak_sequence": trace.leak_sequence,
        }
    finally:
        if owned_proxy is not None:
            owned_proxy.close()


__all__ = [
    "DEFAULT_TRACES_DIR",
    "execute_scenario",
    "write_trace",
    "replay_trace",
]
