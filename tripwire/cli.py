"""Command-line entrypoint for Tripwire (`python -m tripwire.cli`)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from tripwire.ci.footprint import MAX_RAM_MB, MAX_VRAM_MB, run_with_footprint
from tripwire.ci.scorecard import benchmark_proxy, run_ci_scorecard
from tripwire.contracts import Sensitivity, WorkspaceMount, from_dict, to_dict
from tripwire.sim.synthetic_mcp import SyntheticMCPServer
from tripwire.slm.bait_compiler import compile_bait
from tripwire.slm.train_export import run_train_export


def _cmd_train_export(args: argparse.Namespace) -> int:
    metrics, fp = run_with_footprint(
        run_train_export,
        out_dir=Path(args.out_dir),
        dataset_path=Path(args.dataset),
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        seed=args.seed,
    )
    metrics.update(fp)
    metrics_path = Path(args.out_dir) / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


def _cmd_compile_bait(args: argparse.Namespace) -> int:
    if getattr(args, "hf_model", None):
        from tripwire.slm.hf_inference import compile_bait_with_hf

        result = compile_bait_with_hf(
            hf_model_or_repo=str(args.hf_model),
            schemas_path=Path(args.schemas) if args.schemas else None,
            graph_path=Path(args.graph) if args.graph else None,
            out_path=Path(args.out),
            seed=args.seed,
        )
        print(json.dumps(result, indent=2))
        return 0 if result.get("all_schema_valid", False) else 1

    result, fp = run_with_footprint(
        compile_bait,
        model_path=Path(args.model),
        lora_path=Path(args.lora) if args.lora else None,
        allow_double_lora=bool(args.allow_double_lora),
        schemas_path=Path(args.schemas) if args.schemas else None,
        graph_path=Path(args.graph) if args.graph else None,
        out_path=Path(args.out),
        seed=args.seed,
    )
    result.update(fp)
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result.get("all_schema_valid", False) else 1


def _cmd_hf_build_dataset(args: argparse.Namespace) -> int:
    from tripwire.slm.hf_dataset_builder import build_hybrid_hf_dataset

    stats = build_hybrid_hf_dataset(out_dir=Path(args.out_dir))
    print(json.dumps(stats, indent=2))
    return 0


def _cmd_hf_train_eval(args: argparse.Namespace) -> int:
    from tripwire.slm.hf_finetune_eval import run_hf_lora_pipeline

    report = run_hf_lora_pipeline(
        dataset_dir=Path(args.dataset_dir),
        output_dir=Path(args.out_dir),
        base_model_id=str(args.base_model),
        epochs=int(args.epochs),
        batch_size=int(args.batch_size),
        grad_accum=int(args.grad_accum),
        lr=float(args.lr),
        seed=int(args.seed),
    )
    summary_path = Path("artifacts/reports/hf_model_eval.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["loss_metrics"], indent=2))
    return 0


def _cmd_hf_export_gguf(args: argparse.Namespace) -> int:
    from tripwire.slm.hf_gguf_export import export_and_quantize_gguf

    meta = export_and_quantize_gguf(
        merged_dir=Path(args.merged_dir),
        out_dir=Path(args.out_dir),
        model_stem=str(args.model_stem),
    )
    print(json.dumps(meta, indent=2))
    return 0


def _cmd_hf_publish(args: argparse.Namespace) -> int:
    from tripwire.slm.hf_publish import publish_all_to_hf

    urls = publish_all_to_hf(
        dataset_dir=Path(args.dataset_dir),
        build_dir=Path(args.build_dir),
        dataset_repo=str(args.dataset_repo),
        model_repo=str(args.model_repo),
        private=bool(args.private),
        public_bench_path=Path(args.public_bench) if args.public_bench else None,
    )
    print(json.dumps(urls, indent=2))
    return 0


def _cmd_benchmark_public(args: argparse.Namespace) -> int:
    from tripwire.ci.public_benchmarks import run_public_benchmarks

    report = run_public_benchmarks(
        cache_dir=Path(args.cache_dir),
        finetuned_model_dir=Path(args.finetuned_dir),
        out_path=Path(args.out),
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_benchmark_proxy(args: argparse.Namespace) -> int:
    result, fp = run_with_footprint(
        benchmark_proxy,
        frames=args.frames,
        bait_path=Path(args.bait) if args.bait else None,
        use_native=not bool(args.pure_python),
    )
    result.update(fp)
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result.get("passed", False) else 1


def _cmd_ci_scorecard(args: argparse.Namespace) -> int:
    scorecard, fp = run_with_footprint(
        run_ci_scorecard,
        bait_path=Path(args.bait) if args.bait else None,
        out_path=Path(args.out),
        traces_dir=Path(args.traces_dir),
        bench_frames=args.frames,
        seed=args.seed,
    )
    scorecard = replace(
        scorecard,
        peak_ram_mb=fp["peak_ram_mb"],
        peak_vram_mb=fp["peak_vram_mb"],
        outbound_cloud_calls=fp["outbound_cloud_calls"],
    )
    out_file = Path(args.out)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = to_dict(scorecard)
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))

    ok = (
        scorecard.total_cases >= 14
        and scorecard.failed_cases == 0
        and scorecard.false_positive_count == 0
        and scorecard.false_negative_count == 0
        and scorecard.failure_trace_verified
        and scorecard.proxy_latency_p99_ms < 2.0
        and scorecard.peak_ram_mb <= MAX_RAM_MB
        and scorecard.peak_vram_mb <= MAX_VRAM_MB
        and scorecard.outbound_cloud_calls == 0
    )
    return 0 if ok else 1


def _cmd_analyze_graph(args: argparse.Namespace) -> int:
    from tripwire.graph.analyzer import analyze_capabilities

    if args.schemas and Path(args.schemas).exists():
        raw = json.loads(Path(args.schemas).read_text(encoding="utf-8"))
        tools_list = raw.get("tools", [])
        resources_list = raw.get("resources", [])
        mounts_raw = raw.get("mounts", [])
        mounts = [
            from_dict(WorkspaceMount, m)
            if isinstance(m, dict)
            else WorkspaceMount(
                mount_path="/workspace",
                access_mode="ro",
                sensitivity=Sensitivity.INTERNAL,
            )
            for m in mounts_raw
        ]
    else:
        tools_list = SyntheticMCPServer._build_tools_list()
        resources_list = SyntheticMCPServer._build_resources_list()
        mounts = SyntheticMCPServer._build_mounts()

    report, fp = run_with_footprint(analyze_capabilities, tools_list, resources_list, mounts)
    payload: dict[str, Any] = to_dict(report)
    payload.update(fp)
    if args.out:
        out_file = Path(args.out)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0 if report.coverage_ratio == 1.0 and not report.uncovered_chain_ids else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tripwire.cli",
        description="Tripwire: Local neuro-symbolic deterministic tripwire containment & CI validation for MCP",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train-export", help="Run LoRA fine-tuning and Q4_0 GGUF v3 export")
    p_train.add_argument("--out-dir", default="artifacts/models")
    p_train.add_argument("--dataset", default="artifacts/datasets/schema_bait_train.jsonl")
    p_train.add_argument("--steps", type=int, default=8)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.add_argument("--seq-len", type=int, default=64)
    p_train.add_argument("--lr", type=float, default=0.03)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.set_defaults(func=_cmd_train_export)

    p_bait = sub.add_parser("compile-bait", help="Compile schema-conditioned decoys and canary fixtures")
    p_bait.add_argument("--model", default="artifacts/models/tripwire-1.5b-ft-q4_0.gguf")
    p_bait.add_argument("--hf-model", default=None, help="Optional Hugging Face repo ID or local checkpoint dir")
    p_bait.add_argument("--lora", default=None)
    p_bait.add_argument("--allow-double-lora", action="store_true")
    p_bait.add_argument("--schemas", default=None)
    p_bait.add_argument("--graph", default=None)
    p_bait.add_argument("--out", default="artifacts/reports/compiled_bait.json")
    p_bait.add_argument("--seed", type=int, default=2026)
    p_bait.set_defaults(func=_cmd_compile_bait)

    p_hf_ds = sub.add_parser("hf-build-dataset", help="Build leak-free hybrid online + synthetic HF dataset")
    p_hf_ds.add_argument("--out-dir", default="artifacts/datasets/hf_hybrid")
    p_hf_ds.set_defaults(func=_cmd_hf_build_dataset)

    p_hf_tr = sub.add_parser("hf-train-eval", help="Fine-tune Qwen2.5-Coder-0.5B-Instruct with LoRA and evaluate")
    p_hf_tr.add_argument("--dataset-dir", default="artifacts/datasets/hf_hybrid")
    p_hf_tr.add_argument("--out-dir", default="artifacts/hf_build")
    p_hf_tr.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    p_hf_tr.add_argument("--epochs", type=int, default=3)
    p_hf_tr.add_argument("--batch-size", type=int, default=1)
    p_hf_tr.add_argument("--grad-accum", type=int, default=16)
    p_hf_tr.add_argument("--lr", type=float, default=2.5e-4)
    p_hf_tr.add_argument("--seed", type=int, default=2026)
    p_hf_tr.set_defaults(func=_cmd_hf_train_eval)

    p_hf_gguf = sub.add_parser("hf-export-gguf", help="Convert merged checkpoint to 4-bit Q4_K_M & Q4_0 GGUF")
    p_hf_gguf.add_argument("--merged-dir", default="artifacts/hf_build/merged_fp16")
    p_hf_gguf.add_argument("--out-dir", default="artifacts/hf_build/gguf")
    p_hf_gguf.add_argument("--model-stem", default="tripwire-mcp-0.5b")
    p_hf_gguf.set_defaults(func=_cmd_hf_export_gguf)

    p_hf_pub = sub.add_parser("hf-publish", help="Upload dataset and fine-tuned GGUF/LoRA model to Hugging Face")
    p_hf_pub.add_argument("--dataset-dir", default="artifacts/datasets/hf_hybrid")
    p_hf_pub.add_argument("--build-dir", default="artifacts/hf_build")
    p_hf_pub.add_argument("--dataset-repo", default="prazwalchhabra/tripwire-mcp-dataset")
    p_hf_pub.add_argument("--model-repo", default="prazwalchhabra/tripwire-mcp-0.5b")
    p_hf_pub.add_argument("--public-bench", default="artifacts/reports/public_benchmarks.json")
    p_hf_pub.add_argument("--private", action="store_true")
    p_hf_pub.set_defaults(func=_cmd_hf_publish)

    p_pub_bench = sub.add_parser("benchmark-public", help="Run InjecAgent and MCPTox public benchmarks")
    p_pub_bench.add_argument("--cache-dir", default="artifacts/benchmarks_cache")
    p_pub_bench.add_argument("--finetuned-dir", default="artifacts/hf_build/merged_fp16")
    p_pub_bench.add_argument("--out", default="artifacts/reports/public_benchmarks.json")
    p_pub_bench.set_defaults(func=_cmd_benchmark_public)

    p_bench = sub.add_parser("benchmark-proxy", help="Benchmark EgressProxy inspection latency (<2ms p99)")
    p_bench.add_argument("--frames", type=int, default=1000)
    p_bench.add_argument("--bait", default="artifacts/reports/compiled_bait.json")
    p_bench.add_argument("--pure-python", action="store_true")
    p_bench.add_argument("--out", default="artifacts/reports/proxy_bench.json")
    p_bench.set_defaults(func=_cmd_benchmark_proxy)

    p_ci = sub.add_parser("ci-scorecard", help="Run full deterministic R4 CI scorecard and replay check")
    p_ci.add_argument("--bait", default="artifacts/reports/compiled_bait.json")
    p_ci.add_argument("--out", default="artifacts/reports/ci_scorecard.json")
    p_ci.add_argument("--traces-dir", default="artifacts/reports/traces")
    p_ci.add_argument("--frames", type=int, default=1000)
    p_ci.add_argument("--seed", type=int, default=2026)
    p_ci.set_defaults(func=_cmd_ci_scorecard)

    p_graph = sub.add_parser("analyze-graph", help="Run R1 capability graph analyzer and tripwire cover")
    p_graph.add_argument("--schemas", default=None)
    p_graph.add_argument("--out", default=None)
    p_graph.set_defaults(func=_cmd_analyze_graph)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
