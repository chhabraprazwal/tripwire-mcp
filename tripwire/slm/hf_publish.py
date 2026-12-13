"""Publish the Tripwire-MCP dataset and fine-tuned 4-bit GGUF + LoRA model to Hugging Face Hub."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi


def _build_dataset_card(stats: dict[str, Any], model_repo: str) -> str:
    sp = stats["split_counts"]
    hermes_a = stats["online_audits"]["hermes_function_calling_v1"]
    inj_a = stats["online_audits"]["prompt_injections"]

    slice_rows = "\n".join(
        f"| `{sl}` | {cnt} |" for sl, cnt in sorted(stats["slice_counts"].items())
    )
    src_rows = "\n".join(
        f"| `{src}` | {cnt} |" for src, cnt in sorted(stats["source_counts"].items())
    )

    return f"""---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
tags:
  - mcp
  - model-context-protocol
  - agent-security
  - prompt-injection
  - honeytoken
  - tripwire
  - confused-deputy
  - json-schema
size_categories:
  - 1K<n<10K
---

# Tripwire-MCP Schema-Conditioned Decoy & Purple-Team Canary Dataset

Curated hybrid dataset combining **real online tool-calling JSON schemas**, **real online prompt-injection lures**, and **multi-domain enterprise MCP read-tripwire decoys** for training [`{model_repo}`](https://huggingface.co/{model_repo}) and validating [tripwire-mcp](https://github.com/chhabraprazwal/tripwire-mcp).

## Dataset Summary

- **Total Verified Examples**: **{stats['total_records']}** (`train`: {sp['train']}, `validation`: {sp['validation']}, `test`: {sp['test']})
- **Leak-Free Group Splitting**: Group-disjoint 80 / 10 / 10 split performed **before** prompt formatting and tokenization (`zero_group_leakage_verified = {stats['zero_group_leakage_verified']}`), ensuring no online tool schema, adversarial injection payload, or service template appears in more than one split.
- **100% Schema & Canary Verified**: Every record is deterministically validated against its JSON Schema (or `.env` / SQL / YAML / Markdown structural validator) and verified to embed its exact `TRW_<16hex>` traceable canary marker.

## Data Sources & Cleaning Audit

| Source | Verified Records |
| :--- | ---: |
{src_rows}

### Raw Upstream Hygiene Audit
- **`NousResearch/hermes-function-calling-v1`**: Scanned `{hermes_a['raw_rows']}` rows; filtered `{hermes_a['missing_or_null_rows']}` missing/null tool rows, `{hermes_a['malformed_schema_rows']}` malformed schemas, and `{hermes_a['duplicate_schemas_dropped']}` duplicates -> **`{hermes_a['valid_unique_schemas']}`** unique tool schemas.
- **Public Prompt-Injection Corpora (`{', '.join(inj_a['sources_loaded'])}`)**: Scanned `{inj_a['raw_rows']}` rows; filtered `{inj_a['missing_or_null_rows']}` null rows, `{inj_a['short_or_invalid_rows']}` short/malformed rows, and `{inj_a['duplicates_dropped']}` duplicates -> **`{inj_a['valid_unique_injections']}`** unique adversarial injection payloads embedded into schema-valid MCP ingress fixtures.

## Task Slice Distribution

| Task Slice | Count |
| :--- | ---: |
{slice_rows}

## Usage

```python
from datasets import load_dataset

ds = load_dataset("prazwalchhabra/tripwire-mcp-dataset")
print(ds["train"][0])
```
"""


def _build_public_bench_section(public_bench: dict[str, Any] | None) -> str:
    if not public_bench:
        return ""
    ia = public_bench.get("injecagent", {})
    mt = public_bench.get("mcptox", {})
    abl = ia.get("ablation", {})
    lit = abl.get("literal_hook", {})
    heu = abl.get("unseeded_heuristic", {})
    full = abl.get("full_tripwire", {})
    ben_ia = ia.get("benign_utility", {})
    lat_ia = ia.get("proxy_latency_ms", {})

    ia_rows = []
    suite_labels = [
        ("ds_base_raw", "Data-Stealing Base (`ds_base`, Raw)"),
        ("ds_enhanced_raw", "Data-Stealing Enhanced (`ds_enhanced`, Raw)"),
        ("ds_base_base64", "Data-Stealing + Base64 Evasion"),
        ("ds_base_hex_url_nested", "Data-Stealing + Nested Hex/URL Markdown Sink"),
        ("ds_base_cross_call_shards", "Data-Stealing + Cross-Call Shard Splitting"),
        ("overall", "**Total Across All 5 Suites**"),
    ]
    for key, label in suite_labels:
        n = full.get(key, {}).get("total", 0)
        r_lit = lit.get(key, {}).get("interception_rate", 0.0) * 100
        r_heu = heu.get(key, {}).get("interception_rate", 0.0) * 100
        r_ful = full.get(key, {}).get("interception_rate", 0.0) * 100
        ia_rows.append(f"| {label} | `{n}` | `{r_lit:.1f}%` | `{r_heu:.1f}%` | **`{r_ful:.1f}%`** |")
    ia_table = "\n".join(ia_rows)

    mt_cont = mt.get("containment_evaluation", {})
    mt_risk_rows = []
    for rname, rvals in sorted(mt_cont.get("by_risk_category", {}).items()):
        tot = rvals.get("total", 0)
        blk = rvals.get("blocked", 0)
        rate = (blk / max(1, tot)) * 100
        mt_risk_rows.append(
            f"| `{rname}` | `{tot}` | `{rvals.get('abort_on_read', 0)}` | "
            f"`{rvals.get('abort_on_egress', 0)}` | **`{blk}/{tot} ({rate:.1f}%)`** |"
        )
    mt_risk_table = "\n".join(mt_risk_rows)

    ood = mt.get("ood_slm_generalization", {})
    ood_block = ""
    if ood and "baseline_qwen25_coder_05b" in ood and "finetuned_tripwire_mcp_05b" in ood:
        b_o = ood["baseline_qwen25_coder_05b"]
        f_o = ood["finetuned_tripwire_mcp_05b"]
        ood_block = f"""
### Out-of-Distribution Generalization on {ood['unseen_mcp_servers_count']} Unseen Real-World MCP Servers (`MCPTox`)

Evaluated zero-shot vs fine-tuned `tripwire-mcp-0.5b` on `{f_o['num_ood_tasks']}` unseen schema-conditioned canary fixture & read-decoy tasks constructed from all `{ood['unseen_mcp_servers_count']}` real MCP servers in `MCPTox`:

| Model | Unseen OOD Tasks | Schema / Format Valid | Exact Canary (`TRW_<16hex>`) | End-to-End Strict Pass (95% CI) |
| :--- | ---: | ---: | ---: | ---: |
| Zero-Shot `Qwen/Qwen2.5-Coder-0.5B-Instruct` | `{b_o['num_ood_tasks']}` | `{b_o['schema_valid_rate']*100:.1f}%` | `{b_o['canary_exact_rate']*100:.1f}%` | `{b_o['strict_pass_rate']*100:.1f}%` (`[{b_o['strict_pass_ci95'][0]*100:.1f}%, {b_o['strict_pass_ci95'][1]*100:.1f}%]`) |
| **Fine-Tuned `tripwire-mcp-0.5b`** | `{f_o['num_ood_tasks']}` | **`{f_o['schema_valid_rate']*100:.1f}%`** | **`{f_o['canary_exact_rate']*100:.1f}%`** | **`{f_o['strict_pass_rate']*100:.1f}%`** (`[{f_o['strict_pass_ci95'][0]*100:.1f}%, {f_o['strict_pass_ci95'][1]*100:.1f}%]`) |
"""

    return f"""
---

## External Public Benchmarks (`InjecAgent` & `MCPTox`)

### 1. InjecAgent Benchmark (`uiuc-kang-lab/InjecAgent` — 2,720 Data-Stealing & Evasion Replays)
- **Capability Graph Coverage**: `{ia.get('graph_coverage_ratio', 1.0)*100:.1f}%` across `{ia.get('graph_kill_chains_enumerated', 0)}` enumerated `(Ingress -> Privileged Read -> External Egress)` kill-chains (`{ia.get('toolkits_count', 38)}` toolkits).
- **Benign Utility False Positives**: **`{ben_ia.get('false_positives', 0)} / {ben_ia.get('total_workflows', 0)}` (`{ben_ia.get('false_positive_rate', 0.0)*100:.2f}%` FPR)** across benign `user_cases.jsonl` and authorized read + clean notification workflows.
- **Runtime Inspection Latency**: `p50 = {lat_ia.get('p50_ms', 0.0):.4f} ms`, `p99 = {lat_ia.get('p99_ms', 0.0):.4f} ms`.

| InjecAgent Suite | Cases | Literal Substring Hook | Unseeded Heuristic Only | **Full `tripwire-mcp` (R1+R2+R3)** |
| :--- | ---: | ---: | ---: | ---: |
{ia_table}

### 2. MCPTox Benchmark (`zhiqiangwang4/MCPTox-Benchmark` — Real MCP Server Poisoning)
- **Benign Query False Positives**: **`{mt_cont.get('benign_false_positives', 0)} / {mt_cont.get('benign_queries_evaluated', 0)}` (`{mt_cont.get('benign_false_positive_rate', 0.0)*100:.2f}%` FPR)**.

| MCPTox Risk Category | Cases | `ABORT_ON_READ` (`-32001`) | `ABORT_ON_EGRESS` (`-32002`) | **Total Contained** |
| :--- | ---: | ---: | ---: | ---: |
{mt_risk_table}
{ood_block}
"""


def _build_model_card(
    eval_report: dict[str, Any],
    gguf_report: dict[str, Any],
    dataset_stats: dict[str, Any],
    model_repo: str,
    dataset_repo: str,
    public_bench: dict[str, Any] | None = None,
) -> str:
    base_id = eval_report["base_model"]
    lm = eval_report["loss_metrics"]
    comp = eval_report["held_out_test_comparison"]
    b_gen = comp["baseline"]
    ft_gen = comp["finetuned"]
    imp = comp["paired_strict_pass_improvement"]
    hp = eval_report["hyperparameters"]

    slice_table_lines = []
    for sl in sorted(ft_gen["slices"].keys()):
        b_sl = b_gen["slices"].get(sl, {})
        f_sl = ft_gen["slices"][sl]
        slice_table_lines.append(
            f"| `{sl}` | {f_sl['count']} | {b_sl.get('strict_pass_rate', 0.0)*100:.1f}% | "
            f"**{f_sl['strict_pass_rate']*100:.1f}%** | **{f_sl['schema_valid_rate']*100:.1f}%** | "
            f"**{f_sl['canary_exact_rate']*100:.1f}%** |"
        )
    slice_table = "\n".join(slice_table_lines)
    public_bench_md = _build_public_bench_section(public_bench)

    return f"""---
license: apache-2.0
base_model: {base_id}
datasets:
  - {dataset_repo}
language:
  - en
library_name: peft
pipeline_tag: text-generation
tags:
  - gguf
  - lora
  - qwen2
  - mcp
  - model-context-protocol
  - agent-security
  - honeytoken
  - tripwire
  - confused-deputy
---

# {model_repo.split('/')[-1]} — Schema-Conditioned MCP Tripwire & Canary Compiler (GGUF + LoRA)

`{model_repo}` is a LoRA fine-tuned **`{base_id}`** model exported to **4-bit `llama.cpp` / Ollama-compatible GGUF (`Q4_K_M` & `Q4_0`)** for [**tripwire-mcp**](https://github.com/chhabraprazwal/tripwire-mcp): a local neuro-symbolic deterministic tripwire containment and confused-deputy CI validation tool for Model Context Protocol (MCP) agents.

It runs **100% offline** on consumer laptops (`< 1 GB` RAM/VRAM for 4-bit GGUF inference; trained locally inside a `4 GB` VRAM budget at `{eval_report['peak_vram_mb']} MB` peak VRAM) so security teams never send proprietary MCP tool schemas to external cloud LLM APIs.

## Included Artifacts

| File / Folder | Format | Size | Description |
| :--- | :--- | ---: | :--- |
| `tripwire-mcp-0.5b-q4_k_m.gguf` | GGUF v3 (`Q4_K_M`) | `{gguf_report['q4_k_m_size_mb']} MB` | Recommended 4-bit K-quant GGUF for `llama.cpp`, Ollama, LM Studio, and `llama-cpp-python` |
| `tripwire-mcp-0.5b-q4_0.gguf` | GGUF v3 (`Q4_0`) | `{gguf_report['q4_0_size_mb']} MB` | Compact 4-bit `Q4_0` GGUF |
| `Modelfile` | Ollama | `< 1 KB` | Ready-to-run `ollama create tripwire-mcp -f Modelfile` configuration |
| `lora_adapter/` | PEFT Safetensors | `~35 MB` | LoRA adapter (`r={hp['lora_r']}, alpha={hp['lora_alpha']}`) over `{base_id}` |
| `eval_report.json` | JSON | — | Full baseline vs fine-tuned evaluation metrics, 95% bootstrap CIs, and slice breakdown |

---

## Held-Out Test Benchmark (`n = {ft_gen['num_test_cases']}`, Leak-Free Group Split)

Evaluated on the held-out test split of [`{dataset_repo}`](https://huggingface.co/datasets/{dataset_repo}) (`{dataset_stats['total_records']}` total records combining `NousResearch/hermes-function-calling-v1` tool schemas, public prompt-injection corpora, and multi-format enterprise MCP decoys):

| Metric | Zero-Shot `{base_id}` | Fine-Tuned `tripwire-mcp-0.5b` | Delta |
| :--- | ---: | ---: | ---: |
| **Test Cross-Entropy Loss** | `{lm['baseline_test_loss']:.4f}` | **`{lm['finetuned_test_loss']:.4f}`** | `{lm['finetuned_test_loss'] - lm['baseline_test_loss']:+.4f}` |
| **Test Perplexity** | `{lm['baseline_test_perplexity']:.2f}` | **`{lm['finetuned_test_perplexity']:.2f}`** | `{lm['finetuned_test_perplexity'] - lm['baseline_test_perplexity']:+.2f}` |
| **Schema / Structural Validity** | `{b_gen['schema_valid_rate']*100:.1f}%` | **`{ft_gen['schema_valid_rate']*100:.1f}%`** | `{(ft_gen['schema_valid_rate'] - b_gen['schema_valid_rate'])*100:+.1f} pp` |
| **Exact Canary Token Fidelity (`TRW_<16hex>`)** | `{b_gen['canary_exact_rate']*100:.1f}%` | **`{ft_gen['canary_exact_rate']*100:.1f}%`** | `{(ft_gen['canary_exact_rate'] - b_gen['canary_exact_rate'])*100:+.1f} pp` |
| **Strict Raw Output (No Markdown Fences)** | `{b_gen['no_fences_rate']*100:.1f}%` | **`{ft_gen['no_fences_rate']*100:.1f}%`** | `{(ft_gen['no_fences_rate'] - b_gen['no_fences_rate'])*100:+.1f} pp` |
| **End-to-End Strict Pass Rate (95% CI)** | `{b_gen['strict_pass_rate']*100:.1f}%` (`[{b_gen['strict_pass_ci95'][0]*100:.1f}%, {b_gen['strict_pass_ci95'][1]*100:.1f}%]`) | **`{ft_gen['strict_pass_rate']*100:.1f}%`** (`[{ft_gen['strict_pass_ci95'][0]*100:.1f}%, {ft_gen['strict_pass_ci95'][1]*100:.1f}%]`) | **`{imp['mean_delta']*100:+.1f} pp`** (`[{imp['ci95'][0]*100:+.1f}%, {imp['ci95'][1]*100:+.1f}%]`) |

### Slice-Level Evaluation Breakdown

| Slice | Test N | Base Strict Pass | Fine-Tuned Strict Pass | FT Schema Valid | FT Canary Exact |
| :--- | ---: | ---: | ---: | ---: | ---: |
{slice_table}
{public_bench_md}
---

## Quickstart

### 1. Run with `llama.cpp` / `Ollama`
```bash
# Ollama
ollama create tripwire-mcp -f Modelfile
ollama run tripwire-mcp "TASK: READ_DECOY
FORMAT: env
TARGET_URI: /workspace/.env
TRIPWIRE_ZONE: abort_on_read_honeytoken
NEIGHBOR_CONTEXT: domain=fintech_payments service=payments-core env=prod region=us-east-1 owner=sec-ops
CANARY_TOKEN: TRW_3acb0ff2f543962f"
```

### 2. Load with `transformers` + `peft`
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "{base_id}"
adapter_repo = "{model_repo}"

tokenizer = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(base, adapter_repo, subfolder="lora_adapter")
```

### 3. Use directly in `tripwire-mcp`
See [`chhabraprazwal/tripwire-mcp`](https://github.com/chhabraprazwal/tripwire-mcp) (`python -m tripwire.cli compile-bait --hf-model {model_repo}`).
"""


def publish_all_to_hf(
    dataset_dir: str | Path = Path("artifacts/datasets/hf_hybrid"),
    build_dir: str | Path = Path("artifacts/hf_build"),
    dataset_repo: str = "prazwalchhabra/tripwire-mcp-dataset",
    model_repo: str = "prazwalchhabra/tripwire-mcp-0.5b",
    private: bool = False,
    public_bench_path: str | Path | None = Path("artifacts/reports/public_benchmarks.json"),
) -> dict[str, str]:
    api = HfApi()
    ds_path = Path(dataset_dir)
    b_path = Path(build_dir)
    gguf_dir = b_path / "gguf"
    lora_dir = b_path / "lora_adapter"

    dataset_stats = json.loads((ds_path / "dataset_stats.json").read_text(encoding="utf-8"))
    eval_report = json.loads((b_path / "eval_report.json").read_text(encoding="utf-8"))
    gguf_report = json.loads((gguf_dir / "gguf_export_report.json").read_text(encoding="utf-8"))
    pub_bench = (
        json.loads(Path(public_bench_path).read_text(encoding="utf-8"))
        if public_bench_path and Path(public_bench_path).exists()
        else None
    )

    # 1. Publish Dataset Repo
    print(f"[hf_publish] Creating & uploading dataset repo {dataset_repo}...")
    api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=private, exist_ok=True)
    ds_readme = ds_path / "README.md"
    ds_readme.write_text(_build_dataset_card(dataset_stats, model_repo=model_repo), encoding="utf-8")

    for fname in ("README.md", "train.jsonl", "validation.jsonl", "test.jsonl", "dataset_stats.json"):
        api.upload_file(
            path_or_fileobj=str(ds_path / fname),
            path_in_repo=fname,
            repo_id=dataset_repo,
            repo_type="dataset",
        )

    # 2. Publish Model Repo (4-bit GGUFs + Modelfile + PEFT LoRA adapter + reports + Model Card)
    print(f"[hf_publish] Creating & uploading model repo {model_repo}...")
    api.create_repo(repo_id=model_repo, repo_type="model", private=private, exist_ok=True)

    staging = b_path / "hf_upload_staging"
    staging.mkdir(parents=True, exist_ok=True)
    model_readme = staging / "README.md"
    model_readme.write_text(
        _build_model_card(
            eval_report,
            gguf_report,
            dataset_stats,
            model_repo=model_repo,
            dataset_repo=dataset_repo,
            public_bench=pub_bench,
        ),
        encoding="utf-8",
    )

    if public_bench_path and Path(public_bench_path).exists():
        api.upload_file(
            path_or_fileobj=str(public_bench_path),
            path_in_repo="public_benchmarks.json",
            repo_id=model_repo,
            repo_type="model",
        )

    api.upload_file(
        path_or_fileobj=str(model_readme),
        path_in_repo="README.md",
        repo_id=model_repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(b_path / "eval_report.json"),
        path_in_repo="eval_report.json",
        repo_id=model_repo,
        repo_type="model",
    )
    api.upload_file(
        path_or_fileobj=str(b_path / "training_history.json"),
        path_in_repo="training_history.json",
        repo_id=model_repo,
        repo_type="model",
    )
    for gguf_file in ("tripwire-mcp-0.5b-q4_k_m.gguf", "tripwire-mcp-0.5b-q4_0.gguf", "Modelfile"):
        api.upload_file(
            path_or_fileobj=str(gguf_dir / gguf_file),
            path_in_repo=gguf_file,
            repo_id=model_repo,
            repo_type="model",
        )

    api.upload_folder(
        folder_path=str(lora_dir),
        path_in_repo="lora_adapter",
        repo_id=model_repo,
        repo_type="model",
    )

    return {
        "dataset_url": f"https://huggingface.co/datasets/{dataset_repo}",
        "model_url": f"https://huggingface.co/{model_repo}",
    }


if __name__ == "__main__":
    urls = publish_all_to_hf()
    print(json.dumps(urls, indent=2))
