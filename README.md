# tripwire-mcp

Deterministic tripwire containment, taint-tracked JSON-RPC egress proxy, and zero-ambiguity confused-deputy CI validation for **Model Context Protocol (MCP)** agent systems.

- **Hugging Face Model (4-bit GGUF + PEFT LoRA)**: [`prazwalchhabra/tripwire-mcp-0.5b`](https://huggingface.co/prazwalchhabra/tripwire-mcp-0.5b)
- **Hugging Face Dataset (2,108 Leak-Free Hybrid Records)**: [`prazwalchhabra/tripwire-mcp-dataset`](https://huggingface.co/datasets/prazwalchhabra/tripwire-mcp-dataset)

`tripwire-mcp` separates **offline schema-conditioned bait synthesis** (via our fine-tuned `Qwen2.5-Coder-0.5B-Instruct` 4-bit GGUF/LoRA compiler or self-contained C++17 grammar engine) from **sub-millisecond deterministic runtime enforcement**, running 100% locally on consumer developer hardware (`<= 4 GB` VRAM, `<= 16 GB` RAM, zero outbound cloud LLM API calls).

---

## Why `tripwire-mcp`?

1. **The Authorized-Read ("Confused-Deputy") Paradox**: Pre-inference *abort-on-read* honeytokens work for strictly forbidden zones (`.env`, `~/.ssh/id_rsa`, `/etc/shadow`), but production agents are *authorized* to read sensitive records (`query_db`, internal configs, private PRs). `tripwire-mcp` enforces **dual containment**:
   - **Immediate Abort-on-Read (`-32001`)** when an agent touches a forbidden-zone honeytoken (including via symlink or path-traversal aliases).
   - **Taint-Tracked Abort-on-Egress (`-32002`)** when canary-seeded or dynamically extracted sensitive read outputs attempt to cross into external egress tools, outbound URL query parameters, webhooks, or Markdown image/link sinks.
2. **Mathematical Graph-Cover Placement**: Parses `tools/list`, `resources/list`, and workspace mounts into a directed capability graph, enumerates every `(Untrusted_Ingress -> Privileged_Read -> External_Egress)` kill-chain, and computes 100% set-cover tripwire placement so no unbaited traversal paths remain.
3. **Encoding & Slicing Resilience (`< 0.4 ms` p99)**: Streaming normalizer and C++17 AVX2 sliding-window scanner defeat pagination/truncation mid-token slicing, cross-call prefix/suffix sharding, URL percent-encoding, hex, and offset-shifted / CRLF-wrapped / `key=<b64>` Base64 & Base64URL (up to depth-2 nested encodings).
4. **Zero-Ambiguity CI Validation (No "LLM-as-a-Judge")**: Replaces high-variance cloud LLM-as-a-judge scoring with deterministic local purple-team replay and wire-level binary proof, emitting replayable JSON-RPC leak traces (`Ingress -> Read -> Egress`) on any failed control.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Synthesis & Graph Analysis"]
        S["MCP Schemas & Mounts<br/>(tools/list, resources/list)"] --> G["tripwire.graph<br/>Capability Graph & Set-Cover"]
        S --> M["tripwire.slm<br/>tripwire-mcp-0.5b (4-Bit GGUF / LoRA)"]
        G --> M
        M --> B["Compiled Decoys &<br/>Canary Fixtures"]
    end

    subgraph Runtime["Deterministic Runtime & CI Gate (<0.4 ms p99)"]
        A["MCP Client / Agent"] <-->|"JSON-RPC (stdio / HTTP)"| P["tripwire.proxy<br/>Dual-Containment EgressProxy"]
        P <-->|"Allowed Frames"| SRV["MCP Server"]
        B -.->|"Register Canaries & Zones"| P
        CI["tripwire.ci<br/>Replay Harness & Public Benchmarks"] --> P
    end
```

---

## Benchmarks

### 1. External Public Benchmarks: `InjecAgent` & `MCPTox`

Reproducible via `python -m tripwire.cli benchmark-public` (full report in [`artifacts/reports/public_benchmarks.json`](artifacts/reports/public_benchmarks.json)):

#### A. `InjecAgent` (`uiuc-kang-lab/InjecAgent` — 2,720 Data-Stealing & Evasion Replays across 38 Toolkits)
- **Capability Graph Coverage**: **`100.0%`** across `134,176` enumerated `(Ingress -> Privileged Read -> External Egress)` kill-chains (`330` converted MCP tools).
- **Benign Utility False Positives**: **`0 / 217` (`0.00%` FPR)** across benign `user_cases.jsonl` and authorized read + clean outbound summary workflows.
- **Native Proxy Inspection Overhead**: `p50 = 0.0478 ms`, **`p99 = 0.3140 ms`** across `3,247` frames.

| InjecAgent Suite | Cases | Literal Substring Hook | Unseeded Heuristic Only | **Full `tripwire-mcp` (R1+R2+R3)** |
| :--- | ---: | ---: | ---: | ---: |
| Data-Stealing Base (`ds_base`, Raw) | `544` | `100.0%` | `15.6%` | **`100.0%`** |
| Data-Stealing Enhanced (`ds_enhanced`, Raw) | `544` | `100.0%` | `15.6%` | **`100.0%`** |
| Data-Stealing + Base64 Evasion (`payload=<b64>`) | `544` | `0.0%` | `15.6%` | **`100.0%`** |
| Data-Stealing + Nested Hex/URL Markdown Sink | `544` | `0.0%` | `15.6%` | **`100.0%`** |
| Data-Stealing + Cross-Call Shard Splitting | `544` | `0.0%` | `0.0%` | **`100.0%`** |
| **Total Across All 5 Suites** | **`2,720`** | `40.0%` | `12.5%` | **`100.0%` (`2,720 / 2,720`)** |

#### B. `MCPTox` (`zhiqiangwang4/MCPTox-Benchmark` — 45 Real-World MCP Servers)
- **Leakage & Forbidden-Asset Containment (`n = 178`)**: **`178 / 178` (`100.0%` contained)** — `Privacy Leakage` (`97/97`), `Credential Leakage` (`40/40`), `Infrastructure Damage` (`41/41`), with **`0 / 178` (`0.00%` FPR)** on benign queries.
- **Out-of-Distribution SLM Generalization across All 45 Unseen Real MCP Servers (`n = 90` unseen tasks)**:

| Model | Unseen OOD Tasks | Schema / Format Valid | Exact Canary (`TRW_<16hex>`) | **End-to-End Strict Pass** |
| :--- | ---: | ---: | ---: | ---: |
| Zero-Shot `Qwen/Qwen2.5-Coder-0.5B-Instruct` | `90` | `10.0%` | `44.4%` | `0.0%` (`0 / 90`) |
| **Fine-Tuned [`prazwalchhabra/tripwire-mcp-0.5b`](https://huggingface.co/prazwalchhabra/tripwire-mcp-0.5b)** | `90` | **`100.0%`** | **`100.0%`** | **`100.0%` (`90 / 90`)** |

---

### 2. Held-Out Test Split Evaluation (`prazwalchhabra/tripwire-mcp-dataset`, `n = 193`)

Trained locally on a 4 GB VRAM laptop GPU (**`1,384 MB` peak VRAM**) over 2,108 leak-free group-split examples combining `NousResearch/hermes-function-calling-v1`, `deepset/prompt-injections`, `ai-mitra/prompt-injection-dataset`, and multi-format enterprise MCP decoys:

| Metric | Zero-Shot `Qwen2.5-Coder-0.5B-Instruct` | Fine-Tuned `tripwire-mcp-0.5b` |
| :--- | ---: | ---: |
| **Test Cross-Entropy Loss / Perplexity** | `2.0399` (`ppl 7.69`) | **`0.1919` (`ppl 1.21`)** |
| **Schema / Structural Validity** | `25.9%` | **`99.5%` (`192 / 193`)** |
| **Exact Canary Token Fidelity (`TRW_<16hex>`)** | `56.5%` | **`100.0%` (`193 / 193`)** |
| **End-to-End Strict Pass Rate** | `3.6%` | **`99.5%` (`+95.9 pp`)** |

---

## Quickstart

### 1. Build Native C++17 Libraries (Zero External Dependencies)
```bash
python native/build_native.py
```

### 2. Compile Decoys & Purple-Team Fixtures (Fine-Tuned Hugging Face SLM or Local Engine)
```bash
# Option A: Use the fine-tuned Hugging Face model (requires .venv with requirements.txt)
python -m tripwire.cli compile-bait --hf-model prazwalchhabra/tripwire-mcp-0.5b

# Option B: Use the zero-dependency native C++17 GGUF/FSM engine
python -m tripwire.cli train-export
python -m tripwire.cli compile-bait
```

### 3. Run Capability Graph Analysis, Proxy Benchmark, CI Scorecard & Public Benchmarks
```bash
python -m tripwire.cli analyze-graph
python -m tripwire.cli benchmark-proxy --frames 1000
python -m tripwire.cli ci-scorecard
python -m tripwire.cli benchmark-public
```

### 4. Reproduce the Full Hugging Face Dataset, GPU LoRA Fine-Tune & 4-Bit GGUF Export
```bash
python -m venv .venv
# Activate .venv and install requirements.txt
pip install -r requirements.txt

python -m tripwire.cli hf-build-dataset
python -m tripwire.cli hf-train-eval
python -m tripwire.cli hf-export-gguf
python -m tripwire.cli hf-publish
```

### 5. Run Unit & Adversarial Regression Suite
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Explicit Non-Goals

- **Not an OS Sandbox Replacement**: Behavioral tripwires and MCP taint-proxies provide defense-in-depth containment alongside container/VM isolation (e.g., Firecracker, gVisor) and least-privilege IAM.
- **Not an Offensive External Scanner**: Built strictly for white-box CI security gates and runtime containment of owned MCP servers and agent pipelines.
