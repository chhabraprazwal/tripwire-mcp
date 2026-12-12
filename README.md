# tripwire-mcp

Deterministic tripwire containment, taint-tracked JSON-RPC egress proxy, and zero-ambiguity confused-deputy CI validation for **Model Context Protocol (MCP)** agent systems.

`tripwire-mcp` separates **offline schema-conditioned bait synthesis** (via a local 1.54B 4-bit GGUF SLM + LoRA pipeline) from **sub-millisecond deterministic runtime enforcement**, running 100% locally on developer hardware (`<= 4 GB` VRAM, `<= 16 GB` RAM, zero outbound cloud LLM API calls).

---

## Why `tripwire-mcp`?

1. **The Authorized-Read ("Confused-Deputy") Paradox**: Pre-inference *abort-on-read* honeytokens work for strictly forbidden zones (`.env`, `/root/.kube`, raw secret vaults), but production agents are *authorized* to read sensitive records (`query_db`, internal configs, private PRs). `tripwire-mcp` enforces **dual containment**:
   - **Immediate Abort-on-Read (`-32001`)** when an agent touches a forbidden-zone honeytoken (including via symlink or path-traversal aliases).
   - **Taint-Tracked Abort-on-Egress (`-32002`)** when canary-seeded or dynamically extracted sensitive read outputs attempt to cross into external egress tools, outbound URL query parameters, webhooks, or Markdown image/link sinks.
2. **Mathematical Graph-Cover Placement**: Parses `tools/list`, `resources/list`, and workspace mounts into a directed capability graph, enumerates every `(Untrusted_Ingress -> Privileged_Read -> External_Egress)` kill-chain, and computes 100% set-cover tripwire placement so no unbaited traversal paths remain.
3. **Encoding & Slicing Resilience (`< 2 ms` p99)**: Streaming normalizer and C++17 native sliding-window scanner defeat pagination/truncation mid-token slicing, cross-call prefix/suffix sharding, URL percent-encoding, hex, and offset-shifted / CRLF-wrapped Base64 & Base64URL (up to depth-2 nested encodings).
4. **Zero-Ambiguity CI Validation (No "LLM-as-a-Judge")**: Replaces high-variance cloud LLM-as-a-judge scoring with deterministic local purple-team replay and wire-level binary proof, emitting replayable JSON-RPC leak traces (`Ingress -> Read -> Egress`) on any failed control.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Synthesis & Graph Analysis"]
        S["MCP Schemas & Mounts<br/>(tools/list, resources/list)"] --> G["tripwire.graph<br/>Capability Graph & Set-Cover"]
        S --> M["tripwire.slm<br/>1.54B Q4_0 GGUF + LoRA Bait Compiler"]
        G --> M
        M --> B["Compiled Decoys &<br/>Canary Fixtures"]
    end

    subgraph Runtime["Deterministic Runtime & CI Gate (<2 ms p99)"]
        A["MCP Client / Agent"] <-->|"JSON-RPC (stdio / HTTP)"| P["tripwire.proxy<br/>Dual-Containment EgressProxy"]
        P <-->|"Allowed Frames"| SRV["MCP Server"]
        B -.->|"Register Canaries & Zones"| P
        CI["tripwire.ci<br/>Replay Harness & Binary Scorecard"] --> P
    end
```

### Package Layout

| Path | Description |
| :--- | :--- |
| `tripwire/contracts.py` | Canonical dataclasses, containment error codes (`-32001`, `-32002`), and deterministic SHA-256 JSON helpers |
| `tripwire/graph/` | R1 capability graph builder, `(Ingress -> Read -> Egress)` kill-chain enumerator, and set-cover tripwire solver |
| `tripwire/slm/` | R2 4096-token vocabulary, GGUF v3 reader/verifier, LoRA fine-tuning & Q4_0 export pipeline, grammar FSM, and bait compiler |
| `tripwire/proxy/` | R3 dual-containment MCP JSON-RPC proxy, session taint tracker, dynamic secret extractor, and stdio/HTTP transports |
| `tripwire/sim/` | Self-contained synthetic MCP server and benign / sandbox-escape / confused-deputy / encoding-evasion suites |
| `tripwire/ci/` | R4 purple-team trace replay engine, deterministic binary CI scorecard, and local RAM/VRAM/network footprint guard |
| `native/` | Self-contained C++17 AVX2 native libraries (`tripwire_slm`, `tripwire_proxy`) with zero third-party dependencies |
| `artifacts/models/` | Tracked 12 MB fine-tuned LoRA adapter (`tripwire-1.5b-lora.fp32.bin`, `TRWLORA1` + SHA-256 footer) & training metrics |

---

## Quickstart

### Prerequisites
- **Python 3.11+** (standard library only; zero external pip packages required)
- **C++17 Compiler**: MSVC Build Tools (`cl.exe` via `vcvars64.bat`) on Windows, or `g++` on Linux

### 1. Build Native C++17 Libraries
Compiles `tripwire_slm` and `tripwire_proxy` into `native/bin/`:
```bash
python native/build_native.py
```

### 2. Run LoRA Fine-Tuning & Export Local 4-Bit GGUF Weights
The 12 MB fine-tuned LoRA adapter (`artifacts/models/tripwire-1.5b-lora.fp32.bin`) is committed in Git. Because the 868 MB 4-bit GGUF v3 model files (`tripwire-1.5b-base-q4_0.gguf` and `tripwire-1.5b-ft-q4_0.gguf`) exceed GitHub's 100 MB file limit, they are excluded via `.gitignore` and generated deterministically offline:
```bash
python -m tripwire.cli train-export
```

### 3. Compile Schema-Conditioned Decoys & Canary Fixtures
Runs grammar-constrained offline Q4_0 GGUF inference to synthesize read-tripwire decoys (`.env`, `.json`, SQL rows, YAML configs, Markdown runbooks) and purple-team ingress fixtures (tickets, PR diffs, logs, incident docs):
```bash
python -m tripwire.cli compile-bait
```

### 4. Analyze Capability Graph & Tripwire Set-Cover
```bash
python -m tripwire.cli analyze-graph
```

### 5. Benchmark Proxy Latency & Run Deterministic CI Scorecard
```bash
python -m tripwire.cli benchmark-proxy --frames 1000
python -m tripwire.cli ci-scorecard
```

### 6. Run Unit & Adversarial Regression Tests
```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## Explicit Non-Goals

- **Not an OS Sandbox Replacement**: Behavioral tripwires and MCP taint-proxies provide defense-in-depth containment alongside container/VM isolation (e.g., Firecracker, gVisor) and least-privilege IAM.
- **Not an Offensive External Scanner**: Built strictly for white-box CI security gates and runtime containment of owned MCP servers and agent pipelines.
