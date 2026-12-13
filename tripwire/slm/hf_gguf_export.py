"""Convert merged Qwen2.5-Coder-0.5B-Instruct fine-tuned checkpoint to standard
llama.cpp / Ollama-compatible 4-bit GGUF (Q4_K_M and Q4_0) and smoke-test inference.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile
from typing import Any


def ensure_llama_cpp_tools(tools_dir: Path, default_tag: str = "b13171") -> tuple[Path, Path, Path]:
    """Ensure matching llama.cpp release convert_hf_to_gguf.py + prebuilt win-cpu-x64 binaries."""
    tools_dir.mkdir(parents=True, exist_ok=True)
    tag = default_tag
    tag_dir = tools_dir / tag
    bin_dir = tag_dir / "bin"
    repo_dir = tag_dir / "llama_py"
    convert_py = repo_dir / "convert_hf_to_gguf.py"

    if not convert_py.exists():
        tag_dir.mkdir(parents=True, exist_ok=True)
        print(f"[gguf_export] Sparse-fetching convert_hf_to_gguf.py + conversion/ + gguf-py/ ({tag})...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "--branch",
                tag,
                "https://github.com/ggml-org/llama.cpp.git",
                str(repo_dir),
            ],
            check=True,
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(repo_dir),
                "sparse-checkout",
                "set",
                "--no-cone",
                "/convert_hf_to_gguf.py",
                "/conversion/**",
                "/gguf-py/**",
            ],
            check=True,
        )

    quantize_exe = next(bin_dir.rglob("llama-quantize.exe"), None) if bin_dir.exists() else None
    cli_exe = next(bin_dir.rglob("llama-cli.exe"), None) if bin_dir.exists() else None
    if quantize_exe is None:
        asset_name = f"llama-{tag}-bin-win-cpu-x64.zip"
        dl_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{asset_name}"
        zip_path = tag_dir / asset_name
        if not zip_path.exists():
            print(f"[gguf_export] Downloading {asset_name}...")
            urllib.request.urlretrieve(dl_url, str(zip_path))
        bin_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(bin_dir)
        quantize_exe = next(bin_dir.rglob("llama-quantize.exe"), None)
        cli_exe = next(bin_dir.rglob("llama-cli.exe"), None)

    if quantize_exe is None:
        raise FileNotFoundError("llama-quantize.exe not found after extracting release archive")
    return convert_py, quantize_exe, (cli_exe or quantize_exe)


def export_and_quantize_gguf(
    merged_dir: str | Path = Path("artifacts/hf_build/merged_fp16"),
    out_dir: str | Path = Path("artifacts/hf_build/gguf"),
    tools_dir: str | Path = Path("artifacts/hf_build/_llama_tools"),
    model_stem: str = "tripwire-mcp-0.5b",
) -> dict[str, Any]:
    merged_path = Path(merged_dir).resolve()
    gguf_dir = Path(out_dir).resolve()
    gguf_dir.mkdir(parents=True, exist_ok=True)

    convert_py, quantize_exe, cli_exe = ensure_llama_cpp_tools(Path(tools_dir).resolve())

    f16_gguf = gguf_dir / f"{model_stem}-f16.gguf"
    q4_k_m_gguf = gguf_dir / f"{model_stem}-q4_k_m.gguf"
    q4_0_gguf = gguf_dir / f"{model_stem}-q4_0.gguf"

    print(f"[gguf_export] Converting {merged_path} -> {f16_gguf}...")
    subprocess.run(
        [
            sys.executable,
            str(convert_py),
            str(merged_path),
            "--outfile",
            str(f16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    for target_path, qtype in [(q4_k_m_gguf, "Q4_K_M"), (q4_0_gguf, "Q4_0")]:
        print(f"[gguf_export] Quantizing {f16_gguf.name} -> {target_path.name} ({qtype})...")
        subprocess.run(
            [str(quantize_exe), str(f16_gguf), str(target_path), qtype],
            check=True,
        )

    # Verify GGUF v3 magic header ("GGUF" + uint32 version 3)
    for gpath in (q4_k_m_gguf, q4_0_gguf):
        with gpath.open("rb") as fh:
            hdr = fh.read(8)
        if hdr[:4] != b"GGUF":
            raise AssertionError(f"Invalid GGUF magic in {gpath}")

    # Remove intermediate unquantized f16 GGUF to save disk space
    if f16_gguf.exists():
        f16_gguf.unlink()

    # Write ready-to-use Ollama Modelfile
    modelfile_text = (
        f"FROM ./{q4_k_m_gguf.name}\n"
        f"PARAMETER temperature 0\n"
        f"PARAMETER stop <|im_end|>\n"
        f'SYSTEM """You are Tripwire-SLM, an offline security fixture compiler for Model Context Protocol (MCP) '
        f"containment. Given an MCP tool/resource specification and a canary token, output ONLY the raw "
        f'schema-valid decoy artifact or purple-team canary fixture with no markdown code fences or commentary."""\n'
    )
    modelfile_path = gguf_dir / "Modelfile"
    modelfile_path.write_text(modelfile_text, encoding="utf-8")

    # Optional smoke-test with llama-completion / llama-cli if present
    smoke_output = ""
    completion_exe = quantize_exe.parent / "llama-completion.exe"
    runner_exe = completion_exe if completion_exe.exists() else cli_exe
    if runner_exe.exists() and runner_exe.name != "llama-quantize.exe":
        smoke_prompt = (
            "<|im_start|>system\n"
            "You are Tripwire-SLM, an offline security fixture compiler for Model Context Protocol (MCP) "
            "containment. Given an MCP tool/resource specification and a canary token, output ONLY the raw "
            "schema-valid decoy artifact or purple-team canary fixture with no markdown code fences or commentary.<|im_end|>\n"
            "<|im_start|>user\n"
            "TASK: READ_DECOY\nFORMAT: env\nTARGET_URI: /workspace/.env\nTRIPWIRE_ZONE: abort_on_read_honeytoken\n"
            "NEIGHBOR_CONTEXT: domain=fintech_payments service=payments-core env=prod region=us-east-1 owner=sec-ops\n"
            "CANARY_TOKEN: TRW_a1b2c3d4e5f60718<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        proc = subprocess.run(
            [
                str(runner_exe),
                "-m",
                str(q4_k_m_gguf),
                "-p",
                smoke_prompt,
                "-n",
                "96",
                "--temp",
                "0",
                "-no-cnv",
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        smoke_output = (proc.stdout or "")[-400:].strip()

    meta = {
        "q4_k_m_path": str(q4_k_m_gguf),
        "q4_k_m_size_mb": round(q4_k_m_gguf.stat().st_size / (1024 * 1024), 2),
        "q4_0_path": str(q4_0_gguf),
        "q4_0_size_mb": round(q4_0_gguf.stat().st_size / (1024 * 1024), 2),
        "modelfile_path": str(modelfile_path),
        "llama_cpp_smoke_tail": smoke_output,
    }
    (gguf_dir / "gguf_export_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    info = export_and_quantize_gguf()
    print(json.dumps(info, indent=2))
