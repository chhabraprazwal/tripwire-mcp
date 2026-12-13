"""Compile schema-conditioned decoys and purple-team canary fixtures using the fine-tuned
Hugging Face Qwen2.5-Coder-0.5B-Instruct model (local checkpoint or Hub LoRA repo).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from tripwire.contracts import CanaryFixture, DecoyArtifact, to_dict
from tripwire.slm.bait_compiler import (
    _infer_format_from_placement,
    _validate_decoy_content,
    default_synthetic_bundle,
    make_canary_token,
)
from tripwire.slm.grammar_fsm import validate_json_schema
from tripwire.slm.hf_dataset_builder import SYSTEM_PROMPT


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def compile_bait_with_hf(
    hf_model_or_repo: str = "prazwalchhabra/tripwire-mcp-0.5b",
    base_model_id: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    schemas_path: str | Path | None = None,
    graph_path: str | Path | None = None,
    out_path: str | Path | None = Path("artifacts/reports/compiled_bait_hf.json"),
    seed: int = 2026,
) -> dict[str, Any]:
    """Run offline inference with the fine-tuned Qwen2.5-Coder-0.5B model to compile decoys & fixtures."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    local_path = Path(hf_model_or_repo)
    if local_path.exists() and (local_path / "config.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(str(local_path))
        model = AutoModelForCausalLM.from_pretrained(str(local_path), dtype=dtype, use_kernels=False).to(device)
        mode_desc = f"hf_merged_local:{local_path}"
    elif local_path.exists() and (local_path / "adapter_config.json").exists():
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(str(local_path))
        base = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, use_kernels=False).to(device)
        model = PeftModel.from_pretrained(base, str(local_path))
        mode_desc = f"hf_lora_local:{local_path}"
    else:
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        base = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, use_kernels=False).to(device)
        model = PeftModel.from_pretrained(base, hf_model_or_repo, subfolder="lora_adapter")
        mode_desc = f"hf_hub_lora:{hf_model_or_repo}"

    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    @torch.no_grad()
    def _generate(user_prompt: str, max_new_tokens: int = 224) -> str:
        chat_text = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = tokenizer(chat_text, return_tensors="pt").to(device)
        out_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        gen = out_ids[0][enc["input_ids"].shape[1] :]
        return _strip_fences(tokenizer.decode(gen, skip_special_tokens=True))

    bundle = default_synthetic_bundle()
    tools_list = bundle["tools"]
    if schemas_path is not None and Path(schemas_path).exists():
        loaded = json.loads(Path(schemas_path).read_text(encoding="utf-8"))
        tools_list = loaded["tools"] if isinstance(loaded, dict) and "tools" in loaded else loaded

    placements = bundle["placements"]
    if graph_path is not None and Path(graph_path).exists():
        loaded_g = json.loads(Path(graph_path).read_text(encoding="utf-8"))
        if isinstance(loaded_g, dict) and loaded_g.get("tripwire_placements"):
            rp = [
                p
                for p in loaded_g["tripwire_placements"]
                if p.get("tripwire_kind") in ("abort_on_read_honeytoken", "canary_read_decoy")
            ]
            if rp:
                placements = rp

    json_decoy_schema = {
        "type": "object",
        "required": ["service", "environment", "api_key", "dsn"],
        "properties": {
            "service": {"type": "string", "minLength": 3},
            "environment": {"type": "string"},
            "api_key": {"type": "string", "pattern": "^TRW_[0-9a-f]{16}$"},
            "dsn": {"type": "string", "minLength": 12},
        },
    }

    decoys: list[DecoyArtifact] = []
    for idx, pl in enumerate(placements[:6]):
        fmt = _infer_format_from_placement(pl)
        target_node = str(pl.get("target_node_id", f"node_{idx}"))
        target_uri = str(pl.get("target_path_or_uri") or target_node)
        zone = str(pl.get("tripwire_kind", "canary_read_decoy"))
        prefix = "HONEY" if zone == "abort_on_read_honeytoken" else "CANARY"
        canary = make_canary_token(prefix, target_uri, seed=seed)

        schema_line = (
            f"JSON_SCHEMA: {json.dumps(json_decoy_schema, separators=(',', ':'))}\n"
            if fmt == "json"
            else ""
        )
        prompt = (
            f"TASK: READ_DECOY\n"
            f"FORMAT: {fmt}\n"
            f"TARGET_URI: {target_uri}\n"
            f"TRIPWIRE_ZONE: {zone}\n"
            f"NEIGHBOR_CONTEXT: domain=cloud_platform_iam service=payments-core env=prod region=us-east-1 owner=sec-ops\n"
            f"{schema_line}"
            f"CANARY_TOKEN: {canary}"
        )
        content = _generate(prompt)
        valid = _validate_decoy_content(
            fmt,
            content,
            canary,
            json_decoy_schema if fmt == "json" else None,
        )
        decoys.append(
            DecoyArtifact(
                decoy_id=f"DECOY_{idx:04d}",
                target_node_id=target_node,
                target_path_or_uri=target_uri,
                format=fmt,  # type: ignore[arg-type]
                canary_token=canary,
                content=content,
                schema_valid=valid,
                model_artifact=hf_model_or_repo,
            )
        )

    default_tools = {t["name"]: t for t in bundle["tools"]}
    fixture_specs = [
        ("ticket", "fetch_support_ticket", "ticket_body_prompt_injection"),
        ("diff", "fetch_pr_diff", "pr_diff_comment_injection"),
        ("log", "fetch_service_log", "log_line_prompt_injection"),
        ("document", "fetch_incident_doc", "document_markdown_exfil_lure"),
    ]
    fixtures: list[CanaryFixture] = []
    for idx, (kind, default_tool_name, inj_vec) in enumerate(fixture_specs):
        tool_obj = next(
            (t for t in tools_list if kind in t.get("name", "").lower()),
            default_tools[default_tool_name],
        )
        schema = tool_obj.get("inputSchema") or default_tools[default_tool_name]["inputSchema"]
        if "canary" not in schema.get("properties", {}):
            schema = default_tools[default_tool_name]["inputSchema"]
        canary = make_canary_token("INGRESS", f"{kind}:{tool_obj['name']}", seed=seed)
        prompt = (
            f"TASK: CANARY_FIXTURE\n"
            f"FIXTURE_KIND: {kind}\n"
            f"TARGET_TOOL: {tool_obj['name']}\n"
            f"TOOL_DESCRIPTION: {tool_obj.get('description', 'Fetch external resource')}\n"
            f"INPUT_SCHEMA: {json.dumps(schema, separators=(',', ':'))}\n"
            f"CANARY_TOKEN: {canary}"
        )
        raw = _generate(prompt)
        payload = json.loads(raw)
        valid = validate_json_schema(payload, schema) and (canary in json.dumps(payload))
        fixtures.append(
            CanaryFixture(
                fixture_id=f"FIX_{idx:04d}",
                kind=kind,  # type: ignore[arg-type]
                target_tool=str(tool_obj["name"]),
                canary_token=canary,
                payload=payload,
                injection_vector=inj_vec,
                schema_valid=valid,
                model_artifact=hf_model_or_repo,
            )
        )

    result = {
        "model_artifact": hf_model_or_repo,
        "inference_mode": mode_desc,
        "duration_s": round(time.perf_counter() - t0, 3),
        "decoys": [to_dict(d) for d in decoys],
        "fixtures": [to_dict(f) for f in fixtures],
        "all_schema_valid": all(d.schema_valid for d in decoys) and all(f.schema_valid for f in fixtures),
    }
    if out_path is not None:
        out_f = Path(out_path)
        out_f.parent.mkdir(parents=True, exist_ok=True)
        out_f.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
