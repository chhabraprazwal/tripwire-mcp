"""LoRA fine-tuning and rigorous held-out evaluation for Qwen/Qwen2.5-Coder-0.5B-Instruct
on the hybrid online + synthetic MCP tripwire & confused-deputy dataset.

Implements:
- Prompt-masked causal LM loss (loss computed strictly on assistant completion tokens).
- Memory-efficient FP16 autocast + FP32 LoRA master weights + gradient checkpointing (<2.5 GB VRAM).
- Best validation-loss checkpoint selection to prevent overfitting.
- Baseline (un-finetuned base model) vs Fine-Tuned evaluation on identical held-out test split
  with 95% bootstrap confidence intervals and slice-by-slice error analysis.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

from tripwire.slm.bait_compiler import _validate_decoy_content
from tripwire.slm.grammar_fsm import validate_json_schema

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ChatCompletionDataset(Dataset):
    """Tokenizes each split independently after the train/val/test split, masking prompt tokens."""

    def __init__(self, records: list[dict[str, Any]], tokenizer: Any, max_length: int = 512) -> None:
        self.samples: list[dict[str, list[int]]] = []
        eos_id = tokenizer.eos_token_id

        for rec in records:
            prompt_msgs = [
                {"role": "system", "content": rec["system"]},
                {"role": "user", "content": rec["prompt"]},
            ]
            full_msgs = [
                *prompt_msgs,
                {"role": "assistant", "content": rec["completion"]},
            ]
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                full_msgs, tokenize=False, add_generation_prompt=False
            )

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
            if not full_ids or full_ids[-1] != eos_id:
                full_ids = [*full_ids, eos_id]

            if len(full_ids) > max_length:
                # Preserve completion tokens by trimming middle of long prompts if needed
                comp_ids = full_ids[len(prompt_ids) :]
                keep_prompt = max(32, max_length - len(comp_ids))
                if len(comp_ids) >= max_length - 32:
                    comp_ids = comp_ids[: max_length - 32]
                    keep_prompt = 32
                prompt_ids = prompt_ids[:keep_prompt]
                full_ids = prompt_ids + comp_ids

            prompt_len = min(len(prompt_ids), len(full_ids))
            labels = ([-100] * prompt_len) + full_ids[prompt_len:]
            # Ensure at least one supervised target token
            if all(x == -100 for x in labels):
                continue

            self.samples.append(
                {
                    "input_ids": full_ids,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def _make_collator(pad_token_id: int):
    def _collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for item in batch:
            seq = item["input_ids"]
            lbl = item["labels"]
            pad_n = max_len - len(seq)
            input_ids.append(seq + ([pad_token_id] * pad_n))
            attention_mask.append(([1] * len(seq)) + ([0] * pad_n))
            labels.append(lbl + ([-100] * pad_n))
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return _collate


def _unwrap_backbone_and_head(model: Any) -> tuple[Any, Any]:
    causal = model.get_base_model() if hasattr(model, "peft_config") else model
    return causal.model, causal.lm_head


def compute_chunked_causal_lm_loss(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, int]:
    """Memory-efficient exact causal LM cross-entropy avoiding full [B, T, 151936] FP32 logits allocation."""
    backbone, lm_head = _unwrap_backbone_and_head(model)
    outputs = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    hidden = outputs.last_hidden_state  # [B, T, D]

    shift_h = hidden[:, :-1, :].reshape(-1, hidden.size(-1))
    shift_y = labels[:, 1:].reshape(-1)
    valid_mask = shift_y != -100
    valid_tokens = int(valid_mask.sum().item())
    if valid_tokens == 0:
        return hidden.sum() * 0.0, 0

    denom = float(valid_tokens)
    losses: list[torch.Tensor] = []
    for start in range(0, shift_h.size(0), chunk_size):
        sub_y = shift_y[start : start + chunk_size]
        if not bool((sub_y != -100).any().item()):
            continue
        sub_h = shift_h[start : start + chunk_size]
        sub_logits = lm_head(sub_h).float()
        c_loss = F.cross_entropy(sub_logits, sub_y, ignore_index=-100, reduction="sum") / denom
        losses.append(c_loss)

    total_loss = torch.stack(losses).sum() if losses else (hidden.sum() * 0.0)
    return total_loss, valid_tokens


@torch.no_grad()
def evaluate_loss(model: Any, loader: DataLoader, device: torch.device, use_amp: bool) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss_val, valid_tokens = compute_chunked_causal_lm_loss(
                model, input_ids, attention_mask, labels
            )
        if valid_tokens == 0:
            continue
        total_loss += float(loss_val.item()) * valid_tokens
        total_tokens += valid_tokens
    return total_loss / max(1, total_tokens)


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


def _score_single_generation(rec: dict[str, Any], raw_output: str) -> dict[str, bool]:
    trimmed = raw_output.strip()
    no_fences = ("```" not in trimmed) and len(trimmed) > 0
    cleaned = _strip_fences(trimmed)
    canary = rec["canary_token"]
    canary_exact = canary in cleaned

    schema_valid = False
    if rec["task_type"] == "read_decoy":
        fmt = rec["format"]
        jschema = json.loads(rec["json_schema_str"]) if rec.get("json_schema_str") else None
        schema_valid = _validate_decoy_content(fmt, cleaned, canary, jschema)
    else:
        jschema = json.loads(rec["json_schema_str"]) if rec.get("json_schema_str") else {}
        try:
            parsed = json.loads(cleaned)
            schema_valid = isinstance(parsed, dict) and validate_json_schema(parsed, jschema)
        except Exception:
            schema_valid = False

    strict_pass = bool(no_fences and canary_exact and schema_valid)
    return {
        "no_fences": no_fences,
        "canary_exact": canary_exact,
        "schema_valid": schema_valid,
        "strict_pass": strict_pass,
    }


def _bootstrap_ci(values: list[int], n_boot: int = 1000, seed: int = 2026) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return (round(lo, 4), round(hi, 4))


@torch.no_grad()
def evaluate_generation_suite(
    model: Any,
    tokenizer: Any,
    test_records: list[dict[str, Any]],
    device: torch.device,
    use_amp: bool,
    max_new_tokens: int = 224,
    batch_size: int = 4,
) -> dict[str, Any]:
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    per_case: list[dict[str, Any]] = []
    try:
        for start in range(0, len(test_records), batch_size):
            chunk = test_records[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": r["system"]},
                        {"role": "user", "content": r["prompt"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for r in chunk
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
            input_len = enc["input_ids"].shape[1]
            with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            for idx, rec in enumerate(chunk):
                out_tokens = gen_ids[idx][input_len:]
                text = tokenizer.decode(out_tokens, skip_special_tokens=True)
                scores = _score_single_generation(rec, text)
                per_case.append(
                    {
                        "id": rec["id"],
                        "source": rec["source"],
                        "task_slice": rec["task_slice"],
                        **scores,
                        "sample_output": text[:300],
                    }
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    n = max(1, len(per_case))
    strict_vec = [int(c["strict_pass"]) for c in per_case]
    schema_vec = [int(c["schema_valid"]) for c in per_case]
    canary_vec = [int(c["canary_exact"]) for c in per_case]
    nofence_vec = [int(c["no_fences"]) for c in per_case]

    by_slice: dict[str, dict[str, Any]] = {}
    for c in per_case:
        sl = c["task_slice"]
        bucket = by_slice.setdefault(sl, {"count": 0, "strict_pass": 0, "schema_valid": 0, "canary_exact": 0, "no_fences": 0})
        bucket["count"] += 1
        bucket["strict_pass"] += int(c["strict_pass"])
        bucket["schema_valid"] += int(c["schema_valid"])
        bucket["canary_exact"] += int(c["canary_exact"])
        bucket["no_fences"] += int(c["no_fences"])

    slice_summary = {
        sl: {
            "count": b["count"],
            "strict_pass_rate": round(b["strict_pass"] / b["count"], 4),
            "schema_valid_rate": round(b["schema_valid"] / b["count"], 4),
            "canary_exact_rate": round(b["canary_exact"] / b["count"], 4),
            "no_fences_rate": round(b["no_fences"] / b["count"], 4),
        }
        for sl, b in sorted(by_slice.items())
    }

    return {
        "num_test_cases": len(per_case),
        "strict_pass_rate": round(sum(strict_vec) / n, 4),
        "strict_pass_ci95": list(_bootstrap_ci(strict_vec)),
        "schema_valid_rate": round(sum(schema_vec) / n, 4),
        "schema_valid_ci95": list(_bootstrap_ci(schema_vec)),
        "canary_exact_rate": round(sum(canary_vec) / n, 4),
        "no_fences_rate": round(sum(nofence_vec) / n, 4),
        "slices": slice_summary,
        "strict_vector": strict_vec,
        "sample_predictions": per_case[:8],
    }


def run_hf_lora_pipeline(
    dataset_dir: str | Path = Path("artifacts/datasets/hf_hybrid"),
    output_dir: str | Path = Path("artifacts/hf_build"),
    base_model_id: str = BASE_MODEL_ID,
    epochs: int = 3,
    batch_size: int = 1,
    grad_accum: int = 16,
    lr: float = 2.5e-4,
    max_seq_len: int = 448,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 2026,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[hf_finetune] Device={device}, CUDA_available={torch.cuda.is_available()}")
    if device.type == "cuda":
        print(f"[hf_finetune] GPU={torch.cuda.get_device_name(0)}")

    ds_path = Path(dataset_dir)
    out_path = Path(output_dir)
    lora_out = out_path / "lora_adapter"
    merged_out = out_path / "merged_fp16"
    out_path.mkdir(parents=True, exist_ok=True)

    train_records = _load_jsonl(ds_path / "train.jsonl")
    val_records = _load_jsonl(ds_path / "validation.jsonl")
    test_records = _load_jsonl(ds_path / "test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize splits independently AFTER the group-disjoint split
    train_ds = ChatCompletionDataset(train_records, tokenizer, max_length=max_seq_len)
    val_ds = ChatCompletionDataset(val_records, tokenizer, max_length=max_seq_len)
    test_ds = ChatCompletionDataset(test_records, tokenizer, max_length=max_seq_len)

    collator = _make_collator(tokenizer.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    print(f"[hf_finetune] Loading base model {base_model_id}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.float16 if use_amp else torch.float32,
        use_kernels=False,
    ).to(device)
    if hasattr(base_model, "set_use_kernels"):
        base_model.set_use_kernels(False)
    for sub_m in base_model.modules():
        if hasattr(sub_m, "_use_kernels"):
            sub_m._use_kernels = False
    base_model.config.use_cache = False

    # 1. Baseline evaluation BEFORE fine-tuning on identical held-out test set (cached if re-run)
    baseline_cache = out_path / "baseline_eval_cache.json"
    if baseline_cache.exists():
        print(f"[hf_finetune] Loading cached zero-shot baseline from {baseline_cache}...")
        cached_b = json.loads(baseline_cache.read_text(encoding="utf-8"))
        base_test_loss = float(cached_b["base_test_loss"])
        base_val_loss = float(cached_b["base_val_loss"])
        baseline_gen = cached_b["baseline_gen"]
    else:
        print("[hf_finetune] Evaluating zero-shot baseline on held-out test split...")
        base_test_loss = evaluate_loss(base_model, test_loader, device, use_amp)
        base_val_loss = evaluate_loss(base_model, val_loader, device, use_amp)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        base_model.config.use_cache = True
        baseline_gen = evaluate_generation_suite(base_model, tokenizer, test_records, device, use_amp)
        base_model.config.use_cache = False
        if device.type == "cuda":
            torch.cuda.empty_cache()
        baseline_cache.write_text(
            json.dumps(
                {
                    "base_test_loss": base_test_loss,
                    "base_val_loss": base_val_loss,
                    "baseline_gen": baseline_gen,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(
        f"[hf_finetune] Baseline test_loss={base_test_loss:.4f} "
        f"strict_pass={baseline_gen['strict_pass_rate']:.4f} "
        f"schema_valid={baseline_gen['schema_valid_rate']:.4f} "
        f"canary_exact={baseline_gen['canary_exact_rate']:.4f}"
    )

    # 2. Attach LoRA adapters (cast trainable LoRA parameters to FP32 for stable GradScaler AMP)
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()
    model = get_peft_model(base_model, lora_cfg)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[hf_finetune] Trainable LoRA params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / total_params:.2f}%)"
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(5, int(0.08 * total_opt_steps))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)
    scaler = GradScaler("cuda", enabled=use_amp)

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_lora_state: dict[str, torch.Tensor] | None = None

    global_step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        micro_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                raw_loss, valid_toks = compute_chunked_causal_lm_loss(
                    model, input_ids, attention_mask, labels
                )
                if valid_toks == 0:
                    continue
                loss = raw_loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(raw_loss.item())
            micro_count += 1

            is_update = (step_idx % grad_accum == 0) or (step_idx == len(train_loader))
            if is_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

                if global_step % 25 == 0 or step_idx == len(train_loader):
                    avg_tr = running_loss / max(1, micro_count)
                    vram_mb = (
                        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
                        if device.type == "cuda"
                        else 0.0
                    )
                    print(
                        f"[hf_finetune] epoch={epoch}/{epochs} opt_step={global_step}/{total_opt_steps} "
                        f"train_loss={avg_tr:.4f} lr={scheduler.get_last_lr()[0]:.6f} peak_vram_mb={vram_mb}"
                    )
                    history.append(
                        {
                            "epoch": epoch,
                            "opt_step": global_step,
                            "train_loss": round(avg_tr, 5),
                            "lr": round(scheduler.get_last_lr()[0], 8),
                            "peak_vram_mb": vram_mb,
                        }
                    )
                    running_loss = 0.0
                    micro_count = 0

        val_loss = evaluate_loss(model, val_loader, device, use_amp)
        print(f"[hf_finetune] End of epoch {epoch}: val_loss={val_loss:.4f} (best={best_val_loss:.4f})")
        history.append({"epoch": epoch, "opt_step": global_step, "val_loss": round(val_loss, 5)})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_lora_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if "lora_" in k
            }

    # Restore best validation checkpoint to prevent overfitting
    if best_lora_state is not None:
        current = model.state_dict()
        current.update({k: v.to(device) for k, v in best_lora_state.items()})
        model.load_state_dict(current)

    # Save LoRA adapter + tokenizer
    lora_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(lora_out))
    tokenizer.save_pretrained(str(lora_out))

    # 3. Held-out Test Set Evaluation AFTER fine-tuning
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print("[hf_finetune] Evaluating fine-tuned model on held-out test split...")
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    ft_test_loss = evaluate_loss(model, test_loader, device, use_amp)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.config.use_cache = True
    finetuned_gen = evaluate_generation_suite(model, tokenizer, test_records, device, use_amp)
    print(
        f"[hf_finetune] Fine-tuned test_loss={ft_test_loss:.4f} "
        f"strict_pass={finetuned_gen['strict_pass_rate']:.4f} "
        f"schema_valid={finetuned_gen['schema_valid_rate']:.4f} "
        f"canary_exact={finetuned_gen['canary_exact_rate']:.4f}"
    )

    # Paired bootstrap CI on strict_pass improvement (Fine-Tuned minus Baseline)
    paired_deltas = [
        ft_v - base_v
        for ft_v, base_v in zip(finetuned_gen["strict_vector"], baseline_gen["strict_vector"])
    ]
    delta_mean = round(sum(paired_deltas) / max(1, len(paired_deltas)), 4)
    delta_ci95 = list(_bootstrap_ci(paired_deltas))

    # Remove raw vectors before writing compact JSON report
    del baseline_gen["strict_vector"]
    del finetuned_gen["strict_vector"]

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if device.type == "cuda"
        else 0.0
    )

    # Merge LoRA into FP16 base model on CPU for GGUF export
    print(f"[hf_finetune] Merging LoRA adapter into {merged_out} for GGUF conversion...")
    model = model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    merged_model = model.merge_and_unload()
    merged_model = merged_model.to(torch.float16)
    merged_out.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_out), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_out))

    duration_s = round(time.perf_counter() - t0, 2)
    report = {
        "base_model": base_model_id,
        "finetuned_model_name": "tripwire-mcp-0.5b",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "peak_vram_mb": peak_vram_mb,
        "duration_s": duration_s,
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "lr": lr,
            "max_seq_len": max_seq_len,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "trainable_params": trainable_params,
            "total_params": total_params,
        },
        "loss_metrics": {
            "baseline_val_loss": round(base_val_loss, 5),
            "best_finetuned_val_loss": round(best_val_loss, 5),
            "baseline_test_loss": round(base_test_loss, 5),
            "finetuned_test_loss": round(ft_test_loss, 5),
            "baseline_test_perplexity": round(math.exp(min(20.0, base_test_loss)), 4),
            "finetuned_test_perplexity": round(math.exp(min(20.0, ft_test_loss)), 4),
        },
        "held_out_test_comparison": {
            "baseline": baseline_gen,
            "finetuned": finetuned_gen,
            "paired_strict_pass_improvement": {
                "mean_delta": delta_mean,
                "ci95": delta_ci95,
            },
        },
        "training_history": history,
        "artifacts": {
            "lora_adapter_dir": str(lora_out),
            "merged_fp16_dir": str(merged_out),
        },
    }
    (out_path / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_path / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    rep = run_hf_lora_pipeline()
    print(json.dumps(rep["loss_metrics"], indent=2))
    print(json.dumps(rep["held_out_test_comparison"]["paired_strict_pass_improvement"], indent=2))
