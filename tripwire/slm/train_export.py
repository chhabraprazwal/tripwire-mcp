"""Reproducible LoRA fine-tuning and Q4_0 GGUF v3 export pipeline for Tripwire 1.54B SLM."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

from tripwire.contracts import SLMConfig
from tripwire.slm.dataset_gen import generate_schema_bait_dataset
from tripwire.slm.gguf_v3 import compare_gguf_q4_weights, verify_gguf_v3
from tripwire.slm.native_bridge import TripwireSLMNative
from tripwire.slm.tokenizer import BOS_ID, EOS_ID, PAD_ID, TripwireTokenizer


def _prepare_training_batches(
    records: list[dict[str, Any]],
    tokenizer: TripwireTokenizer,
    steps: int,
    batch_size: int,
    seq_len: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    total_seqs = steps * batch_size
    all_inputs: list[int] = []
    all_targets: list[int] = []

    for s_idx in range(total_seqs):
        rec = records[s_idx % len(records)]
        p_ids = [BOS_ID] + tokenizer.encode(rec["prompt"])
        c_ids = tokenizer.encode(rec["completion"]) + [EOS_ID]
        # Keep at least 16 completion tokens inside seq_len window
        max_prompt = max(4, seq_len - min(len(c_ids), max(16, seq_len // 2)))
        if len(p_ids) > max_prompt:
            p_ids = p_ids[-max_prompt:]
        full = p_ids + c_ids
        if len(full) < seq_len + 1:
            full = full + [PAD_ID] * (seq_len + 1 - len(full))
        else:
            full = full[: seq_len + 1]

        inp = full[:seq_len]
        tgt = full[1 : seq_len + 1]
        # Mask prompt tokens (first len(p_ids) - 1 targets) and PAD tokens
        prompt_mask_len = max(0, len(p_ids) - 1)
        masked_tgt = []
        for pos, tid in enumerate(tgt):
            if pos < prompt_mask_len or tid == PAD_ID:
                masked_tgt.append(-100)
            else:
                masked_tgt.append(tid)

        all_inputs.extend(inp)
        all_targets.extend(masked_tgt)

    eval_len = batch_size * seq_len
    return all_inputs, all_targets, all_inputs[:eval_len], all_targets[:eval_len]


def run_train_export(
    out_dir: str | Path = Path("artifacts/models"),
    dataset_path: str | Path = Path("artifacts/datasets/schema_bait_train.jsonl"),
    steps: int = 8,
    batch_size: int = 2,
    seq_len: int = 64,
    lr: float = 0.03,
    seed: int = 42,
    cfg: SLMConfig | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = cfg or SLMConfig()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    base_gguf = out_path / "tripwire-1.5b-base-q4_0.gguf"
    lora_bin = out_path / "tripwire-1.5b-lora.fp32.bin"
    ft_gguf = out_path / "tripwire-1.5b-ft-q4_0.gguf"
    metrics_json = out_path / "training_metrics.json"

    records = generate_schema_bait_dataset(out_path=dataset_path, count=72, seed=2026)
    tokenizer = TripwireTokenizer()
    train_in, train_tgt, eval_in, eval_tgt = _prepare_training_batches(
        records, tokenizer, steps=steps, batch_size=batch_size, seq_len=seq_len
    )

    with TripwireSLMNative() as slm:
        slm.init_base_and_save_gguf(cfg, base_gguf, tokenizer.vocab, seed=seed)
        param_count = slm.param_count
        if param_count != cfg.param_count():
            raise AssertionError(
                f"Parameter count mismatch: native={param_count} != expected={cfg.param_count()}"
            )

        loss_base = slm.eval_loss(eval_in, eval_tgt, batch_size=batch_size, seq_len=seq_len)

        slm.init_lora(lora_rank=cfg.lora_rank, lora_alpha=cfg.lora_alpha, seed=seed + 1000)
        step_losses = slm.train_lora(
            train_in,
            train_tgt,
            batch_size=batch_size,
            seq_len=seq_len,
            steps=steps,
            lr=lr,
        )
        loss_initial = step_losses[0]
        loss_final = step_losses[-1]
        if not (loss_final < loss_initial):
            raise AssertionError(
                f"Expected LoRA training loss to decrease: initial={loss_initial:.4f}, final={loss_final:.4f}"
            )

        slm.save_lora(lora_bin)
        slm.merge_and_save_gguf(ft_gguf, tokenizer.vocab)

    # Fresh reload of merged ft-q4_0.gguf to verify Q4_0 re-quantization survival
    with TripwireSLMNative() as ft_slm:
        ft_slm.load_gguf(ft_gguf)
        loss_ft = ft_slm.eval_loss(eval_in, eval_tgt, batch_size=batch_size, seq_len=seq_len)

    if not (loss_ft < loss_base):
        raise AssertionError(
            f"Expected merged ft-q4_0 eval loss ({loss_ft:.4f}) < base eval loss ({loss_base:.4f})"
        )

    base_verify = verify_gguf_v3(base_gguf, cfg)
    ft_verify = verify_gguf_v3(ft_gguf, cfg)
    weight_diff = compare_gguf_q4_weights(base_gguf, ft_gguf)
    if not weight_diff["weights_changed"]:
        raise AssertionError("Merged ft-q4_0.gguf Q4_0 weights do not differ from base-q4_0.gguf")

    duration_s = round(time.perf_counter() - t0, 3)
    metrics: dict[str, Any] = {
        "arch": cfg.arch,
        "param_count": param_count,
        "dataset_count": len(records),
        "dataset_path": str(dataset_path),
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "lr": lr,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "loss_initial": round(loss_initial, 6),
        "loss_final": round(loss_final, 6),
        "loss_base": round(loss_base, 6),
        "loss_ft": round(loss_ft, 6),
        "step_losses": [round(x, 6) for x in step_losses],
        "duration_s": duration_s,
        "artifacts": {
            "base_gguf": str(base_gguf),
            "lora_fp32": str(lora_bin),
            "ft_gguf": str(ft_gguf),
        },
        "gguf_verification": {
            "base": base_verify,
            "ft": ft_verify,
        },
        "weight_diff": weight_diff,
    }
    metrics_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


__all__ = ["run_train_export"]
