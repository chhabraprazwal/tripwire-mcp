"""Offline 4-bit GGUF v3 + optional fp32 LoRA inference runner."""

from __future__ import annotations

import ctypes
from pathlib import Path

from tripwire.slm.gguf_v3 import parse_gguf_v3
from tripwire.slm.grammar_fsm import GrammarFSM
from tripwire.slm.native_bridge import TripwireSLMNative
from tripwire.slm.tokenizer import BOS_ID, EOS_ID, VOCAB_SIZE, TripwireTokenizer


class SLMRunner:
    """Offline quantized 1.54B GGUF v3 inference runner supporting Mode A and Mode B."""

    def __init__(
        self,
        model_path: str | Path,
        lora_path: str | Path | None = None,
        allow_double_lora: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.lora_path = Path(lora_path) if lora_path else None
        self.allow_double_lora = allow_double_lora
        self.tokenizer = TripwireTokenizer()

        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {self.model_path}")

        gguf_info = parse_gguf_v3(self.model_path)
        is_merged_meta = bool(gguf_info.kv.get("tripwire.lora_merged", False))
        if self.lora_path is not None and is_merged_meta and not allow_double_lora:
            raise ValueError(
                f"Cannot apply runtime LoRA ({self.lora_path}) on already-merged GGUF "
                f"({self.model_path}) unless allow_double_lora=True."
            )

        self._slm = TripwireSLMNative()
        try:
            self._slm.load_gguf(self.model_path, allow_double_lora=allow_double_lora)
            if self.lora_path is not None:
                if not self.lora_path.exists():
                    raise FileNotFoundError(f"LoRA adapter not found: {self.lora_path}")
                self._slm.load_lora(self.lora_path, allow_double_lora=allow_double_lora)
        except Exception:
            self._slm.close()
            raise

        self._logits_buf = (ctypes.c_float * VOCAB_SIZE)()

    @property
    def mode(self) -> str:
        if self.lora_path is not None:
            return "mode_b_base_plus_lora"
        return "mode_a_merged_q4_0"

    def close(self) -> None:
        if getattr(self, "_slm", None) is not None:
            self._slm.close()

    def __enter__(self) -> "SLMRunner":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def generate_with_fsm(
        self,
        prompt: str,
        fsm: GrammarFSM,
        max_new_tokens: int = 256,
    ) -> str:
        """Run causal KV-cache generation constrained at each step by `fsm`."""
        self._slm.reset_kv()
        prompt_ids = [BOS_ID] + self.tokenizer.encode(prompt)
        if len(prompt_ids) > 256:
            prompt_ids = [BOS_ID] + prompt_ids[-255:]

        pos = 0
        for tid in prompt_ids:
            self._slm.forward_step(tid, pos, self._logits_buf)
            pos += 1

        generated: list[int] = []
        for _ in range(max_new_tokens):
            if fsm.is_finished():
                break
            mask = fsm.allow_mask()
            next_id = self._slm.sample_masked_argmax(self._logits_buf, mask, VOCAB_SIZE)
            fsm.step(next_id)
            if next_id == EOS_ID:
                break
            generated.append(next_id)
            if not fsm.is_finished():
                self._slm.forward_step(next_id, pos, self._logits_buf)
                pos += 1

        return self.tokenizer.decode(generated, skip_special=True)


__all__ = ["SLMRunner"]
