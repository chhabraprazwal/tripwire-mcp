"""Neuro-symbolic JSON Schema & structured-format logit-mask FSM + schema validator."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import re
from typing import Any, Sequence

from tripwire.slm.tokenizer import EOS_ID, VOCAB_SIZE, TripwireTokenizer


def validate_json_schema(instance: Any, schema: dict[str, Any]) -> bool:
    """Validate a Python JSON object against a JSON Schema subset (type, required, properties, enum, pattern)."""
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(instance, dict):
            return False
        for req_key in schema.get("required", []):
            if req_key not in instance:
                return False
        props = schema.get("properties", {})
        for k, sub_schema in props.items():
            if k in instance and not validate_json_schema(instance[k], sub_schema):
                return False
    elif expected_type == "string":
        if not isinstance(instance, str):
            return False
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            return False
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            return False
    elif expected_type == "integer":
        if isinstance(instance, bool) or not isinstance(instance, int):
            return False
    elif expected_type == "boolean":
        if not isinstance(instance, bool):
            return False
    elif expected_type == "array":
        if not isinstance(instance, list):
            return False
        item_schema = schema.get("items")
        if item_schema:
            for item in instance:
                if not validate_json_schema(item, item_schema):
                    return False

    if "enum" in schema and instance not in schema["enum"]:
        return False
    return True


@dataclass
class LiteralSegment:
    token_ids: list[int]


@dataclass
class TrieChoiceSegment:
    """Token trie allowing the SLM to select among multiple valid candidate token sequences."""

    sequences: list[list[int]]


class GrammarFSM:
    """Computes a 4096-byte allow-mask at each decoding step and advances on sampled token IDs."""

    def __init__(self, segments: Sequence[LiteralSegment | TrieChoiceSegment]) -> None:
        self._segments = list(segments)
        self._seg_idx = 0
        self._pos = 0
        self._active_seqs: list[list[int]] = []
        self._finished = len(self._segments) == 0
        self._init_segment()

    def _init_segment(self) -> None:
        while self._seg_idx < len(self._segments):
            seg = self._segments[self._seg_idx]
            if isinstance(seg, LiteralSegment):
                if len(seg.token_ids) > 0:
                    self._pos = 0
                    return
            elif isinstance(seg, TrieChoiceSegment):
                non_empty = [s for s in seg.sequences if len(s) > 0]
                if non_empty:
                    self._pos = 0
                    self._active_seqs = non_empty
                    return
            self._seg_idx += 1
        self._finished = True

    def is_finished(self) -> bool:
        return self._finished

    def allow_mask(self) -> ctypes.Array[ctypes.c_uint8]:
        mask = (ctypes.c_uint8 * VOCAB_SIZE)()
        if self._finished:
            mask[EOS_ID] = 1
            return mask

        seg = self._segments[self._seg_idx]
        if isinstance(seg, LiteralSegment):
            mask[seg.token_ids[self._pos]] = 1
        else:
            for seq in self._active_seqs:
                if self._pos < len(seq):
                    mask[seq[self._pos]] = 1
        return mask

    def step(self, token_id: int) -> None:
        if self._finished:
            return
        seg = self._segments[self._seg_idx]
        if isinstance(seg, LiteralSegment):
            expected = seg.token_ids[self._pos]
            if token_id != expected:
                raise ValueError(f"FSM literal violation: got {token_id}, expected {expected}")
            self._pos += 1
            if self._pos >= len(seg.token_ids):
                self._seg_idx += 1
                self._init_segment()
        else:
            next_active = [s for s in self._active_seqs if self._pos < len(s) and s[self._pos] == token_id]
            if not next_active:
                raise ValueError(f"FSM choice violation: token_id={token_id} not allowed at pos={self._pos}")
            self._pos += 1
            # If any active sequence has completed exactly at this length, and either it's unique or longest/exact
            exact_done = [s for s in next_active if len(s) == self._pos]
            longer = [s for s in next_active if len(s) > self._pos]
            if exact_done and not longer:
                self._seg_idx += 1
                self._init_segment()
            elif exact_done and longer:
                # Prefer stopping on exact match if token matches unique prefix, or continue if longer exists
                # Wait: to keep trie prefix-free, choose exact match if all longer diverge or pick exact
                self._seg_idx += 1
                self._init_segment()
            else:
                self._active_seqs = longer


def build_json_schema_fsm(
    tokenizer: TripwireTokenizer,
    schema: dict[str, Any],
    field_candidates: dict[str, list[Any]],
    canary_field: str,
    canary_token: str,
) -> GrammarFSM:
    """Compile a JSON Schema + candidate pool + exact canary slot into a GrammarFSM."""
    props: dict[str, Any] = schema.get("properties", {})
    required: list[str] = list(schema.get("required", []))
    ordered_keys = list(required)
    for k in props:
        if k not in ordered_keys:
            ordered_keys.append(k)
    if canary_field not in ordered_keys and canary_field in props:
        ordered_keys.append(canary_field)

    segments: list[LiteralSegment | TrieChoiceSegment] = []
    segments.append(LiteralSegment(tokenizer.encode("{")))

    for idx, key in enumerate(ordered_keys):
        if idx > 0:
            segments.append(LiteralSegment(tokenizer.encode(",")))
        segments.append(LiteralSegment(tokenizer.encode(f'"{key}":')))
        prop_schema = props.get(key, {"type": "string"})
        ptype = prop_schema.get("type", "string")

        if key == canary_field:
            # Exact canary slot (quoted JSON string)
            c_val = f'"{canary_token}"'
            segments.append(LiteralSegment(tokenizer.encode(c_val)))
        elif "enum" in prop_schema:
            cands = prop_schema["enum"]
            if ptype == "string":
                seqs = [tokenizer.encode(f'"{c}"') for c in cands]
            else:
                seqs = [tokenizer.encode(str(c).lower() if isinstance(c, bool) else str(c)) for c in cands]
            segments.append(TrieChoiceSegment(seqs))
        elif key in field_candidates and field_candidates[key]:
            cands = field_candidates[key]
            valid_cands = [c for c in cands if validate_json_schema(c, prop_schema)]
            if not valid_cands:
                valid_cands = cands[:1]
            if ptype == "string":
                seqs = [tokenizer.encode('"' + str(c).replace('"', '\\"').replace("\n", "\\n") + '"') for c in valid_cands]
            elif ptype == "boolean":
                seqs = [tokenizer.encode("true" if c else "false") for c in valid_cands]
            else:
                seqs = [tokenizer.encode(str(c)) for c in valid_cands]
            segments.append(TrieChoiceSegment(seqs))
        else:
            if ptype == "boolean":
                segments.append(LiteralSegment(tokenizer.encode("true")))
            elif ptype == "integer":
                segments.append(LiteralSegment(tokenizer.encode("1")))
            else:
                segments.append(LiteralSegment(tokenizer.encode(f'"{canary_token}"')))

    segments.append(LiteralSegment(tokenizer.encode("}")))
    segments.append(LiteralSegment([EOS_ID]))
    return GrammarFSM(segments)


def build_text_grammar_fsm(
    tokenizer: TripwireTokenizer,
    parts: Sequence[tuple[str, str | list[str]]],
) -> GrammarFSM:
    """Compile a structured text grammar (`lit` or `choice` segments) ending with EOS."""
    segments: list[LiteralSegment | TrieChoiceSegment] = []
    for kind, val in parts:
        if kind == "lit":
            segments.append(LiteralSegment(tokenizer.encode(str(val))))
        elif kind == "choice":
            assert isinstance(val, list)
            seqs = [tokenizer.encode(str(item)) for item in val]
            segments.append(TrieChoiceSegment(seqs))
    segments.append(LiteralSegment([EOS_ID]))
    return GrammarFSM(segments)


__all__ = [
    "validate_json_schema",
    "LiteralSegment",
    "TrieChoiceSegment",
    "GrammarFSM",
    "build_json_schema_fsm",
    "build_text_grammar_fsm",
]
