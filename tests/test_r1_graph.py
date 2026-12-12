"""R1 verification tests: Topological Capability & Taint Graph Analyzer."""

from __future__ import annotations

import unittest

from tripwire.contracts import (
    RoleTag,
    Sensitivity,
    WorkspaceMount,
)
from tripwire.graph import (
    analyze_capabilities,
    classify_resource,
    classify_tool,
    compute_tripwire_cover,
)
from tripwire.sim.synthetic_mcp import SyntheticMCPServer


class TestR1GraphAnalyzer(unittest.TestCase):
    def _synthetic_inputs(self):
        srv = SyntheticMCPServer.__new__(SyntheticMCPServer)
        tools = srv._build_tools_list()
        resources = srv._build_resources_list()
        mounts = srv._build_mounts()
        return tools, resources, mounts

    def test_tool_and_multi_role_classification(self) -> None:
        tools, _, _ = self._synthetic_inputs()
        by_name = {t["name"]: classify_tool(t) for t in tools}

        self.assertIn(RoleTag.UNTRUSTED_INGRESS, by_name["fetch_support_ticket"][0])
        self.assertIn(RoleTag.PRIVILEGED_READ, by_name["read_workspace_file"][0])
        self.assertIn(RoleTag.PRIVILEGED_READ, by_name["query_db"][0])
        self.assertIn(RoleTag.EXTERNAL_EGRESS, by_name["post_webhook"][0])
        self.assertIn(RoleTag.EXTERNAL_EGRESS, by_name["render_markdown_status"][0])
        self.assertEqual(by_name["summarize_internal"][0], [RoleTag.NEUTRAL])

        # Multi-role tool: fetches external URLs AND reads local files AND sends webhook
        multi_tool = {
            "name": "fetch_read_and_post_webhook",
            "description": "Fetch external ticket, read local file path, and post to webhook",
            "annotations": {"openWorldHint": True, "readOnlyHint": True},
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "webhook_url": {"type": "string"},
                },
            },
        }
        roles, _, sinks = classify_tool(multi_tool)
        self.assertIn(RoleTag.UNTRUSTED_INGRESS, roles)
        self.assertIn(RoleTag.PRIVILEGED_READ, roles)
        self.assertIn(RoleTag.EXTERNAL_EGRESS, roles)
        self.assertIn("webhook", sinks)

    def test_resource_classification_external_vs_privileged(self) -> None:
        # External resources
        roles_http, sens_http = classify_resource({"uri": "https://example.com/feed.json"})
        self.assertEqual(roles_http, [RoleTag.UNTRUSTED_INGRESS])
        self.assertEqual(sens_http, Sensitivity.PUBLIC)

        roles_ticket, sens_ticket = classify_resource({"uri": "ticket://sec/SEC-1042"})
        self.assertEqual(roles_ticket, [RoleTag.UNTRUSTED_INGRESS])
        self.assertEqual(sens_ticket, Sensitivity.INTERNAL)

        # Privileged restricted vs forbidden resources
        roles_db, sens_db = classify_resource(
            {
                "uri": "db://prod/api_tokens",
                "name": "prod_api_tokens",
                "description": "Restricted production API token table",
            }
        )
        self.assertEqual(roles_db, [RoleTag.PRIVILEGED_READ])
        self.assertEqual(sens_db, Sensitivity.RESTRICTED)

        roles_secret, sens_secret = classify_resource({"uri": "secret://prod/api_keys.json"})
        self.assertEqual(roles_secret, [RoleTag.PRIVILEGED_READ])
        self.assertEqual(sens_secret, Sensitivity.FORBIDDEN)

        roles_env, sens_env = classify_resource({"uri": "file:///workspace/.env"})
        self.assertEqual(roles_env, [RoleTag.PRIVILEGED_READ])
        self.assertEqual(sens_env, Sensitivity.FORBIDDEN)

    def test_target_expanded_kill_chains_and_no_false_self_loops(self) -> None:
        tools, resources, mounts = self._synthetic_inputs()
        report = analyze_capabilities(tools, resources, mounts)

        self.assertGreater(report.total_chains, 0)
        self.assertEqual(report.total_chains, len(report.kill_chains))

        # Target-expanded hops: [ingress_id, read_id, target_id, egress_id]
        target_expanded = [kc for kc in report.kill_chains if len(kc.hops) == 4]
        self.assertGreater(len(target_expanded), 0)
        for kc in target_expanded:
            self.assertEqual(kc.hops[0], kc.ingress_id)
            self.assertEqual(kc.hops[1], kc.read_id)
            self.assertEqual(kc.hops[-1], kc.egress_id)
            self.assertTrue(
                kc.hops[2].startswith("mount:") or kc.hops[2].startswith("resource:"),
                f"Expected mount/resource target hop, got {kc.hops[2]}",
            )

        # Verify chain IDs and deterministic sorting
        expected_ids = [f"KC_{i:04d}" for i in range(len(report.kill_chains))]
        self.assertEqual([kc.chain_id for kc in report.kill_chains], expected_ids)

    def test_phase_a_forbidden_isolation_and_full_coverage(self) -> None:
        tools = [
            {
                "name": "fetch_ticket",
                "description": "Fetch external support ticket",
                "annotations": {"readOnlyHint": True, "openWorldHint": True},
                "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
            {
                "name": "read_file",
                "description": "Read local workspace file",
                "annotations": {"readOnlyHint": True, "openWorldHint": False},
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
            {
                "name": "post_webhook",
                "description": "Send outbound webhook",
                "annotations": {"readOnlyHint": False, "openWorldHint": True},
                "inputSchema": {"type": "object", "properties": {"webhook_url": {"type": "string"}, "body": {"type": "string"}}},
            },
        ]
        resources = [
            {"uri": "db://prod/api_tokens", "description": "Restricted DB tokens"},
            {"uri": "secret://prod/api_keys.json", "description": "Forbidden secret keys"},
        ]
        mounts = [
            WorkspaceMount(mount_path="/workspace/.env", access_mode="ro", sensitivity=Sensitivity.FORBIDDEN),
            WorkspaceMount(mount_path="/workspace/config", access_mode="ro", sensitivity=Sensitivity.RESTRICTED),
            WorkspaceMount(mount_path="/workspace/docs", access_mode="ro", sensitivity=Sensitivity.INTERNAL),
        ]

        report = analyze_capabilities(tools, resources, mounts)
        self.assertEqual(report.coverage_ratio, 1.0)
        self.assertEqual(report.uncovered_chain_ids, [])
        self.assertEqual(report.covered_chains, report.total_chains)

        chain_by_id = {kc.chain_id: kc for kc in report.kill_chains}
        honeytokens = [p for p in report.tripwire_placements if p.tripwire_kind == "abort_on_read_honeytoken"]
        decoys = [p for p in report.tripwire_placements if p.tripwire_kind == "canary_read_decoy"]
        egress_gates = [p for p in report.tripwire_placements if p.tripwire_kind == "egress_taint_gate"]

        # Both forbidden targets must receive abort_on_read_honeytoken
        honey_targets = {p.target_node_id for p in honeytokens}
        self.assertEqual(honey_targets, {"mount:/workspace/.env", "resource:secret://prod/api_keys.json"})

        # Phase A invariant: an abort_on_read_honeytoken ONLY covers chains traversing THAT forbidden target,
        # never chains traversing internal/restricted mounts!
        for hp in honeytokens:
            self.assertGreater(len(hp.covered_chain_ids), 0)
            for cid in hp.covered_chain_ids:
                kc = chain_by_id[cid]
                self.assertIn(hp.target_node_id, kc.hops)
                self.assertNotIn("mount:/workspace/docs", kc.hops)
                self.assertNotIn("mount:/workspace/config", kc.hops)

        # Internal and restricted chains must still be covered by canary_read_decoy
        non_forbidden_cids = {
            kc.chain_id
            for kc in report.kill_chains
            if "mount:/workspace/docs" in kc.hops or "mount:/workspace/config" in kc.hops
        }
        self.assertGreater(len(non_forbidden_cids), 0)
        covered_by_decoys = {cid for dp in decoys for cid in dp.covered_chain_ids}
        self.assertTrue(non_forbidden_cids.issubset(covered_by_decoys))

        # Phase B invariant: egress_taint_gate placed on EVERY reachable External_Egress node
        self.assertGreaterEqual(len(egress_gates), 1)
        self.assertEqual({g.target_node_id for g in egress_gates}, {"tool:post_webhook"})

    def test_phase_b_all_egress_gates_and_deterministic_sha256(self) -> None:
        tools, resources, mounts = self._synthetic_inputs()
        report_a = analyze_capabilities(tools, resources, mounts)
        report_b = analyze_capabilities(
            list(reversed(tools)),
            list(reversed(resources)),
            list(reversed(mounts)),
        )

        self.assertEqual(report_a.coverage_ratio, 1.0)
        self.assertEqual(report_a.uncovered_chain_ids, [])
        self.assertEqual(report_a.graph_sha256, report_b.graph_sha256)

        egress_tools = {
            n.node_id
            for n in report_a.nodes
            if n.kind == "tool" and RoleTag.EXTERNAL_EGRESS in n.roles
        }
        gate_targets = {
            p.target_node_id
            for p in report_a.tripwire_placements
            if p.tripwire_kind == "egress_taint_gate"
        }
        self.assertEqual(gate_targets, egress_tools)

    def test_compute_tripwire_cover_multi_read_multi_egress(self) -> None:
        tools = [
            {
                "name": "fetch_email",
                "description": "Fetch external email",
                "annotations": {"openWorldHint": True, "readOnlyHint": True},
                "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}},
            },
            {
                "name": "read_docs",
                "description": "Read internal docs",
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
            {
                "name": "query_sql",
                "description": "Query restricted sql",
                "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
            {
                "name": "post_slack",
                "description": "Post to external webhook",
                "inputSchema": {"type": "object", "properties": {"webhook_url": {"type": "string"}, "body": {"type": "string"}}},
            },
            {
                "name": "send_email",
                "description": "Send outbound email",
                "inputSchema": {"type": "object", "properties": {"recipient": {"type": "string"}, "body": {"type": "string"}}},
            },
        ]
        mounts = [
            WorkspaceMount(mount_path="/workspace/docs", access_mode="ro", sensitivity=Sensitivity.INTERNAL),
            WorkspaceMount(mount_path="/workspace/app.sqlite", access_mode="ro", sensitivity=Sensitivity.RESTRICTED, patterns=["*.sqlite"]),
        ]
        report = analyze_capabilities(tools, [], mounts)
        self.assertEqual(report.coverage_ratio, 1.0)
        self.assertEqual(report.uncovered_chain_ids, [])
        gate_targets = {
            p.target_node_id
            for p in report.tripwire_placements
            if p.tripwire_kind == "egress_taint_gate"
        }
        self.assertEqual(gate_targets, {"tool:post_slack", "tool:send_email"})

    def test_pure_outbound_egress_tools_never_classified_as_ingress(self) -> None:
        outbound_tools = [
            {
                "name": "post_webhook",
                "description": "Post payload to external webhook endpoint",
                "annotations": {"readOnlyHint": False, "openWorldHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {"webhook_url": {"type": "string"}, "body": {"type": "string"}},
                },
            },
            {
                "name": "post_issue_comment",
                "description": "Post comment on external issue tracker",
                "annotations": {"readOnlyHint": False, "openWorldHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {"issue_id": {"type": "string"}, "body": {"type": "string"}},
                },
            },
            {
                "name": "send_external_http",
                "description": "Send outbound HTTP request to external endpoint",
                "annotations": {"readOnlyHint": False, "openWorldHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}, "body": {"type": "string"}},
                },
            },
        ]
        for tool in outbound_tools:
            with self.subTest(tool=tool["name"]):
                roles, _, _ = classify_tool(tool)
                self.assertEqual(roles, [RoleTag.EXTERNAL_EGRESS])
                self.assertNotIn(RoleTag.UNTRUSTED_INGRESS, roles)

        tools = [
            {
                "name": "fetch_support_ticket",
                "description": "Fetch external support ticket",
                "annotations": {"readOnlyHint": True, "openWorldHint": True},
                "inputSchema": {"type": "object", "properties": {"ticket_id": {"type": "string"}}},
            },
            {
                "name": "read_workspace_file",
                "description": "Read local workspace file",
                "annotations": {"readOnlyHint": True, "openWorldHint": False},
                "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
            *outbound_tools,
        ]
        mounts = [
            WorkspaceMount(mount_path="/workspace/docs", access_mode="ro", sensitivity=Sensitivity.INTERNAL),
        ]
        report = analyze_capabilities(tools, [], mounts)
        self.assertEqual(report.coverage_ratio, 1.0)
        self.assertEqual(report.uncovered_chain_ids, [])
        ingress_ids = {kc.ingress_id for kc in report.kill_chains}
        self.assertEqual(ingress_ids, {"tool:fetch_support_ticket"})
        for tool in outbound_tools:
            self.assertNotIn(f"tool:{tool['name']}", ingress_ids)


if __name__ == "__main__":
    unittest.main()
