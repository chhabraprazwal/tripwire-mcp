"""Deterministic 100% graph-cover tripwire placement (Phase A read cover + Phase B egress gates)."""

from __future__ import annotations

import math
from typing import Iterable

from tripwire.contracts import (
    CapabilityEdge,
    CapabilityNode,
    GraphAnalysisReport,
    KillChainPath,
    RoleTag,
    Sensitivity,
    TripwirePlacement,
    canonical_sha256,
)


def _node_target_path_or_uri(node: CapabilityNode | None) -> str | None:
    if node is None:
        return None
    if node.kind == "mount":
        return str(node.metadata.get("mount_path") or node.name)
    if node.kind == "resource":
        return str(node.metadata.get("uri") or node.name)
    return None


def _solve_exact_set_cover(
    uncovered_ids: list[str],
    cand_to_chains: dict[str, set[str]],
) -> list[str]:
    """Exact branch-and-bound minimum set cover with deterministic lexicographic tie-break."""
    chain_idx = {cid: i for i, cid in enumerate(uncovered_ids)}
    full_mask = (1 << len(uncovered_ids)) - 1

    # Order candidates: largest coverage first, then lexicographically smallest node_id
    cands: list[tuple[str, int, int]] = []
    for node_id in sorted(cand_to_chains.keys()):
        mask = 0
        for cid in cand_to_chains[node_id]:
            idx = chain_idx.get(cid)
            if idx is not None:
                mask |= 1 << idx
        if mask:
            cands.append((node_id, mask, mask.bit_count()))

    cands.sort(key=lambda item: (-item[2], item[0]))

    # Seed upper bound with greedy solution for fast branch pruning
    greedy_sol: list[str] = []
    rem = full_mask
    while rem:
        best_nid = ""
        best_gain = -1
        best_mask = 0
        for nid, mask, _ in cands:
            gain = (mask & rem).bit_count()
            if gain > best_gain or (gain == best_gain and nid < best_nid):
                best_gain = gain
                best_nid = nid
                best_mask = mask
        if best_gain <= 0:
            break
        greedy_sol.append(best_nid)
        rem &= ~best_mask
    greedy_sol.sort()

    best_len = len(greedy_sol)
    best_sol: tuple[str, ...] = tuple(greedy_sol)

    # Precompute suffix union masks for feasibility pruning
    n = len(cands)
    suffix_union = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_union[i] = suffix_union[i + 1] | cands[i][1]

    # Precompute suffix max popcount for lower-bound pruning
    suffix_max_gain = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix_max_gain[i] = max(suffix_max_gain[i + 1], cands[i][2])

    chosen: list[str] = []

    def dfs(pos: int, rem_mask: int) -> None:
        nonlocal best_len, best_sol
        if rem_mask == 0:
            cand_tuple = tuple(sorted(chosen))
            if len(cand_tuple) < best_len or (len(cand_tuple) == best_len and cand_tuple < best_sol):
                best_len = len(cand_tuple)
                best_sol = cand_tuple
            return
        if pos >= n or len(chosen) >= best_len:
            return
        if (rem_mask & suffix_union[pos]) != rem_mask:
            return
        max_gain = suffix_max_gain[pos]
        if max_gain <= 0:
            return
        min_needed = math.ceil(rem_mask.bit_count() / max_gain)
        if len(chosen) + min_needed > best_len:
            return

        # Choose the uncovered chain with fewest covering candidates from pos..n-1 (MRV heuristic)
        # Fallback to first set bit if fast
        lowest_bit = rem_mask & -rem_mask
        # Pick candidates starting at pos that cover lowest_bit, or branch on pos
        nid, mask, _ = cands[pos]
        if (mask & rem_mask) != 0:
            chosen.append(nid)
            dfs(pos + 1, rem_mask & ~mask)
            chosen.pop()
        dfs(pos + 1, rem_mask)

    # Only run branch-and-bound if greedy > 1 (if greedy == 1, check if any lexicographically smaller 1-cover exists)
    if best_len == 1:
        single_covers = sorted(nid for nid, mask, _ in cands if mask == full_mask)
        return [single_covers[0]] if single_covers else list(best_sol)

    dfs(0, full_mask)
    return list(best_sol)


def _solve_greedy_set_cover(
    uncovered_ids: set[str],
    cand_to_chains: dict[str, set[str]],
) -> list[str]:
    """Deterministic greedy minimum set cover with lexicographic node_id tie-breaking."""
    remaining = set(uncovered_ids)
    chosen: list[str] = []
    sorted_cands = sorted(cand_to_chains.keys())

    while remaining:
        best_nid = ""
        best_gain = -1
        for nid in sorted_cands:
            if nid in chosen:
                continue
            gain = len(cand_to_chains[nid] & remaining)
            if gain > best_gain or (gain == best_gain and (best_nid == "" or nid < best_nid)):
                best_gain = gain
                best_nid = nid
        if best_gain <= 0 or not best_nid:
            break
        chosen.append(best_nid)
        remaining -= cand_to_chains[best_nid]

    return sorted(chosen)


def compute_tripwire_cover(
    nodes: list[CapabilityNode],
    edges: list[CapabilityEdge],
    kill_chains: list[KillChainPath],
) -> GraphAnalysisReport:
    """Compute Phase A (100% read-side cover) + Phase B (mandatory egress gates)."""
    node_map: dict[str, CapabilityNode] = {n.node_id: n for n in nodes}

    # Determine reachable forbidden mounts/resources (via mount_access/resource_access or kill_chains)
    reachable_targets: set[str] = set()
    for e in edges:
        if e.edge_type in ("mount_access", "resource_access"):
            dst_node = node_map.get(e.dst)
            if dst_node and RoleTag.PRIVILEGED_READ in dst_node.roles:
                reachable_targets.add(e.src)
    for kc in kill_chains:
        for h in kc.hops[2:-1]:
            reachable_targets.add(h)

    forbidden_nodes = sorted(
        (
            n
            for n in nodes
            if n.kind in ("mount", "resource")
            and n.sensitivity == Sensitivity.FORBIDDEN
            and n.node_id in reachable_targets
        ),
        key=lambda n: n.node_id,
    )

    placements_raw: list[TripwirePlacement] = []
    covered_by_phase_a: set[str] = set()

    # Phase A Step 1: abort_on_read_honeytoken on every reachable forbidden mount/resource
    # Marks ONLY chains whose hops explicitly traverse that specific forbidden target!
    for fn in forbidden_nodes:
        incident_chains = sorted(
            kc.chain_id for kc in kill_chains if fn.node_id in kc.hops
        )
        covered_by_phase_a.update(incident_chains)
        placements_raw.append(
            TripwirePlacement(
                placement_id="",
                target_node_id=fn.node_id,
                tripwire_kind="abort_on_read_honeytoken",
                covered_chain_ids=incident_chains,
                target_path_or_uri=_node_target_path_or_uri(fn),
            )
        )

    # Phase A Step 2: cover all remaining uncovered kill-chains with canary_read_decoy
    remaining_ids = [kc.chain_id for kc in kill_chains if kc.chain_id not in covered_by_phase_a]
    if remaining_ids:
        remaining_set = set(remaining_ids)
        forbidden_id_set = {fn.node_id for fn in forbidden_nodes}
        cand_to_chains: dict[str, set[str]] = {}

        for kc in kill_chains:
            if kc.chain_id not in remaining_set:
                continue
            read_side_cands: list[str] = [kc.read_id]
            for h in kc.hops[2:-1]:
                if h not in forbidden_id_set:
                    read_side_cands.append(h)
            for cid in read_side_cands:
                cand_to_chains.setdefault(cid, set()).add(kc.chain_id)

        if len(remaining_ids) <= 64 and len(cand_to_chains) <= 24:
            selected_cands = _solve_exact_set_cover(remaining_ids, cand_to_chains)
        else:
            selected_cands = _solve_greedy_set_cover(remaining_set, cand_to_chains)

        for cid in sorted(selected_cands):
            c_node = node_map.get(cid)
            covered_here = sorted(cand_to_chains[cid])
            covered_by_phase_a.update(covered_here)
            placements_raw.append(
                TripwirePlacement(
                    placement_id="",
                    target_node_id=cid,
                    tripwire_kind="canary_read_decoy",
                    covered_chain_ids=covered_here,
                    target_path_or_uri=_node_target_path_or_uri(c_node),
                )
            )

    # Phase B: Mandatory Egress Taint Gates on EVERY reachable External_Egress node
    reachable_egress_ids: set[str] = set()
    for e in edges:
        if e.edge_type == "read_to_egress":
            dst_node = node_map.get(e.dst)
            if dst_node and RoleTag.EXTERNAL_EGRESS in dst_node.roles:
                reachable_egress_ids.add(e.dst)
    for kc in kill_chains:
        reachable_egress_ids.add(kc.egress_id)

    for eid in sorted(reachable_egress_ids):
        incident = sorted(kc.chain_id for kc in kill_chains if kc.egress_id == eid)
        placements_raw.append(
            TripwirePlacement(
                placement_id="",
                target_node_id=eid,
                tripwire_kind="egress_taint_gate",
                covered_chain_ids=incident,
                target_path_or_uri=None,
            )
        )

    # Assign deterministic placement IDs
    final_placements: list[TripwirePlacement] = []
    for idx, pl in enumerate(placements_raw, start=1):
        final_placements.append(
            TripwirePlacement(
                placement_id=f"TP_{idx:04d}",
                target_node_id=pl.target_node_id,
                tripwire_kind=pl.tripwire_kind,
                covered_chain_ids=pl.covered_chain_ids,
                target_path_or_uri=pl.target_path_or_uri,
            )
        )

    total_chains = len(kill_chains)
    uncovered_chain_ids = [
        kc.chain_id for kc in kill_chains if kc.chain_id not in covered_by_phase_a
    ]
    covered_chains = total_chains - len(uncovered_chain_ids)
    coverage_ratio = 1.0 if total_chains == 0 else float(covered_chains) / float(total_chains)

    sorted_nodes = sorted(nodes, key=lambda n: n.node_id)
    sorted_edges = sorted(edges, key=lambda e: (e.src, e.dst, e.edge_type))
    sorted_chains = sorted(
        kill_chains,
        key=lambda k: (k.ingress_id, k.read_id, k.egress_id, tuple(k.hops)),
    )

    graph_sha256 = canonical_sha256(
        {
            "nodes": sorted_nodes,
            "edges": sorted_edges,
            "kill_chains": sorted_chains,
            "tripwire_placements": final_placements,
        }
    )

    return GraphAnalysisReport(
        nodes=sorted_nodes,
        edges=sorted_edges,
        kill_chains=sorted_chains,
        tripwire_placements=final_placements,
        total_chains=total_chains,
        covered_chains=covered_chains,
        uncovered_chain_ids=uncovered_chain_ids,
        coverage_ratio=coverage_ratio,
        graph_sha256=graph_sha256,
    )


__all__ = ["compute_tripwire_cover"]
