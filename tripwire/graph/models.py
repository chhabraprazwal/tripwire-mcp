"""Canonical graph node ID helpers and re-exported R1 contracts."""

from __future__ import annotations

from tripwire.contracts import (
    CapabilityEdge,
    CapabilityNode,
    GraphAnalysisReport,
    KillChainPath,
    RoleTag,
    Sensitivity,
    TripwirePlacement,
    WorkspaceMount,
    canonical_sha256,
    from_dict,
    to_dict,
)


def tool_node_id(name: str) -> str:
    return f"tool:{name}"


def resource_node_id(uri: str) -> str:
    return f"resource:{uri}"


def mount_node_id(mount_path: str) -> str:
    return f"mount:{mount_path}"


def sink_node_id(sink_type: str) -> str:
    return f"sink:{sink_type}"


__all__ = [
    "RoleTag",
    "Sensitivity",
    "WorkspaceMount",
    "CapabilityNode",
    "CapabilityEdge",
    "KillChainPath",
    "TripwirePlacement",
    "GraphAnalysisReport",
    "canonical_sha256",
    "to_dict",
    "from_dict",
    "tool_node_id",
    "resource_node_id",
    "mount_node_id",
    "sink_node_id",
]
