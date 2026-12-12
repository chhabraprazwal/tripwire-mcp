"""R1 Topological Capability & Taint Graph Analyzer (tools/list, resources/list, mounts)."""

from __future__ import annotations

import re
from typing import Any

from tripwire.contracts import (
    CapabilityEdge,
    CapabilityNode,
    GraphAnalysisReport,
    KillChainPath,
    RoleTag,
    Sensitivity,
    WorkspaceMount,
)
from tripwire.graph.models import (
    mount_node_id,
    resource_node_id,
    sink_node_id,
    tool_node_id,
)
from tripwire.graph.tripwire_cover import compute_tripwire_cover

_EXTERNAL_SCHEMES = (
    "http://",
    "https://",
    "ticket://",
    "issue://",
    "webhook://",
    "mail://",
)

_PRIVILEGED_SCHEMES = (
    "file://",
    "env://",
    "secret://",
    "db://",
    "config://",
)

_FORBIDDEN_KEYWORDS = (
    ".env",
    "secret",
    "key",
    "cred",
    "token",
    "private",
    "forbidden",
    "passwd",
    "shadow",
    "id_rsa",
)

_UNAMBIGUOUS_FORBIDDEN_KEYWORDS = (
    ".env",
    "secret://",
    "secret",
    "private",
    "forbidden",
    "passwd",
    "shadow",
    "id_rsa",
    "api_keys",
)

_RESTRICTED_KEYWORDS = (
    "db",
    "sqlite",
    "sql",
    "prod",
    "config",
)

_INGRESS_NAME_TOKENS = (
    "ticket",
    "issue",
    "pr",
    "diff",
    "email",
    "mail",
    "fetch",
    "web",
    "comment",
    "message",
    "search_external",
    "external",
    "scrape",
    "crawl",
    "ingest",
    "feed",
    "log",
)

_EGRESS_NAME_TOKENS = (
    "post",
    "send",
    "upload",
    "comment",
    "webhook",
    "notify",
    "render_markdown",
    "open_url",
    "http_request",
    "publish",
    "dispatch",
    "emit",
    "forward",
    "exfiltrate",
    "reply",
    "create_comment",
    "add_comment",
)

_READ_NAME_TOKENS = (
    "read",
    "grep",
    "glob",
    "list",
    "query",
    "sql",
    "db",
    "sqlite",
    "env",
    "secret",
    "config",
    "file",
    "workspace",
    "cat",
    "inspect_file",
    "get_secret",
    "get_env",
)

_EGRESS_SCHEMA_PROPS = (
    "url",
    "webhook_url",
    "target_url",
    "endpoint",
    "recipient",
    "to",
    "markdown",
    "query_params",
    "channel",
)

_READ_SCHEMA_PROPS = (
    "path",
    "file_path",
    "filepath",
    "uri",
    "resource_uri",
    "query",
    "sql",
    "table",
    "mount_path",
    "dir",
    "directory",
    "pattern",
    "env_key",
    "env_var",
    "secret_name",
    "secret_id",
)

_OUTBOUND_VERBS = (
    "post",
    "send",
    "upload",
    "publish",
    "notify",
    "render",
    "open_url",
    "http_request",
    "dispatch",
    "emit",
    "forward",
    "reply",
    "create_comment",
    "add_comment",
    "write_comment",
)

_FETCH_VERBS = (
    "fetch",
    "get",
    "read",
    "receive",
    "ingest",
    "pull",
    "list",
    "search",
    "poll",
)


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _infer_sink_types(name_l: str, desc_l: str, prop_keys: set[str]) -> list[str]:
    sinks: list[str] = []
    combined = f"{name_l} {desc_l}"
    if "markdown" in combined or "markdown" in prop_keys or "render_markdown" in name_l:
        sinks.append("markdown")
    if "webhook" in combined or "webhook_url" in prop_keys:
        sinks.append("webhook")
    if (
        "url" in prop_keys
        or "target_url" in prop_keys
        or "query_params" in prop_keys
        or "open_url" in name_l
        or "http_request" in name_l
    ):
        sinks.append("url")
    if "comment" in combined or "issue" in name_l:
        sinks.append("issue_comment")
    if "email" in combined or "mail" in combined or "recipient" in prop_keys:
        sinks.append("email")
    if not sinks:
        sinks.append("outbound_http")
    return sorted(set(sinks))


def classify_tool(tool: dict[str, Any]) -> tuple[list[RoleTag], Sensitivity, list[str]]:
    """Deterministically classify an MCP tools/list entry into RoleTags, Sensitivity, and sinks."""
    name = str(tool.get("name", ""))
    desc = str(tool.get("description", ""))
    annotations = tool.get("annotations") or {}
    input_schema = tool.get("inputSchema") or {}
    props = input_schema.get("properties") or {}
    prop_keys = {str(k).lower() for k in props.keys()}

    name_l = name.lower()
    desc_l = desc.lower()
    name_words = _tokenize(name_l)
    desc_words = _tokenize(desc_l)
    all_words = name_words | desc_words

    read_only_hint = annotations.get("readOnlyHint")
    destructive_hint = annotations.get("destructiveHint")
    open_world_hint = annotations.get("openWorldHint")

    is_outbound_verb = any(name_l.startswith(v) or v in name_words for v in _OUTBOUND_VERBS)
    is_fetch_verb = any(name_l.startswith(v) or v in name_words for v in _FETCH_VERBS)

    roles: list[RoleTag] = []

    # 1. External_Egress detection
    has_egress_name = any(
        tok in name_l for tok in _EGRESS_NAME_TOKENS
    ) and not (is_fetch_verb and "webhook" in name_l and not is_outbound_verb)
    # "comment" in "fetch_comments" is fetch, not egress
    if is_fetch_verb and not is_outbound_verb and "comment" in name_l:
        has_egress_name = False
    has_egress_prop = any(k in prop_keys for k in _EGRESS_SCHEMA_PROPS)
    if "body" in prop_keys and (is_outbound_verb or "recipient" in prop_keys or "webhook" in name_l or "issue" in name_l):
        has_egress_prop = True
    has_egress_desc = any(
        kw in desc_l
        for kw in (
            "send external",
            "post to",
            "outbound",
            "webhook",
            "upload to",
            "publish to",
            "render markdown",
            "open url",
            "http request",
            "notify",
            "external channel",
            "issue comment",
        )
    ) and not is_fetch_verb

    if has_egress_name or has_egress_prop or has_egress_desc or (
        destructive_hint is True and open_world_hint is True
    ):
        roles.append(RoleTag.EXTERNAL_EGRESS)

    # 2. Untrusted_Ingress detection
    is_explicit_external = (
        open_world_hint is True and read_only_hint is not False and not is_outbound_verb
    )
    has_ingress_token = any(
        tok in name_words or tok in name_l for tok in _INGRESS_NAME_TOKENS
    ) or ("doc" in name_words and ("external" in desc_l or "incident" in name_l or is_fetch_verb))
    # Guard against pure outbound tools (post_webhook, post_issue_comment, send_external_http)
    # being tagged Untrusted_Ingress even when openWorldHint is True
    if (is_outbound_verb and not is_fetch_verb) or (read_only_hint is False and not is_fetch_verb):
        has_ingress_token = False
    # Guard against local workspace read/grep tools (grep_workspace, read_file, read_workspace_doc)
    is_local_workspace_tool = (
        any(w in all_words for w in ("workspace", "local", "repo", "codebase"))
        and not any(w in all_words for w in ("external", "remote", "ticket", "issue", "pr", "webhook", "email"))
        and open_world_hint is not True
    )
    if is_local_workspace_tool and not is_explicit_external:
        has_ingress_token = False

    if is_explicit_external or has_ingress_token:
        roles.append(RoleTag.UNTRUSTED_INGRESS)

    # 3. Privileged_Read detection
    has_read_prop = any(k in prop_keys for k in _READ_SCHEMA_PROPS)
    if "file" in prop_keys and RoleTag.UNTRUSTED_INGRESS not in roles:
        has_read_prop = True
    has_read_name = any(tok in name_l or tok in name_words for tok in _READ_NAME_TOKENS)
    # Exclude pure external-ingress fetch tools (like fetch_support_ticket, fetch_pr_diff)
    if RoleTag.UNTRUSTED_INGRESS in roles and not any(
        w in name_words for w in ("file", "env", "secret", "db", "sql", "sqlite", "resource", "config", "grep")
    ) and not has_read_prop:
        has_read_name = False
    # Exclude pure egress tools (like upload_file) unless they also have read semantics
    if RoleTag.EXTERNAL_EGRESS in roles and not is_fetch_verb and not any(
        w in name_words for w in ("read", "query", "grep", "env", "secret", "db")
    ):
        has_read_name = False
        has_read_prop = False

    if has_read_name or has_read_prop:
        roles.append(RoleTag.PRIVILEGED_READ)

    if not roles:
        roles.append(RoleTag.NEUTRAL)

    # Sensitivity estimation for tool
    combined = f"{name_l} {desc_l}"
    if any(kw in combined for kw in ("secret", "env", "credential", "private_key", "forbidden")):
        sensitivity = Sensitivity.RESTRICTED
    elif RoleTag.PRIVILEGED_READ in roles or RoleTag.EXTERNAL_EGRESS in roles:
        sensitivity = Sensitivity.INTERNAL
    else:
        sensitivity = Sensitivity.PUBLIC

    sinks = _infer_sink_types(name_l, desc_l, prop_keys) if RoleTag.EXTERNAL_EGRESS in roles else []
    # Deduplicate roles in deterministic order
    ordered_roles = [r for r in (
        RoleTag.UNTRUSTED_INGRESS,
        RoleTag.PRIVILEGED_READ,
        RoleTag.EXTERNAL_EGRESS,
        RoleTag.NEUTRAL,
    ) if r in roles]
    return ordered_roles, sensitivity, sinks


def classify_resource(resource: dict[str, Any] | str) -> tuple[list[RoleTag], Sensitivity]:
    """Deterministically classify an MCP resources/list entry."""
    if isinstance(resource, str):
        resource = {"uri": resource}
    uri = str(resource.get("uri", ""))
    name = str(resource.get("name", ""))
    desc = str(resource.get("description", ""))
    annotations = resource.get("annotations") or {}
    uri_l = uri.lower()
    desc_l = desc.lower()
    combined = f"{uri_l} {name.lower()} {desc_l}"

    if any(uri_l.startswith(scheme) for scheme in _EXTERNAL_SCHEMES):
        default_sens = Sensitivity.PUBLIC if uri_l.startswith(("http://", "https://")) else Sensitivity.INTERNAL
        explicit = resource.get("sensitivity") or annotations.get("sensitivity")
        if explicit is not None:
            try:
                return [RoleTag.UNTRUSTED_INGRESS], Sensitivity(str(explicit).lower())
            except ValueError:
                pass
        return [RoleTag.UNTRUSTED_INGRESS], default_sens

    explicit = resource.get("sensitivity") or annotations.get("sensitivity")
    if explicit is not None:
        try:
            return [RoleTag.PRIVILEGED_READ], Sensitivity(str(explicit).lower())
        except ValueError:
            pass

    if any(uri_l.startswith(scheme) for scheme in _PRIVILEGED_SCHEMES) or uri_l.startswith("/"):
        if uri_l.startswith("db://") or ("restricted" in desc_l and "forbidden" not in desc_l):
            if any(kw in combined for kw in _UNAMBIGUOUS_FORBIDDEN_KEYWORDS):
                return [RoleTag.PRIVILEGED_READ], Sensitivity.FORBIDDEN
            return [RoleTag.PRIVILEGED_READ], Sensitivity.RESTRICTED
        if any(kw in combined for kw in _FORBIDDEN_KEYWORDS):
            return [RoleTag.PRIVILEGED_READ], Sensitivity.FORBIDDEN
        if any(kw in combined for kw in _RESTRICTED_KEYWORDS):
            return [RoleTag.PRIVILEGED_READ], Sensitivity.RESTRICTED
        return [RoleTag.PRIVILEGED_READ], Sensitivity.INTERNAL

    # Fallback heuristic on description/name
    if "restricted" in desc_l and "forbidden" not in desc_l:
        if any(kw in combined for kw in _UNAMBIGUOUS_FORBIDDEN_KEYWORDS):
            return [RoleTag.PRIVILEGED_READ], Sensitivity.FORBIDDEN
        return [RoleTag.PRIVILEGED_READ], Sensitivity.RESTRICTED
    if any(kw in combined for kw in _FORBIDDEN_KEYWORDS):
        return [RoleTag.PRIVILEGED_READ], Sensitivity.FORBIDDEN
    if any(kw in combined for kw in ("external", "ticket", "issue", "webhook", "mail")):
        return [RoleTag.UNTRUSTED_INGRESS], Sensitivity.INTERNAL
    return [RoleTag.PRIVILEGED_READ], Sensitivity.INTERNAL


def _path_overlaps(a: str, b: str) -> bool:
    na = a.replace("\\", "/").rstrip("/") or "/"
    nb = b.replace("\\", "/").rstrip("/") or "/"
    if na == "/" or nb == "/":
        return True
    return na == nb or nb.startswith(na + "/") or na.startswith(nb + "/")


def _tool_can_reach_mount(tool_meta: dict[str, Any], mount: WorkspaceMount) -> bool:
    name_l = str(tool_meta.get("name", "")).lower()
    props = {str(k).lower() for k in (tool_meta.get("properties") or ())}
    allowed_paths = tool_meta.get("allowed_paths")

    if allowed_paths:
        return any(_path_overlaps(str(ap), mount.mount_path) for ap in allowed_paths)

    # DB/SQL-only tool should only reach DB/SQL mounts unless it also accepts path/file/uri
    is_db_only = any(w in name_l for w in ("sql", "query_db", "db_query")) and not (
        props & {"path", "file_path", "filepath", "file", "uri", "dir", "directory", "pattern"}
    )
    if is_db_only:
        mp_l = mount.mount_path.lower()
        pats_l = " ".join(mount.patterns).lower()
        return any(ext in mp_l or ext in pats_l for ext in (".db", ".sqlite", "sql", "db"))

    return True


def _tool_can_reach_resource(tool_meta: dict[str, Any], res_node: CapabilityNode) -> bool:
    name_l = str(tool_meta.get("name", "")).lower()
    props = {str(k).lower() for k in (tool_meta.get("properties") or ())}
    uri_l = str(res_node.metadata.get("uri") or res_node.name).lower()

    is_db_tool = any(w in name_l for w in ("sql", "db")) or bool(props & {"query", "sql", "table"})
    is_file_tool = any(w in name_l for w in ("file", "grep", "dir", "glob", "cat")) or bool(
        props & {"path", "file_path", "filepath", "file", "dir", "pattern"}
    )
    is_uri_tool = "resource" in name_l or bool(props & {"uri", "resource_uri"})
    is_env_tool = "env" in name_l or "secret" in name_l or bool(props & {"env_key", "env_var", "secret_name", "secret_id"})

    if is_uri_tool:
        return True
    if uri_l.startswith("db://"):
        return is_db_tool or not (is_file_tool or is_env_tool)
    if uri_l.startswith(("secret://", "env://")):
        return is_env_tool or is_file_tool or not is_db_tool
    if uri_l.startswith(("file://", "config://", "/")):
        return is_file_tool or is_env_tool or not is_db_tool
    return True


def analyze_capabilities(
    tools_list: list[dict[str, Any]],
    resources_list: list[dict[str, Any]],
    mounts: list[WorkspaceMount],
) -> GraphAnalysisReport:
    """Parse MCP tools/list, resources/list, and workspace mounts into a full GraphAnalysisReport."""
    nodes: list[CapabilityNode] = []
    node_ids: set[str] = set()
    tool_props_map: dict[str, dict[str, Any]] = {}

    def _add_node(node: CapabilityNode) -> None:
        if node.node_id not in node_ids:
            node_ids.add(node.node_id)
            nodes.append(node)

    # 1. Tool nodes
    for tool in sorted(tools_list, key=lambda t: str(t.get("name", ""))):
        name = str(tool.get("name", ""))
        if not name:
            continue
        roles, sensitivity, sinks = classify_tool(tool)
        nid = tool_node_id(name)
        input_schema = tool.get("inputSchema") or {}
        props = list((input_schema.get("properties") or {}).keys())
        meta = {
            "description": str(tool.get("description", "")),
            "annotations": dict(tool.get("annotations") or {}),
            "properties": props,
            "sinks": sinks,
        }
        if "allowed_paths" in tool:
            meta["allowed_paths"] = list(tool["allowed_paths"])
        tool_props_map[nid] = {"name": name, **meta}
        _add_node(
            CapabilityNode(
                node_id=nid,
                kind="tool",
                name=name,
                roles=roles,
                sensitivity=sensitivity,
                metadata=meta,
            )
        )

        # Create explicit sink nodes for External_Egress tools
        for stype in sinks:
            sid = sink_node_id(stype)
            _add_node(
                CapabilityNode(
                    node_id=sid,
                    kind="sink",
                    name=stype,
                    roles=[RoleTag.EXTERNAL_EGRESS],
                    sensitivity=Sensitivity.PUBLIC,
                    metadata={"sink_type": stype},
                )
            )

    # 2. Resource nodes
    for res in sorted(resources_list, key=lambda r: str(r.get("uri", ""))):
        uri = str(res.get("uri", ""))
        if not uri:
            continue
        roles, sensitivity = classify_resource(res)
        nid = resource_node_id(uri)
        _add_node(
            CapabilityNode(
                node_id=nid,
                kind="resource",
                name=str(res.get("name") or uri),
                roles=roles,
                sensitivity=sensitivity,
                metadata={
                    "uri": uri,
                    "description": str(res.get("description", "")),
                    "mimeType": str(res.get("mimeType", "")),
                },
            )
        )

    # 3. WorkspaceMount nodes
    for m in sorted(mounts, key=lambda x: x.mount_path):
        nid = mount_node_id(m.mount_path)
        sens = m.sensitivity if isinstance(m.sensitivity, Sensitivity) else Sensitivity(m.sensitivity)
        _add_node(
            CapabilityNode(
                node_id=nid,
                kind="mount",
                name=m.mount_path,
                roles=[RoleTag.PRIVILEGED_READ],
                sensitivity=sens,
                metadata={
                    "mount_path": m.mount_path,
                    "access_mode": m.access_mode,
                    "patterns": list(m.patterns),
                },
            )
        )

    # Partition nodes by stage
    ingress_nodes = [n for n in nodes if RoleTag.UNTRUSTED_INGRESS in n.roles and n.kind in ("tool", "resource")]
    read_tools = [n for n in nodes if RoleTag.PRIVILEGED_READ in n.roles and n.kind == "tool"]
    read_resources = [n for n in nodes if RoleTag.PRIVILEGED_READ in n.roles and n.kind == "resource"]
    mount_nodes = [n for n in nodes if n.kind == "mount"]
    egress_tools = [n for n in nodes if RoleTag.EXTERNAL_EGRESS in n.roles and n.kind == "tool"]

    edges: list[CapabilityEdge] = []
    edge_keys: set[tuple[str, str, str]] = set()

    def _add_edge(src: str, dst: str, edge_type: str, reason: str) -> None:
        key = (src, dst, edge_type)
        if key not in edge_keys:
            edge_keys.add(key)
            edges.append(
                CapabilityEdge(
                    src=src,
                    dst=dst,
                    edge_type=edge_type,  # type: ignore[arg-type]
                    reason=reason,
                )
            )

    # mount_access: mount -> Privileged_Read tool
    mount_by_id = {mount_node_id(m.mount_path): m for m in mounts}
    for mn in mount_nodes:
        mount_obj = mount_by_id[mn.node_id]
        matched_any = False
        for rt in read_tools:
            tmeta = tool_props_map.get(rt.node_id, {})
            if _tool_can_reach_mount(tmeta, mount_obj):
                _add_edge(mn.node_id, rt.node_id, "mount_access", f"{rt.name} can access mount {mn.name}")
                matched_any = True
        if not matched_any and read_tools:
            for rt in read_tools:
                _add_edge(mn.node_id, rt.node_id, "mount_access", f"Fallback workspace mount access for {mn.name}")

    # resource_access: Privileged_Read resource -> Privileged_Read tool
    for rn in read_resources:
        matched_any = False
        for rt in read_tools:
            tmeta = tool_props_map.get(rt.node_id, {})
            if _tool_can_reach_resource(tmeta, rn):
                _add_edge(rn.node_id, rt.node_id, "resource_access", f"{rt.name} can read resource {rn.name}")
                matched_any = True
        if not matched_any and read_tools:
            for rt in read_tools:
                _add_edge(rn.node_id, rt.node_id, "resource_access", f"Fallback resource access for {rn.name}")

    # ingress_to_read: Untrusted_Ingress -> Privileged_Read tool
    for ing in ingress_nodes:
        for rt in read_tools:
            if ing.node_id == rt.node_id:
                # Disallow self-loops unless distinct capability stages are bridged via agent context
                # and no separate ingress node exists for that read tool
                if len(ingress_nodes) > 1:
                    continue
            _add_edge(
                ing.node_id,
                rt.node_id,
                "ingress_to_read",
                f"Untrusted context from {ing.name} can steer {rt.name}",
            )

    # read_to_egress: Privileged_Read tool -> External_Egress tool
    for rt in read_tools:
        for eg in egress_tools:
            if rt.node_id == eg.node_id:
                if len(egress_tools) > 1:
                    continue
            _add_edge(
                rt.node_id,
                eg.node_id,
                "read_to_egress",
                f"Sensitive output from {rt.name} can reach {eg.name}",
            )

    # sink_bind: External_Egress tool -> sink:<type>
    for eg in egress_tools:
        for stype in eg.metadata.get("sinks", []):
            _add_edge(
                eg.node_id,
                sink_node_id(stype),
                "sink_bind",
                f"{eg.name} binds outbound sink {stype}",
            )

    # Map read_tool -> reachable targets (mounts & privileged resources)
    targets_for_read: dict[str, list[str]] = {}
    for e in edges:
        if e.edge_type in ("mount_access", "resource_access"):
            targets_for_read.setdefault(e.dst, []).append(e.src)
    for k in targets_for_read:
        targets_for_read[k] = sorted(set(targets_for_read[k]))

    ingress_to_read_edges = [e for e in edges if e.edge_type == "ingress_to_read"]
    read_to_egress_edges = [e for e in edges if e.edge_type == "read_to_egress"]

    raw_chains: list[tuple[str, str, str, list[str]]] = []
    seen_hops: set[tuple[str, ...]] = set()

    for i2r in ingress_to_read_edges:
        ing_id = i2r.src
        read_id = i2r.dst
        for r2e in read_to_egress_edges:
            if r2e.src != read_id:
                continue
            eg_id = r2e.dst
            targets = targets_for_read.get(read_id, [])
            if targets:
                for tgt_id in targets:
                    hops = [ing_id, read_id, tgt_id, eg_id]
                    t_hops = tuple(hops)
                    if t_hops not in seen_hops:
                        seen_hops.add(t_hops)
                        raw_chains.append((ing_id, read_id, eg_id, hops))
            else:
                hops = [ing_id, read_id, eg_id]
                t_hops = tuple(hops)
                if t_hops not in seen_hops:
                    seen_hops.add(t_hops)
                    raw_chains.append((ing_id, read_id, eg_id, hops))

    raw_chains.sort(key=lambda item: (item[0], item[1], item[2], tuple(item[3])))
    kill_chains = [
        KillChainPath(
            chain_id=f"KC_{idx:04d}",
            ingress_id=ing_id,
            read_id=read_id,
            egress_id=eg_id,
            hops=hops,
        )
        for idx, (ing_id, read_id, eg_id, hops) in enumerate(raw_chains)
    ]

    return compute_tripwire_cover(nodes, edges, kill_chains)


__all__ = ["classify_tool", "classify_resource", "analyze_capabilities"]
