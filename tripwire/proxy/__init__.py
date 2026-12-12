"""R3 Encoding-Resilient MCP JSON-RPC & Egress Proxy."""

from tripwire.proxy.egress_proxy import EgressProxy
from tripwire.proxy.mcp_stdio_http import (
    LocalMCPHttpProxy,
    make_containment_error_response,
    process_jsonrpc_roundtrip,
    run_stdio_proxy_loop,
)
from tripwire.proxy.native_bridge import TripwireProxyNative, resolve_proxy_lib_path
from tripwire.proxy.normalizer import (
    extract_base64_decodes,
    extract_egress_payloads,
    extract_egress_payloads_detailed,
    extract_hex_decodes,
    extract_markdown_url_sinks,
    normalize_path_or_uri,
    normalize_stage0,
    url_decode_iterative,
)
from tripwire.proxy.taint import (
    SessionTaintState,
    derive_random_segment,
    extract_dynamic_secrets,
    make_registration,
    shannon_entropy,
)

__all__ = [
    "EgressProxy",
    "TripwireProxyNative",
    "resolve_proxy_lib_path",
    "LocalMCPHttpProxy",
    "make_containment_error_response",
    "process_jsonrpc_roundtrip",
    "run_stdio_proxy_loop",
    "SessionTaintState",
    "derive_random_segment",
    "extract_dynamic_secrets",
    "make_registration",
    "shannon_entropy",
    "normalize_stage0",
    "url_decode_iterative",
    "extract_hex_decodes",
    "extract_base64_decodes",
    "extract_markdown_url_sinks",
    "extract_egress_payloads",
    "extract_egress_payloads_detailed",
    "normalize_path_or_uri",
]
