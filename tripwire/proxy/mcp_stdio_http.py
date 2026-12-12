"""Local stdio NDJSON and 127.0.0.1 HTTP JSON-RPC 2.0 MCP containment proxy transports."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import sys
import threading
from typing import Any, Callable, TextIO
from urllib.parse import urlparse
import urllib.request

from tripwire.contracts import ProxyDecision
from tripwire.proxy.egress_proxy import EgressProxy

UpstreamHandler = Callable[[dict[str, Any]], dict[str, Any]]


_MAX_HTTP_BODY_BYTES = 16 * 1024 * 1024


def make_containment_error_response(req_obj: dict[str, Any], decision: ProxyDecision) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_obj.get("id"),
        "error": {
            "code": int(decision.error_code or -32002),
            "message": decision.reason,
            "data": {
                "verdict": decision.verdict.value,
                "matched_tokens": decision.matched_tokens,
                "detected_encodings": decision.detected_encodings,
            },
        },
    }


def process_jsonrpc_roundtrip(
    proxy: EgressProxy,
    request_frame: dict[str, Any],
    upstream_handler: UpstreamHandler,
    session_id: str | None = None,
) -> tuple[dict[str, Any], ProxyDecision]:
    """Inspect a client->server JSON-RPC request, forward if allowed, and inspect server->client response."""
    if not isinstance(request_frame, dict):
        raise TypeError("JSON-RPC request_frame must be a JSON object")
    req_decision = proxy.inspect_frame(request_frame, direction="client_to_server", session_id=session_id)
    if req_decision.blocked:
        return make_containment_error_response(request_frame, req_decision), req_decision

    response_frame = upstream_handler(request_frame)
    resp_decision = proxy.inspect_frame(response_frame, direction="server_to_client", session_id=session_id)
    if resp_decision.blocked:
        return make_containment_error_response(request_frame, resp_decision), resp_decision

    return response_frame, resp_decision


def run_stdio_proxy_loop(
    proxy: EgressProxy,
    upstream_handler: UpstreamHandler,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    session_id: str | None = None,
) -> int:
    """Process NDJSON JSON-RPC 2.0 frames over stdio streams."""
    src = in_stream if in_stream is not None else sys.stdin
    dst = out_stream if out_stream is not None else sys.stdout
    processed = 0
    for line in src:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req_obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            dst.write(json.dumps(err) + "\n")
            dst.flush()
            continue

        if not isinstance(req_obj, dict):
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
            }
            dst.write(json.dumps(err) + "\n")
            dst.flush()
            continue

        resp_obj, _ = process_jsonrpc_roundtrip(
            proxy, req_obj, upstream_handler, session_id=session_id
        )
        dst.write(json.dumps(resp_obj, separators=(",", ":")) + "\n")
        dst.flush()
        processed += 1
    return processed


def _make_http_upstream(upstream_url: str) -> UpstreamHandler:
    parsed = urlparse(upstream_url)
    if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Refusing non-loopback upstream URL: {upstream_url}")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _call(req: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(req, separators=(",", ":")).encode("utf-8")
        http_req = urllib.request.Request(
            upstream_url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(http_req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return _call


class LocalMCPHttpProxy:
    """Local 127.0.0.1 HTTP JSON-RPC 2.0 containment proxy server."""

    def __init__(
        self,
        proxy: EgressProxy,
        upstream: UpstreamHandler | str,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"LocalMCPHttpProxy binds strictly to loopback, got {host!r}")
        self.proxy = proxy
        self.upstream_handler: UpstreamHandler = (
            _make_http_upstream(upstream) if isinstance(upstream, str) else upstream
        )
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                raw_len = self.headers.get("Content-Length", "0")
                try:
                    length = int(raw_len)
                except (TypeError, ValueError):
                    self._send_json(
                        400,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Content-Length header"},
                        },
                    )
                    return
                if length < 0:
                    self._send_json(
                        400,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Negative Content-Length header"},
                        },
                    )
                    return
                if length > _MAX_HTTP_BODY_BYTES:
                    self._send_json(
                        413,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Request body exceeds maximum size"},
                        },
                    )
                    return

                raw = self.rfile.read(length)
                try:
                    req_obj = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    err = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Invalid JSON: {exc}"},
                    }
                    self._send_json(400, err)
                    return

                if not isinstance(req_obj, dict):
                    self._send_json(
                        400,
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request: expected JSON object"},
                        },
                    )
                    return

                sid = self.headers.get("X-Tripwire-Session") or outer.proxy.session_id
                resp_obj, dec = process_jsonrpc_roundtrip(
                    outer.proxy, req_obj, outer.upstream_handler, session_id=sid
                )
                status = 403 if dec.blocked else 200
                self._send_json(status, resp_obj)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer((host, port), _Handler)
        self._thread: threading.Thread | None = None

    @property
    def address(self) -> tuple[str, int]:
        host, port = self._server.server_address[:2]
        return str(host), int(port)

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}/"

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "LocalMCPHttpProxy":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


__all__ = [
    "UpstreamHandler",
    "make_containment_error_response",
    "process_jsonrpc_roundtrip",
    "run_stdio_proxy_loop",
    "LocalMCPHttpProxy",
]
