"""Keep the workbench API reachable only from this machine's own browser tab.

The server binds to ``127.0.0.1`` but has no authentication, and several routes
start local processes (``/api/egmof/*``) or stop the server (``/api/shutdown``).
Binding to loopback alone does not stop two browser-based attacks:

* **DNS rebinding** - a web page re-points its own domain to ``127.0.0.1`` and
  then talks to the API "same-origin". The request still carries the attacker's
  ``Host`` header, so only loopback host names are accepted.
* **Cross-site request forgery** - any web page can fire a ``POST`` at
  ``http://127.0.0.1:8765`` (e.g. a ``fetch`` with an untyped ``Blob`` body is
  parsed as JSON by FastAPI). Browsers attach an ``Origin`` header to such
  requests, so state-changing methods with a foreign ``Origin`` are refused.

This is a pure ASGI middleware with stdlib imports only, so it can be unit-tested
without Starlette. Extra host names (e.g. a LAN address when deliberately serving
on ``0.0.0.0``) can be allowed with ``ZAO_ALLOWED_HOSTS=host1,host2``.
"""

from __future__ import annotations

import ipaddress
import json
import os
from collections.abc import Awaitable, Callable, Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

# "testserver" is the Host used by Starlette's TestClient; it is a single-label
# name that public DNS cannot serve, so it cannot be used for DNS rebinding.
DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1", "testserver"})
UNSAFE_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
ALLOWED_HOSTS_ENV = "ZAO_ALLOWED_HOSTS"
ALLOW_REMOTE_EGMOF_CONFIG_ENV = "ZAO_ALLOW_REMOTE_EGMOF_CONFIG"
ALLOW_REMOTE_HOST_CONTROL_ENV = "ZAO_ALLOW_REMOTE_HOST_CONTROL"
_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_INVALID_HOST_CHARS = frozenset("/\\@?#")
_UNSET: Any = object()

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def allowed_hosts_from_env(env: Mapping[str, str] | None = None) -> frozenset[str]:
    """Loopback names plus any comma-separated extras from ``ZAO_ALLOWED_HOSTS``."""
    source = os.environ if env is None else env
    extra = {h.strip().lower().strip("[]") for h in source.get(ALLOWED_HOSTS_ENV, "").split(",") if h.strip()}
    return DEFAULT_ALLOWED_HOSTS | extra


def is_exposed_beyond_loopback(env: Mapping[str, str] | None = None) -> bool:
    """Return True when ``ZAO_ALLOWED_HOSTS`` allows any non-loopback host."""
    return bool(allowed_hosts_from_env(env) - DEFAULT_ALLOWED_HOSTS)


def _is_loopback_peer(client_host: str | None) -> bool:
    """Return True when ``client_host`` is a loopback IPv4/IPv6 (or IPv4-mapped IPv6) address."""
    if not isinstance(client_host, str) or not client_host:
        return False
    try:
        peer = ipaddress.ip_address(client_host)
    except ValueError:
        return False
    if isinstance(peer, ipaddress.IPv6Address) and peer.ipv4_mapped:
        peer = peer.ipv4_mapped
    return peer.is_loopback


def is_egmof_http_config_allowed(
    host_header: str | Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
    *,
    client_host: str | None = None,
) -> bool:
    """Allow HTTP mutation of ``egmof_config.json`` on loopback, or with explicit opt-in."""
    if isinstance(host_header, Mapping) and env is None:
        env = host_header
        host_header = None
    source = os.environ if env is None else env
    opt_in = source.get(ALLOW_REMOTE_EGMOF_CONFIG_ENV, "").strip().lower() in _TRUTHY_ENV_VALUES
    if host_header is None:
        return opt_in or not is_exposed_beyond_loopback(source)
    if not isinstance(host_header, str):
        return False
    parsed = parse_host_header(host_header)
    if parsed is None or parsed[0] not in allowed_hosts_from_env(source):
        return False
    if opt_in:
        return True
    if is_exposed_beyond_loopback(source):
        return False
    return _is_loopback_peer(client_host)


def is_host_control_allowed(
    host_header: str | None = None,
    env: Mapping[str, str] | None = None,
    *,
    client_host: str | None = None,
) -> bool:
    """Check the allowed Host and the ASGI peer for HTTP, or just configuration for in-process calls."""
    source = os.environ if env is None else env
    opt_in = source.get(ALLOW_REMOTE_HOST_CONTROL_ENV, "").strip().lower() in _TRUTHY_ENV_VALUES
    if host_header is None:
        return opt_in or not is_exposed_beyond_loopback(source)
    parsed = parse_host_header(host_header)
    if parsed is None or parsed[0] not in allowed_hosts_from_env(source):
        return False
    if opt_in:
        return True
    if is_exposed_beyond_loopback(source):
        return False
    return _is_loopback_peer(client_host)


def _parse_port(port_str: str) -> int | None:
    """Parse a strict TCP port number (1-65535), or return ``None`` if invalid."""
    if not port_str or not port_str.isascii() or not port_str.isdigit():
        return None
    port = int(port_str)
    if not (1 <= port <= 65535):
        return None
    return port


def _default_port_for_scheme(scheme: str) -> int:
    return 443 if scheme.lower() in ("https", "wss") else 80


def parse_host_header(value: str) -> tuple[str, int | None] | None:
    """Parse ``(lower_host, explicit_port)`` from a ``Host`` header, or ``None`` if malformed."""
    value = value.strip().lower()
    if not value or any(ch.isspace() or ch in _INVALID_HOST_CHARS for ch in value):
        return None
    if value.startswith("["):
        end = value.find("]")
        if end <= 1:
            return None
        host = value[1:end]
        try:
            ipaddress.IPv6Address(host)
        except ValueError:
            return None
        rest = value[end + 1 :]
        if not rest:
            return (host, None)
        if not rest.startswith(":"):
            return None
        port = _parse_port(rest[1:])
        return (host, port) if port is not None else None
    if "[" in value or "]" in value:
        return None
    if value.count(":") > 1:  # bare IPv6 literal without brackets
        try:
            ipaddress.IPv6Address(value)
        except ValueError:
            return None
        return (value, None)
    if ":" in value:
        host, port_str = value.split(":", 1)
        if not host:
            return None
        port = _parse_port(port_str)
        return (host, port) if port is not None else None
    return (value, None)


def host_from_header(value: str) -> str | None:
    """Extract the lower-cased host name from a ``Host`` header (port and IPv6 brackets removed)."""
    parsed = parse_host_header(value)
    return parsed[0] if parsed is not None else None


def parse_origin(origin: str) -> tuple[str, str, int] | None:
    """Parse ``(scheme, lower_host, effective_port)`` from an ``Origin`` header, or ``None``."""
    stripped = origin.strip()
    if not stripped:
        return None
    try:
        parsed = urlsplit(stripped)
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    if parsed.path or parsed.query or parsed.fragment or parsed.username is not None or parsed.password is not None:
        return None
    parsed_host = parse_host_header(parsed.netloc)
    if parsed_host is None:
        return None
    host, explicit_port = parsed_host
    effective_port = explicit_port if explicit_port is not None else _default_port_for_scheme(scheme)
    return (scheme, host, effective_port)


def origin_host(origin: str) -> str | None:
    """Host name of an ``Origin`` header, or ``None`` for ``null`` / non-HTTP origins."""
    parsed = parse_origin(origin)
    return parsed[1] if parsed is not None else None


def check_request(
    method: str,
    headers: Mapping[str, str],
    allowed_hosts: Iterable[str],
    *,
    scheme: str = "http",
    is_websocket: bool = False,
    client_host: str | None = _UNSET,
) -> str | None:
    """Return why a request must be rejected, or ``None`` when it is allowed.

    Args:
        method: HTTP method.
        headers: Request headers with lower-cased names.
        allowed_hosts: Lower-cased host names that may be used to reach the server.
        scheme: Request URL scheme (used to resolve omitted default port in ``Host``).
        is_websocket: Whether the request is a WebSocket handshake (always enforces Origin / Sec-Fetch-Site).
        client_host: Peer IP address from the ASGI scope (enforced to be loopback unless ``allowed_hosts``
            includes non-loopback hosts beyond ``DEFAULT_ALLOWED_HOSTS``).
    """
    allowed = frozenset(h.lower() for h in allowed_hosts)
    host_header = headers.get("host")
    if not host_header or not host_header.strip():
        return "缺少 Host 请求头"
    parsed_host = parse_host_header(host_header)
    if parsed_host is None or parsed_host[0] not in allowed:
        return f"Host {host_header!r} 不是本机地址"
    if client_host is not _UNSET and not (allowed - DEFAULT_ALLOWED_HOSTS):
        is_testclient = client_host == "testclient" and parsed_host[0] == "testserver"
        if not is_testclient and not _is_loopback_peer(client_host):
            return f"客户端地址 {client_host!r} 不是本机回环地址"
    if is_websocket or method.upper() in UNSAFE_METHODS:
        if headers.get("sec-fetch-site", "").strip().lower() == "cross-site":
            return "跨站请求"
        origin = headers.get("origin")
        if origin is not None:
            parsed_origin = parse_origin(origin)
            if parsed_origin is None:
                return f"来自 {origin!r} 的跨站请求"
            _, origin_hostname, origin_port = parsed_origin
            host_name, host_port = parsed_host
            host_effective_port = host_port if host_port is not None else _default_port_for_scheme(scheme)
            if origin_hostname not in allowed or (origin_hostname, origin_port) != (host_name, host_effective_port):
                return f"来自 {origin!r} 的跨站请求"
    return None


class LocalOnlyGuard:
    """ASGI middleware that answers 403 to non-local hosts and cross-site writes."""

    def __init__(self, app: ASGIApp, allowed_hosts: Iterable[str] | None = None) -> None:
        self.app = app
        self.allowed_hosts = (
            frozenset(h.lower() for h in allowed_hosts) if allowed_hosts is not None else allowed_hosts_from_env()
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        is_websocket = scope_type == "websocket"
        method = scope.get("method", "GET") if not is_websocket else "GET"
        scheme = scope.get("scheme") or ("ws" if is_websocket else "http")
        client = scope.get("client")
        client_host = client[0] if isinstance(client, (tuple, list)) and client else None
        reason = check_request(
            method,
            headers,
            self.allowed_hosts,
            scheme=scheme,
            is_websocket=is_websocket,
            client_host=client_host,
        )
        if reason is None:
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        body = json.dumps(
            {"detail": f"已拒绝非本机请求：{reason}。如确需从其他主机访问，请设置环境变量 {ALLOWED_HOSTS_ENV}。"},
            ensure_ascii=False,
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [
                    (b"content-type", b"application/json; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
