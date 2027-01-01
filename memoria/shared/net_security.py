"""Bind, Host, Origin and token rules shared by every Memoria network server (standard library only)."""
from __future__ import annotations

import hmac
import ipaddress
import os
from urllib.parse import urlsplit

#: Shortest token accepted for a server that other computers can reach.
MIN_REMOTE_TOKEN = 16
LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")


def normalize_host(host: str) -> str:
    """Lower-case name or canonical address, without IPv6 brackets."""
    host = (host or "").strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    mapped = getattr(address, "ipv4_mapped", None)
    return str(mapped or address)


def address_is_remote(value) -> bool:
    """True for an IP address that is not loopback. Non-addresses (unix sockets) are not remote."""
    try:
        return not ipaddress.ip_address(normalize_host(str(value))).is_loopback
    except ValueError:
        return False


def is_loopback_host(host: str) -> bool:
    """Whether binding or naming ``host`` stays on this computer. Empty means "all interfaces"."""
    host = normalize_host(host)
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def token_is_strong(token) -> bool:
    return bool(token) and len(token) >= MIN_REMOTE_TOKEN and token.isascii() and not any(c.isspace() for c in token)


def token_matches(supplied: str, expected: str) -> bool:
    return bool(supplied) and hmac.compare_digest(supplied.encode("utf-8", "replace"), expected.encode("utf-8", "replace"))


def require_safe_bind(host: str, token, variable: str) -> str:
    """The host to bind, or ``SystemExit`` when a remote bind has no usable token. Never echoes the token."""
    if not is_loopback_host(host) and not token_is_strong(token):
        raise SystemExit(
            f"Refusing to bind the non-loopback address {host!r}: set {variable} to a secret of at least "
            f"{MIN_REMOTE_TOKEN} characters without spaces, or bind 127.0.0.1 / ::1.")
    return normalize_host(host) if host else host


def listed_hosts(environ=None) -> set:
    """Extra Host names from ``MEMORIA_ALLOWED_HOSTS`` (ports are ignored)."""
    environ = os.environ if environ is None else environ
    names = set()
    for item in str(environ.get("MEMORIA_ALLOWED_HOSTS", "")).split(","):
        name = host_name(item.strip())
        if name:
            names.add(name)
    return names


def host_name(header: str) -> str:
    """The name in a ``Host`` header, or ``""`` if the header is missing or malformed."""
    header = (header or "").strip()
    if not header or any(c in header for c in "/\\@?#, \t\r\n"):
        return ""
    if header.count(":") > 1 and not header.startswith("["):       # a bare IPv6 address, no port
        return normalize_host(header)
    try:
        parts = urlsplit(f"//{header}")
        parts.port                                                # raises on a malformed port
    except ValueError:
        return ""
    return normalize_host(parts.hostname or "")


def _origin_tuple(value: str):
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username or parts.password \
            or parts.path or parts.query or parts.fragment:
        return None
    return parts.scheme, normalize_host(parts.hostname), parts.port or (443 if parts.scheme == "https" else 80)


def same_origin(origin: str, scheme: str, host_header: str) -> bool:
    """Exact scheme, host and port match between ``Origin`` and the address the request used."""
    try:
        got = _origin_tuple(origin)
        want = _origin_tuple(f"{scheme}://{host_header}")
    except ValueError:
        return False
    return got is not None and got == want
