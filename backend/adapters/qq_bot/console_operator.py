"""Local-only operator actions shared by console panels."""

from fastapi import HTTPException, Request


def require_operator(request: Request, panel: str) -> None:
    """Check the peer, host, origin and non-simple write header before making changes."""
    if not request.client or request.client.host not in {"localhost", "127.0.0.1", "::1"}:
        raise HTTPException(403, "仅允许本机管理")
    host = request.headers.get("host", "").lower()
    local_hosts = {"localhost", "127.0.0.1", "[::1]"}
    port = request.scope.get("server", ("", None))[1]
    if port:
        local_hosts |= {f"{name}:{port}" for name in local_hosts}
    if host not in local_hosts or request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机控制台访问")
    origin = request.headers.get("origin")
    if origin and origin != f"{request.url.scheme}://{host}":
        raise HTTPException(403, "禁止跨站请求")
    if request.method != "GET" and request.headers.get("x-qq-console") != panel:
        raise HTTPException(403, "请在本机控制台操作")
