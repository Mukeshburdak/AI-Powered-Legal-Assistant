"""FastAPI dependencies for DB sessions, runtime config, bearer/cookie auth, and CSRF."""

from __future__ import annotations

import hmac
import ipaddress
from typing import Iterator

from fastapi import Cookie, Depends, Header, HTTPException, Request, status
from sqlalchemy.orm import Session, sessionmaker

from vaidh.config.runtime import RuntimeConfig
from vaidh.config.settings import VaidhSettings
from vaidh.db.models import User, UserSession
from vaidh.security.sessions import validate_session_token, verify_csrf_token
from vaidh.storage.base import ObjectStorageBackend

SESSION_COOKIE_NAME = "vaidh_session"
CSRF_COOKIE_NAME = "vaidh_csrf"
STATE_CHANGING_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def get_runtime_config(request: Request) -> RuntimeConfig:
    return request.app.state.runtime_config


def get_vaidh_settings(request: Request) -> VaidhSettings:
    return request.app.state.vaidh_settings


def get_storage_backend(request: Request) -> ObjectStorageBackend:
    return request.app.state.storage_backend


def get_db(request: Request) -> Iterator[Session]:
    factory: sessionmaker[Session] = request.app.state.session_factory
    db = factory()
    try:
        yield db
    finally:
        db.close()


def _extract_token(authorization: str | None, cookie_token: str | None) -> tuple[str | None, str | None]:
    if authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip(), "bearer"
    if cookie_token and cookie_token.strip():
        return cookie_token.strip(), "cookie"
    return None, None


def parse_trusted_proxy_networks(
    entries: tuple[str, ...],
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in entries:
        item = raw.strip()
        if item:
            nets.append(ipaddress.ip_network(item, strict=False))
    return tuple(nets)


def _ip_in_networks(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...],
) -> bool:
    return any(ip_obj in net for net in networks)


def get_client_ip(request: Request, runtime: RuntimeConfig | None = None) -> str:
    """Resolve client IP, trusting X-Forwarded-For right-to-left ONLY from configured trusted proxies."""
    peer_host = str(request.client.host).strip() if (request.client and request.client.host) else ""
    if not peer_host:
        return "unknown"

    rt = runtime if runtime is not None else getattr(request.app.state, "runtime_config", None)
    trusted_entries = rt.trusted_proxies if rt is not None else ()
    if not trusted_entries:
        return peer_host[:64]

    trusted_nets = parse_trusted_proxy_networks(trusted_entries)
    try:
        peer_ip = ipaddress.ip_address(peer_host)
    except ValueError:
        return peer_host[:64]

    if not _ip_in_networks(peer_ip, trusted_nets):
        return str(peer_ip)[:64]

    forwarded = request.headers.get("x-forwarded-for", "")
    if not forwarded.strip():
        return str(peer_ip)[:64]

    hops = [part.strip() for part in forwarded.split(",") if part.strip()]
    for raw_hop in reversed(hops):
        try:
            hop_ip = ipaddress.ip_address(raw_hop)
        except ValueError:
            # Refuse malformed forwarded entries rather than letting attackers inject custom rate-limit keys
            return str(peer_ip)[:64]
        if _ip_in_networks(hop_ip, trusted_nets):
            continue
        return str(hop_ip)[:64]

    return str(peer_ip)[:64]


def get_current_user_session(
    request: Request,
    authorization: str | None = Header(default=None),
    vaidh_session: str | None = Cookie(default=None),
    vaidh_csrf: str | None = Cookie(default=None),
    x_csrf_token: str | None = Header(default=None),
    db: Session = Depends(get_db),
    runtime: RuntimeConfig = Depends(get_runtime_config),
) -> tuple[User, UserSession]:
    raw_token, auth_source = _extract_token(authorization, vaidh_session)
    if not raw_token or auth_source is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if auth_source == "cookie" and request.method.upper() in STATE_CHANGING_METHODS:
        if (
            not x_csrf_token
            or not vaidh_csrf
            or not hmac.compare_digest(x_csrf_token.strip(), vaidh_csrf.strip())
            or not verify_csrf_token(
                raw_session_token=raw_token,
                provided_csrf=x_csrf_token,
                secret=runtime.session_secret,
            )
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF verification failed for cookie-authenticated request.",
            )

    resolved = validate_session_token(db, raw_token=raw_token, secret=runtime.session_secret)
    if resolved is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid, expired, or revoked session.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    # Only commit if throttled last_seen_at was actually updated (avoids DB write on every GET)
    if db.dirty or db.new:
        db.commit()
    return resolved
