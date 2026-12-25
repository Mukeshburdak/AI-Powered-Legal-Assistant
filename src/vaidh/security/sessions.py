"""CSPRNG opaque session token management, HMAC-SHA256 storage, revocation, and CSRF derivation."""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from vaidh.db.models import User, UserSession

LAST_SEEN_THROTTLE_SECONDS = 60


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def hash_session_token(raw_token: str, secret: str) -> str:
    """Compute HMAC-SHA256 hex digest of an opaque bearer/cookie token."""
    return hmac.new(
        secret.encode("utf-8"),
        raw_token.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def derive_csrf_token(raw_token: str, secret: str) -> str:
    """Derive domain-separated CSRF token bound to a session token without storing secrets in DB."""
    return hmac.new(
        secret.encode("utf-8"),
        f"vaidh-csrf:{raw_token}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def verify_csrf_token(*, raw_session_token: str, provided_csrf: str | None, secret: str) -> bool:
    if not raw_session_token or not provided_csrf:
        return False
    expected = derive_csrf_token(raw_session_token, secret)
    return hmac.compare_digest(expected, provided_csrf.strip())


def create_user_session(
    db: Session,
    *,
    user_id: str,
    secret: str,
    ttl_hours: int = 24,
) -> tuple[UserSession, str]:
    """Issue a fresh opaque session token, persisting only its HMAC digest."""
    raw_token = secrets.token_urlsafe(32)
    token_digest = hash_session_token(raw_token, secret)
    now = _utcnow()
    sess = UserSession(
        user_id=user_id,
        token_hash=token_digest,
        expires_at=now + timedelta(hours=ttl_hours),
        created_at=now,
        last_seen_at=now,
    )
    db.add(sess)
    db.flush()
    return sess, raw_token


def validate_session_token(
    db: Session,
    *,
    raw_token: str,
    secret: str,
    last_seen_throttle_seconds: int = LAST_SEEN_THROTTLE_SECONDS,
) -> tuple[User, UserSession] | None:
    """Resolve an active, non-expired, unrevoked user session with throttled last_seen writes."""
    if not raw_token or len(raw_token) < 16:
        return None
    token_digest = hash_session_token(raw_token, secret)
    stmt = (
        select(User, UserSession)
        .join(UserSession, UserSession.user_id == User.id)
        .where(UserSession.token_hash == token_digest)
    )
    row = db.execute(stmt).first()
    if row is None:
        return None

    user, sess = row[0], row[1]
    now = _utcnow()
    if not user.is_active:
        return None
    if sess.revoked_at is not None:
        return None
    if _ensure_utc(sess.expires_at) <= now:
        return None

    if (
        sess.last_seen_at is None
        or (now - _ensure_utc(sess.last_seen_at)).total_seconds() >= last_seen_throttle_seconds
    ):
        sess.last_seen_at = now
        db.flush()
    return user, sess


def revoke_session(db: Session, sess: UserSession) -> None:
    """Revoke a session immediately upon logout."""
    if sess.revoked_at is None:
        sess.revoked_at = _utcnow()
        db.flush()


def revoke_session_by_raw_token(db: Session, *, raw_token: str | None, secret: str) -> None:
    """Best-effort immediate revocation when a presented session token is superseded."""
    if not raw_token or len(raw_token) < 16:
        return
    token_digest = hash_session_token(raw_token, secret)
    sess = db.scalar(select(UserSession).where(UserSession.token_hash == token_digest))
    if sess is not None:
        revoke_session(db, sess)
