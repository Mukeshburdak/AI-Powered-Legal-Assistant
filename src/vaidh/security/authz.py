"""Database-enforced (user_id, organization_id, matter_id) authorization & append-only audit service."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from vaidh.db.models import (
    Matter,
    MatterMembership,
    OrganizationMembership,
    SecurityAuditEvent,
)
from vaidh.security.isolation import ClientIsolationError

ROLE_RANK: dict[str, int] = {
    "viewer": 1,
    "lawyer": 2,
    "editor": 2,
    "admin": 3,
    "owner": 4,
}

FORBIDDEN_AUDIT_KEYS = frozenset(
    {
        "password",
        "password_hash",
        "token",
        "raw_token",
        "token_hash",
        "access_token",
        "csrf_token",
        "secret",
        "extracted_text",
        "quoted_text",
        "text",
        "storage_uri",
        "local_path",
    }
)


def _is_sensitive_key(key: str) -> bool:
    low = key.lower()
    if low in FORBIDDEN_AUDIT_KEYS:
        return True
    return any(tok in low for tok in ("password", "secret", "token", "extracted_text", "quoted_text", "storage_uri"))


def _scrub_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 6:
        return "[truncated]"
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k)
            if _is_sensitive_key(k_str):
                continue
            cleaned[k_str] = _scrub_value(v, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [_scrub_value(item, depth=depth + 1) for item in value[:50]]
    if isinstance(value, str) and len(value) > 500:
        return value[:500]
    return value


def _sanitize_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    if not metadata or not isinstance(metadata, dict):
        return {}
    result = _scrub_value(metadata, depth=0)
    return result if isinstance(result, dict) else {}


def record_db_audit(
    db: Session,
    *,
    event_type: str,
    outcome: str,
    reason: str,
    user_id: str | None = None,
    organization_id: str | None = None,
    active_matter_id: str | None = None,
    target_resource_type: str | None = None,
    target_resource_id: str | None = None,
    target_matter_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> SecurityAuditEvent:
    """Append an immutable security audit event (never updates or deletes existing rows)."""
    ev = SecurityAuditEvent(
        event_type=event_type[:80],
        outcome=outcome[:32],
        user_id=user_id,
        organization_id=organization_id,
        active_matter_id=active_matter_id,
        target_resource_type=target_resource_type,
        target_resource_id=target_resource_id[:160] if target_resource_id else None,
        target_matter_id=target_matter_id,
        reason=reason[:500],
        metadata_json=_sanitize_metadata(metadata),
    )
    db.add(ev)
    db.flush()
    return ev


def require_org_membership(
    db: Session,
    *,
    user_id: str,
    organization_id: str,
    min_role: str = "viewer",
) -> OrganizationMembership:
    """Enforce active organization membership; log and raise ClientIsolationError if denied."""
    mem = db.scalar(
        select(OrganizationMembership).where(
            OrganizationMembership.organization_id == organization_id,
            OrganizationMembership.user_id == user_id,
        )
    )
    if mem is None or ROLE_RANK.get(mem.role, 0) < ROLE_RANK.get(min_role, 1):
        db.rollback()
        record_db_audit(
            db,
            event_type="cross_org_access_blocked",
            outcome="blocked",
            user_id=user_id,
            organization_id=organization_id,
            target_resource_type="organization",
            target_resource_id=organization_id,
            reason=f"User lacks required organization access (min_role={min_role}).",
        )
        db.commit()
        raise ClientIsolationError("Access denied for requested organization.")
    return mem


def require_matter_access(
    db: Session,
    *,
    user_id: str,
    matter_id: str,
    min_role: str = "viewer",
    demo_mode: bool = False,
) -> tuple[Matter, OrganizationMembership, MatterMembership]:
    """Enforce strict (user_id, organization_id, matter_id) isolation on the backend."""
    matter = db.get(Matter, matter_id)
    if matter is None:
        db.rollback()
        record_db_audit(
            db,
            event_type="unauthorized_matter_access_blocked",
            outcome="blocked",
            user_id=user_id,
            target_resource_type="matter",
            target_resource_id=matter_id,
            target_matter_id=matter_id,
            reason="Requested matter is unavailable or unauthorized.",
        )
        db.commit()
        raise ClientIsolationError("Access denied for requested matter.")

    if matter.is_demo and not demo_mode:
        db.rollback()
        record_db_audit(
            db,
            event_type="demo_matter_blocked_in_production",
            outcome="blocked",
            user_id=user_id,
            organization_id=matter.organization_id,
            target_resource_type="matter",
            target_resource_id=matter.id,
            target_matter_id=matter.id,
            reason="Demo matter access disabled outside demo mode.",
        )
        db.commit()
        raise ClientIsolationError("Access denied for requested matter.")

    org_mem = db.scalar(
        select(OrganizationMembership).where(
            OrganizationMembership.organization_id == matter.organization_id,
            OrganizationMembership.user_id == user_id,
        )
    )
    matter_mem = db.scalar(
        select(MatterMembership).where(
            MatterMembership.matter_id == matter.id,
            MatterMembership.organization_id == matter.organization_id,
            MatterMembership.user_id == user_id,
        )
    )

    if (
        org_mem is None
        or matter_mem is None
        or ROLE_RANK.get(matter_mem.role, 0) < ROLE_RANK.get(min_role, 1)
    ):
        db.rollback()
        record_db_audit(
            db,
            event_type="cross_matter_access_blocked",
            outcome="blocked",
            user_id=user_id,
            organization_id=matter.organization_id,
            active_matter_id=None,
            target_resource_type="matter",
            target_resource_id=matter.id,
            target_matter_id=matter.id,
            reason=f"User lacks required matter access (min_role={min_role}).",
        )
        db.commit()
        raise ClientIsolationError("Access denied for requested matter.")

    return matter, org_mem, matter_mem
