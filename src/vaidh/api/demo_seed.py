"""Idempotent IITK demo workspace seeding strictly gated behind VAIDH_DEMO_MODE.

Never creates hardcoded users, passwords, or API tokens, and never grants normal
registered users membership in demo organizations or matters.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from vaidh.config.runtime import RuntimeConfig
from vaidh.config.settings import VaidhSettings
from vaidh.db.models import Matter, Organization
from vaidh.security.authz import record_db_audit

DEMO_ORG_SLUG = "iitk-demo"
DEMO_ORG_NAME = "IITK Demonstration Workspace"


def ensure_demo_workspace(
    db: Session,
    *,
    settings: VaidhSettings,
    runtime: RuntimeConfig,
) -> dict[str, Any]:
    """Create demo Organization and Matter records solely when runtime.demo_mode=True."""
    if not runtime.demo_mode:
        return {"seeded": False, "reason": "demo_mode_disabled"}

    org = db.scalar(select(Organization).where(Organization.slug == DEMO_ORG_SLUG))
    created_org = False
    if org is None:
        org = Organization(slug=DEMO_ORG_SLUG, name=DEMO_ORG_NAME, is_demo=True)
        db.add(org)
        db.flush()
        created_org = True

    demo_specs = [
        (
            "matter-a",
            "Client A — Payment & Supply Dispute (IITK Demo)",
            "Preserved IITK demonstration matter for Client A; never accessible to normal production users.",
        ),
        (
            "matter-b",
            "Client B — Confidential Note (IITK Demo)",
            "Preserved IITK demonstration matter for Client B; strictly isolated from Client A and normal users.",
        ),
    ]
    created_matters: list[str] = []
    for code, title, desc in demo_specs:
        existing = db.scalar(
            select(Matter).where(
                Matter.organization_id == org.id,
                Matter.matter_code == code,
            )
        )
        if existing is None:
            m = Matter(
                organization_id=org.id,
                matter_code=code,
                title=title,
                description=desc,
                status="active",
                is_demo=True,
            )
            db.add(m)
            created_matters.append(code)

    if created_org or created_matters:
        record_db_audit(
            db,
            event_type="demo_workspace_seeded",
            outcome="allowed",
            organization_id=org.id,
            reason="Initialized IITK demo organization/matters under explicit VAIDH_DEMO_MODE=true.",
            metadata={"created_matters": created_matters, "has_manifest": settings.paths.data_dir.exists()},
        )
    db.commit()
    return {"seeded": True, "organization_id": org.id, "created_matters": created_matters}
