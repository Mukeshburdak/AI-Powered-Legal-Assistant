"""Multi-user relational database layer (PostgreSQL + SQLAlchemy + Alembic)."""

from vaidh.db.models import (
    Base,
    Citation,
    Document,
    DocumentChunk,
    DocumentEntity,
    DocumentVersion,
    Matter,
    MatterMembership,
    Organization,
    OrganizationMembership,
    ProcessingJob,
    SecurityAuditEvent,
    User,
    UserSession,
)
from vaidh.db.session import create_db_engine, create_session_factory, get_session_iter, run_migrations

__all__ = [
    "Base",
    "Citation",
    "Document",
    "DocumentChunk",
    "DocumentEntity",
    "DocumentVersion",
    "Matter",
    "MatterMembership",
    "Organization",
    "OrganizationMembership",
    "ProcessingJob",
    "SecurityAuditEvent",
    "User",
    "UserSession",
    "create_db_engine",
    "create_session_factory",
    "get_session_iter",
    "run_migrations",
]
