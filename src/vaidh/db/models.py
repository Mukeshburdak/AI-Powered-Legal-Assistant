"""SQLAlchemy 2.0 ORM models for multi-user Vaidh (PostgreSQL-compatible & SQLite-testable)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid4_str() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    """Declarative base for Vaidh PostgreSQL/SQLAlchemy models."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_demo_user: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    sessions: Mapped[list["UserSession"]] = relationship(back_populates="user", cascade="all, delete-orphan")
    organization_memberships: Mapped[list["OrganizationMembership"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserSession(Base):
    __tablename__ = "user_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped["User"] = relationship(back_populates="sessions")


class Organization(Base):
    __tablename__ = "organizations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    slug: Mapped[str] = mapped_column(String(120), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    memberships: Mapped[list["OrganizationMembership"]] = relationship(
        back_populates="organization", cascade="all, delete-orphan"
    )
    matters: Mapped[list["Matter"]] = relationship(back_populates="organization", cascade="all, delete-orphan")


class OrganizationMembership(Base):
    __tablename__ = "organization_memberships"
    __table_args__ = (UniqueConstraint("organization_id", "user_id", name="uq_org_membership_org_user"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(32), default="lawyer", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    organization: Mapped["Organization"] = relationship(back_populates="memberships")
    user: Mapped["User"] = relationship(back_populates="organization_memberships")


class Matter(Base):
    __tablename__ = "matters"
    __table_args__ = (
        UniqueConstraint("organization_id", "matter_code", name="uq_matter_org_code"),
        UniqueConstraint("id", "organization_id", name="uq_matters_org_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    matter_code: Mapped[str] = mapped_column(String(120), nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    organization: Mapped["Organization"] = relationship(back_populates="matters")
    memberships: Mapped[list["MatterMembership"]] = relationship(
        back_populates="matter", cascade="all, delete-orphan"
    )
    documents: Mapped[list["Document"]] = relationship(back_populates="matter", cascade="all, delete-orphan")


class MatterMembership(Base):
    __tablename__ = "matter_memberships"
    __table_args__ = (UniqueConstraint("matter_id", "user_id", name="uq_matter_membership_matter_user"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    matter_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("matters.id", ondelete="CASCADE"), index=True, nullable=False
    )
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(String(32), default="owner", nullable=False)
    granted_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    matter: Mapped["Matter"] = relationship(back_populates="memberships")


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("matter_id", "document_key", name="uq_document_matter_key"),
        UniqueConstraint("id", "matter_id", "organization_id", name="uq_documents_scope_id"),
        CheckConstraint("lifecycle_state IN ('active', 'archived')", name="ck_documents_lifecycle_state"),
        Index("ix_documents_matter_lifecycle", "matter_id", "lifecycle_state"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    matter_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("matters.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_key: Mapped[str] = mapped_column(String(160), nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    document_type: Mapped[str] = mapped_column(String(64), default="client_document", nullable=False)
    lifecycle_state: Mapped[str] = mapped_column(String(32), default="active", server_default="active", nullable=False)
    archived_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    archived_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    active_version_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("document_versions.id", name="fk_documents_active_version_id", ondelete="SET NULL", use_alter=True),
        nullable=True,
    )
    created_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    matter: Mapped["Matter"] = relationship(back_populates="documents")
    versions: Mapped[list["DocumentVersion"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        foreign_keys="[DocumentVersion.document_id]",
    )


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        UniqueConstraint("document_id", "version_label", name="uq_doc_version_doc_label"),
        UniqueConstraint("document_id", "version_number", name="uq_doc_version_doc_number"),
        UniqueConstraint(
            "document_id",
            "matter_id",
            "organization_id",
            "id",
            name="uq_doc_versions_scope_id",
        ),
        UniqueConstraint(
            "matter_id",
            "organization_id",
            "id",
            name="uq_doc_versions_matter_org_id",
        ),
        Index(
            "uq_doc_version_single_active",
            "document_id",
            unique=True,
            postgresql_where=text("is_active IS TRUE"),
            sqlite_where=text("is_active = 1"),
        ),
        Index(
            "uq_doc_versions_object_key",
            "object_key",
            unique=True,
            postgresql_where=text("object_key IS NOT NULL"),
            sqlite_where=text("object_key IS NOT NULL"),
        ),
        Index("ix_doc_versions_matter_sha256", "matter_id", "sha256"),
        Index("ix_doc_versions_matter_proc_status", "matter_id", "processing_status"),
        CheckConstraint("storage_backend IN ('local', 's3')", name="ck_doc_versions_storage_backend"),
        CheckConstraint("byte_size IS NULL OR byte_size >= 0", name="ck_doc_versions_byte_size_nonneg"),
        CheckConstraint("page_count IS NULL OR page_count >= 1", name="ck_doc_versions_page_count_pos"),
        CheckConstraint("upload_status IN ('staging', 'stored', 'failed')", name="ck_doc_versions_upload_status"),
        CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name="ck_doc_versions_processing_status",
        ),
        CheckConstraint(
            "duplicate_of_version_id IS NULL OR duplicate_of_version_id <> id",
            name="ck_doc_versions_no_self_duplicate",
        ),
        CheckConstraint(
            "revision_of_version_id IS NULL OR revision_of_version_id <> id",
            name="ck_doc_versions_no_self_revision",
        ),
        CheckConstraint("version_number >= 1", name="ck_doc_versions_version_number_pos"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    matter_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("matters.id", ondelete="CASCADE"), index=True, nullable=False
    )
    version_label: Mapped[str] = mapped_column(String(64), nullable=False)
    version_number: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)
    filename: Mapped[str] = mapped_column(String(260), nullable=False)
    storage_uri: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_backend: Mapped[str] = mapped_column(String(32), default="local", server_default="local", nullable=False)
    object_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    mime_type: Mapped[str] = mapped_column(
        String(128), default="application/pdf", server_default="application/pdf", nullable=False
    )
    byte_size: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    upload_status: Mapped[str] = mapped_column(String(32), default="stored", server_default="stored", nullable=False)
    processing_status: Mapped[str] = mapped_column(
        String(32), default="pending", server_default="pending", nullable=False
    )
    processing_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    uploaded_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    duplicate_of_version_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("document_versions.id", ondelete="SET NULL"), nullable=True
    )
    revision_of_version_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("document_versions.id", ondelete="SET NULL"), nullable=True
    )
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    document: Mapped["Document"] = relationship(
        back_populates="versions",
        foreign_keys=[document_id],
    )
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document_version",
        cascade="all, delete-orphan",
        foreign_keys="[DocumentChunk.document_version_id]",
    )
    entities: Mapped[list["DocumentEntity"]] = relationship(
        back_populates="document_version",
        cascade="all, delete-orphan",
        foreign_keys="[DocumentEntity.document_version_id]",
    )
    processing_jobs: Mapped[list["ProcessingJob"]] = relationship(
        back_populates="document_version",
        cascade="all, delete-orphan",
        foreign_keys="[ProcessingJob.document_version_id]",
    )


class DocumentChunk(Base):
    """Persistent offset-anchored passage chunk scoped strictly to org, matter, document, and version."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("document_version_id", "chunk_index", name="uq_doc_chunks_ver_idx"),
        ForeignKeyConstraint(
            ["matter_id", "organization_id"],
            ["matters.id", "matters.organization_id"],
            name="fk_doc_chunks_matter_org",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id"],
            ["documents.id", "documents.matter_id", "documents.organization_id"],
            name="fk_doc_chunks_doc_scope",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id", "document_version_id"],
            ["document_versions.document_id", "document_versions.matter_id", "document_versions.organization_id", "document_versions.id"],
            name="fk_doc_chunks_version_scope",
            ondelete="CASCADE",
        ),
        CheckConstraint("chunk_index >= 0", name="ck_doc_chunks_index_nonneg"),
        CheckConstraint("page_start >= 1 AND page_end >= page_start", name="ck_doc_chunks_page_range"),
        CheckConstraint("offset_start >= 0 AND offset_end > offset_start", name="ck_doc_chunks_offset_range"),
        CheckConstraint("length(trim(text)) > 0", name="ck_doc_chunks_text_nonempty"),
        Index("ix_doc_chunks_scope_lookup", "matter_id", "document_id", "document_version_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    matter_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("matters.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("document_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    offset_start: Mapped[int] = mapped_column(Integer, nullable=False)
    offset_end: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    text_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    extraction_method: Mapped[str] = mapped_column(String(32), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    document_version: Mapped["DocumentVersion"] = relationship(
        back_populates="chunks",
        foreign_keys=[document_version_id],
    )


class DocumentEntity(Base):
    """Persistent legal NER entity mention scoped strictly to org, matter, document, and version."""

    __tablename__ = "document_entities"
    __table_args__ = (
        ForeignKeyConstraint(
            ["matter_id", "organization_id"],
            ["matters.id", "matters.organization_id"],
            name="fk_doc_entities_matter_org",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id"],
            ["documents.id", "documents.matter_id", "documents.organization_id"],
            name="fk_doc_entities_doc_scope",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id", "document_version_id"],
            ["document_versions.document_id", "document_versions.matter_id", "document_versions.organization_id", "document_versions.id"],
            name="fk_doc_entities_version_scope",
            ondelete="CASCADE",
        ),
        CheckConstraint("length(trim(label)) > 0", name="ck_doc_entities_label_nonempty"),
        CheckConstraint("length(trim(text)) > 0", name="ck_doc_entities_text_nonempty"),
        CheckConstraint("start_char >= 0 AND end_char > start_char", name="ck_doc_entities_offsets"),
        CheckConstraint("page_number IS NULL OR page_number >= 1", name="ck_doc_entities_page_pos"),
        CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_doc_entities_confidence",
        ),
        Index("ix_doc_entities_matter_label", "matter_id", "label"),
        Index("ix_doc_entities_scope_lookup", "matter_id", "document_id", "document_version_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    matter_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("matters.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("document_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    label: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_value: Mapped[str | None] = mapped_column(String(500), nullable=True)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extraction_method: Mapped[str] = mapped_column(String(64), nullable=False)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    language: Mapped[str] = mapped_column(String(16), default="en", server_default="en", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    document_version: Mapped["DocumentVersion"] = relationship(
        back_populates="entities",
        foreign_keys=[document_version_id],
    )


class Citation(Base):
    __tablename__ = "citations"
    __table_args__ = (UniqueConstraint("matter_id", "citation_key", name="uq_citation_matter_key"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    citation_key: Mapped[str] = mapped_column(String(160), index=True, nullable=False)
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    matter_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("matters.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("document_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    offset_start: Mapped[int] = mapped_column(Integer, nullable=False)
    offset_end: Mapped[int] = mapped_column(Integer, nullable=False)
    quoted_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class SecurityAuditEvent(Base):
    """Strictly append-only tenant-aware security audit log (never truncated or deleted)."""

    __tablename__ = "security_audit_events"
    __table_args__ = (
        Index("ix_audit_matter_created", "active_matter_id", "created_at"),
        Index("ix_audit_user_created", "user_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True, nullable=False)
    event_type: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    user_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    organization_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    active_matter_id: Mapped[str | None] = mapped_column(String(36), index=True, nullable=True)
    target_resource_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    target_resource_id: Mapped[str | None] = mapped_column(String(160), nullable=True)
    target_matter_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    reason: Mapped[str] = mapped_column(String(500), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)


class ProcessingJob(Base):
    """Persistent PostgreSQL/SQLite job queue record scoped strictly to tenant, matter, doc, and version."""

    __tablename__ = "processing_jobs"
    __table_args__ = (
        UniqueConstraint(
            "document_version_id",
            "document_id",
            "matter_id",
            "organization_id",
            "id",
            name="uq_proc_jobs_scope_id",
        ),
        ForeignKeyConstraint(
            ["matter_id", "organization_id"],
            ["matters.id", "matters.organization_id"],
            name="fk_proc_jobs_matter_org",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id"],
            ["documents.id", "documents.matter_id", "documents.organization_id"],
            name="fk_proc_jobs_doc_scope",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id", "document_version_id"],
            [
                "document_versions.document_id",
                "document_versions.matter_id",
                "document_versions.organization_id",
                "document_versions.id",
            ],
            name="fk_proc_jobs_version_scope",
            ondelete="CASCADE",
        ),
        Index(
            "uq_proc_jobs_active_version_type",
            "document_version_id",
            "job_type",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
            sqlite_where=text("status IN ('queued', 'running')"),
        ),
        Index("ix_proc_jobs_claim_ready", "status", "available_at", "priority", "queued_at"),
        Index("ix_proc_jobs_org_status", "organization_id", "status"),
        Index("ix_proc_jobs_running_lease", "status", "lease_expires_at"),
        Index("ix_proc_jobs_matter_status", "matter_id", "status", "queued_at"),
        Index("ix_proc_jobs_version_history", "document_version_id", "queued_at"),
        CheckConstraint("length(trim(job_type)) > 0", name="ck_proc_jobs_job_type_nonempty"),
        CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'dead_letter', 'canceled')",
            name="ck_proc_jobs_status",
        ),
        CheckConstraint("language IN ('en', 'hi')", name="ck_proc_jobs_language"),
        CheckConstraint(
            "attempt_count >= 0 AND max_attempts >= 1 AND attempt_count <= max_attempts",
            name="ck_proc_jobs_attempts",
        ),
        CheckConstraint("priority >= 0", name="ck_proc_jobs_priority"),
        CheckConstraint("lease_epoch >= 0", name="ck_proc_jobs_epoch"),
        CheckConstraint("parent_job_id IS NULL OR parent_job_id <> id", name="ck_proc_jobs_no_self_parent"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid4_str)
    organization_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("organizations.id", ondelete="CASCADE"), index=True, nullable=False
    )
    matter_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("matters.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    document_version_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("document_versions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    requested_by_user_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    parent_job_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("processing_jobs.id", ondelete="SET NULL"), nullable=True
    )
    job_type: Mapped[str] = mapped_column(
        String(32), default="extract_ocr_ner_chunk", server_default="extract_ocr_ner_chunk", nullable=False
    )
    language: Mapped[str] = mapped_column(String(16), default="en", server_default="en", nullable=False)
    force_ocr: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", server_default="queued", nullable=False)
    priority: Mapped[int] = mapped_column(Integer, default=100, server_default="100", nullable=False)
    attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, server_default="3", nullable=False)
    available_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    queued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    dead_lettered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    worker_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    lease_token: Mapped[str | None] = mapped_column(String(64), nullable=True)
    lease_epoch: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    last_error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)

    document_version: Mapped["DocumentVersion"] = relationship(
        back_populates="processing_jobs",
        foreign_keys=[document_version_id],
    )
