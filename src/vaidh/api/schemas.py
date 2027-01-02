"""Pydantic schemas for Phase 1 authentication, multi-tenant matters, versioning, and public search."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Any

from pydantic import BaseModel, EmailStr, Field, field_validator


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=8, max_length=128)
    organization_name: str | None = Field(default=None, min_length=2, max_length=200)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class OrganizationSummary(BaseModel):
    id: str
    slug: str
    name: str
    role: str
    is_demo: bool


class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    is_active: bool
    is_demo_user: bool
    created_at: datetime


class AuthSessionResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    csrf_token: str
    expires_at: datetime
    user: UserResponse
    organizations: list[OrganizationSummary]


class MeResponse(BaseModel):
    user: UserResponse
    organizations: list[OrganizationSummary]
    demo_mode: bool


class CreateOrganizationRequest(BaseModel):
    name: str = Field(min_length=2, max_length=200)


class CreateMatterRequest(BaseModel):
    organization_id: str = Field(min_length=1, max_length=36)
    matter_code: str = Field(min_length=2, max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{1,119}$")
    title: str = Field(min_length=1, max_length=300)
    description: str | None = Field(default=None, max_length=2000)


class UpdateMatterRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=300)
    description: str | None = Field(default=None, max_length=2000)
    status: str | None = Field(default=None, pattern=r"^(active|archived|closed)$")


class GrantMatterMemberRequest(BaseModel):
    email: EmailStr
    role: str = Field(default="viewer", pattern=r"^(viewer|editor|owner)$")


class MatterResponse(BaseModel):
    id: str
    organization_id: str
    matter_code: str
    title: str
    description: str | None
    status: str
    is_demo: bool
    my_role: str
    created_at: datetime
    updated_at: datetime


_MANAGED_STORAGE_URI_RE = re.compile(r"^vault://[a-zA-Z0-9][a-zA-Z0-9._/-]{1,480}$")


class RegisterDocumentVersionRequest(BaseModel):
    document_key: str = Field(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,159}$")
    title: str = Field(min_length=1, max_length=300)
    document_type: str = Field(default="client_document", max_length=64)
    version_label: str = Field(min_length=1, max_length=64)
    filename: str = Field(min_length=1, max_length=260)
    storage_uri: str = Field(min_length=10, max_length=512)
    sha256: str = Field(min_length=64, max_length=64, pattern=r"^[a-fA-F0-9]{64}$")
    extracted_text: str | None = Field(default=None, max_length=1_000_000)
    make_active: bool = True

    @field_validator("storage_uri")
    @classmethod
    def _validate_managed_storage_uri(cls, v: str) -> str:
        val = v.strip()
        if not _MANAGED_STORAGE_URI_RE.match(val) or ".." in val or "//" in val[len("vault://"):]:
            raise ValueError(
                "storage_uri must use the server-managed 'vault://<matter-path>' scheme without traversal or external URLs."
            )
        return val


class DocumentVersionResponse(BaseModel):
    id: str
    document_id: str
    matter_id: str
    organization_id: str
    version_label: str
    version_number: int = 1
    filename: str
    mime_type: str = "application/pdf"
    byte_size: int | None = None
    page_count: int | None = None
    sha256: str
    upload_status: str = "stored"
    processing_status: str = "pending"
    is_active: bool
    uploaded_by_user_id: str | None = None
    duplicate_of_version_id: str | None = None
    revision_of_version_id: str | None = None
    lifecycle_state: str = "active"
    created_at: datetime


class UploadedDocumentResponse(BaseModel):
    """Sanitized API response for persisted PDF upload (never exposes object_key or host paths)."""

    document_id: str
    version_id: str
    matter_id: str
    organization_id: str
    document_key: str
    title: str
    document_type: str
    version_label: str
    version_number: int = 1
    filename: str
    mime_type: str
    sha256: str
    byte_size: int
    page_count: int
    storage_backend: str
    upload_status: str
    processing_status: str
    is_active: bool
    lifecycle_state: str = "active"
    uploaded_by_user_id: str | None
    duplicate_of_version_id: str | None = None
    revision_of_version_id: str | None = None
    created_at: datetime


class DocumentSummaryResponse(BaseModel):
    """Sanitized matter document metadata and lifecycle state."""

    id: str
    matter_id: str
    organization_id: str
    document_key: str
    title: str
    document_type: str
    lifecycle_state: str
    active_version_id: str | None
    version_count: int = 0
    archived_at: datetime | None = None
    archived_by_user_id: str | None = None
    created_by_user_id: str | None = None
    created_at: datetime
    updated_at: datetime


class ProcessDocumentVersionRequest(BaseModel):
    """Parameters for triggering persistent extraction, OCR, NER, and chunking."""

    language: str = Field(default="en", pattern="^(en|hi)$")
    force_ocr: bool = False
    priority: int = Field(default=100, ge=0, le=10000)


class DocumentProcessingStatusResponse(BaseModel):
    """Sanitized document-version processing status and counts (never exposes private text or paths)."""

    document_id: str
    version_id: str
    matter_id: str
    organization_id: str
    version_label: str
    version_number: int = 1
    lifecycle_state: str = "active"
    upload_status: str = "stored"
    processing_status: str
    processing_error: str | None = None
    processed_at: datetime | None = None
    page_count: int | None = None
    extracted_char_count: int = 0
    chunk_count: int = 0
    entity_count: int = 0
    language: str | None = None
    extraction_methods: list[str] = Field(default_factory=list)
    ocr_pages: list[int] = Field(default_factory=list)
    idempotent_reuse: bool = False
    latest_job_id: str | None = None
    latest_job_status: str | None = None


class ProcessingJobResponse(BaseModel):
    """Sanitized asynchronous processing job status (never exposes lease tokens or host paths)."""

    job_id: str
    document_id: str
    version_id: str
    matter_id: str
    organization_id: str
    parent_job_id: str | None = None
    job_type: str
    language: str
    force_ocr: bool
    status: str
    priority: int
    attempt_count: int
    max_attempts: int
    queued_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    dead_lettered_at: datetime | None = None
    next_eligible_retry_at: datetime | None = None
    last_error_code: str | None = None
    last_error: str | None = None


class ProcessingJobListResponse(BaseModel):
    """Paginated matter-scoped processing job listing."""

    items: list[ProcessingJobResponse]
    total: int
    limit: int
    offset: int


class CreateCitationRequest(BaseModel):
    citation_key: str = Field(min_length=1, max_length=160)
    document_id: str = Field(min_length=1, max_length=36)
    document_version_id: str = Field(min_length=1, max_length=36)
    page: int = Field(ge=1)
    offset_start: int = Field(ge=0)
    offset_end: int = Field(gt=0)


class CitationResolutionResponse(BaseModel):
    citation_key: str
    matter_id: str
    organization_id: str
    document_id: str
    cited_version_id: str
    cited_version_label: str
    active_version_id: str | None
    active_version_label: str | None
    is_superseded: bool
    superseded_notice: str | None
    page: int
    offset_start: int
    offset_end: int
    quoted_text: str


class AuditEventResponse(BaseModel):
    id: str
    created_at: datetime
    event_type: str
    outcome: str
    user_id: str | None
    organization_id: str | None
    active_matter_id: str | None
    target_resource_type: str | None
    target_resource_id: str | None
    target_matter_id: str | None
    reason: str
    metadata_json: dict[str, Any]


class PublicSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)
    court: str | None = None
    decision_date_to: str | None = None
    document_type: str | None = None
