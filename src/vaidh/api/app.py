"""Multi-user FastAPI backend enforcing Argon2 auth, dynamic matters, and append-only audit."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
import logging
import pathlib
import re
import threading
from typing import Any
import uuid

from fastapi import Cookie, Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile as StarletteUploadFile

from vaidh.api.demo_seed import ensure_demo_workspace
from vaidh.api.deps import (
    CSRF_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    get_client_ip,
    get_current_user_session,
    get_db,
    get_runtime_config,
    get_storage_backend,
    get_vaidh_settings,
)
from vaidh.api.document_service import (
    archive_matter_document,
    list_document_versions_for_matter,
    list_matter_documents,
    prepare_authorized_download,
    upload_document_version,
    upload_matter_document,
)
from vaidh.api.job_service import (
    dispatch_document_version_processing_job,
    get_matter_processing_job,
    list_matter_processing_jobs,
    retry_matter_processing_job,
)
from vaidh.api.processing_service import (
    get_document_version_processing_status,
)
from vaidh.api.rate_limit import SlidingWindowRateLimiter
from vaidh.api.schemas import (
    AuditEventResponse,
    AuthSessionResponse,
    CitationResolutionResponse,
    CreateCitationRequest,
    CreateMatterRequest,
    CreateOrganizationRequest,
    DocumentProcessingStatusResponse,
    DocumentSummaryResponse,
    DocumentVersionResponse,
    GrantMatterMemberRequest,
    LoginRequest,
    MatterResponse,
    MeResponse,
    OrganizationSummary,
    ProcessDocumentVersionRequest,
    ProcessingJobListResponse,
    ProcessingJobResponse,
    PublicSearchRequest,
    RegisterDocumentVersionRequest,
    RegisterRequest,
    UpdateMatterRequest,
    UploadedDocumentResponse,
    UserResponse,
)
from vaidh.config.runtime import RuntimeConfig
from vaidh.config.settings import VaidhSettings, get_settings
from vaidh.db.models import (
    Citation,
    Document,
    DocumentVersion,
    Matter,
    MatterMembership,
    Organization,
    OrganizationMembership,
    SecurityAuditEvent,
    User,
    UserSession,
)
from vaidh.db.session import create_db_engine, create_session_factory, run_migrations
from vaidh.ingestion.pdf_validator import build_content_disposition
from vaidh.security.authz import record_db_audit, require_matter_access, require_org_membership
from vaidh.security.isolation import ClientIsolationError
from vaidh.security.passwords import PasswordPolicyError, hash_password, verify_dummy_password, verify_password
from vaidh.security.sessions import (
    create_user_session,
    derive_csrf_token,
    revoke_session,
    revoke_session_by_raw_token,
)
from vaidh.storage.base import ObjectStorageBackend
from vaidh.storage.factory import create_storage_backend

logger = logging.getLogger("vaidh.api")


def _slugify(name: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-") or "workspace"
    return f"{base[:80]}-{uuid.uuid4().hex[:6]}"


def _to_user_resp(u: User) -> UserResponse:
    return UserResponse(
        id=u.id,
        email=u.email,
        full_name=u.full_name,
        is_active=u.is_active,
        is_demo_user=u.is_demo_user,
        created_at=u.created_at,
    )


def _set_session_cookies(response: Response, *, raw_token: str, runtime: RuntimeConfig) -> str:
    csrf_token = derive_csrf_token(raw_token, runtime.session_secret)
    max_age = runtime.session_ttl_hours * 3600
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        secure=runtime.cookie_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        secure=runtime.cookie_secure,
        samesite="lax",
        max_age=max_age,
        path="/",
    )
    return csrf_token


def _clear_session_cookies(response: Response, *, runtime: RuntimeConfig) -> None:
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=runtime.cookie_secure,
        samesite="lax",
    )
    response.delete_cookie(
        key=CSRF_COOKIE_NAME,
        path="/",
        httponly=False,
        secure=runtime.cookie_secure,
        samesite="lax",
    )


def _enforce_rate_limit(
    app: FastAPI,
    *,
    scope: str,
    ip: str,
    identifier: str,
    limiter: SlidingWindowRateLimiter | None = None,
    detail: str = "Too many authentication attempts. Please try again later.",
) -> None:
    target_limiter = limiter or app.state.auth_rate_limiter
    for key in (f"{scope}:ip:{ip}", f"{scope}:id:{identifier}"):
        allowed, retry_after = target_limiter.check_and_record(key)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=detail,
                headers={"Retry-After": str(retry_after)},
            )


def _lock_document_for_write(db: Session, document_id: str) -> Document | None:
    stmt = select(Document).where(Document.id == document_id)
    if db.bind is not None and db.bind.dialect.name != "sqlite":
        stmt = stmt.with_for_update()
    return db.scalar(stmt)


def _list_user_orgs(db: Session, user_id: str) -> list[OrganizationSummary]:
    rows = db.execute(
        select(Organization, OrganizationMembership)
        .join(OrganizationMembership, OrganizationMembership.organization_id == Organization.id)
        .where(OrganizationMembership.user_id == user_id)
        .order_by(Organization.created_at.asc())
    ).all()
    return [
        OrganizationSummary(id=org.id, slug=org.slug, name=org.name, role=mem.role, is_demo=org.is_demo)
        for org, mem in rows
    ]


def _is_document_upload_path(path: str) -> bool:
    return path.startswith("/api/v1/matters/") and (
        path.endswith("/documents/upload") or path.endswith("/versions/upload")
    )


def _parse_bool_form(raw: str | None, *, default: bool, field_name: str) -> bool:
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned == "":
        return default
    if cleaned in {"true", "1", "yes", "on"}:
        return True
    if cleaned in {"false", "0", "no", "off"}:
        return False
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        detail=f"Form field '{field_name}' must be a boolean value.",
    )


class _UploadPayloadTooLargeError(Exception):
    """Raised while streaming multipart upload bytes past the envelope limit."""


def _install_bounded_upload_receive(request: Request, *, max_total_bytes: int) -> None:
    original_receive = request._receive
    bytes_seen = 0

    async def _bounded_receive():
        nonlocal bytes_seen
        message = await original_receive()
        if message.get("type") == "http.request":
            body = message.get("body", b"")
            bytes_seen += len(body)
            if bytes_seen > max_total_bytes:
                raise _UploadPayloadTooLargeError()
        return message

    request._receive = _bounded_receive


def create_app(
    runtime_config: RuntimeConfig | None = None,
    settings: VaidhSettings | None = None,
    *,
    auto_migrate: bool = True,
    storage_backend: ObjectStorageBackend | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    rt = runtime_config or RuntimeConfig.from_env(cfg.paths.project_root)

    if auto_migrate:
        run_migrations(rt.database_url, project_root=cfg.paths.project_root)

    engine = create_db_engine(
        rt.database_url,
        pool_size=rt.db_pool_size,
        max_overflow=rt.db_max_overflow,
        pool_timeout=rt.db_pool_timeout_seconds,
    )
    session_factory = create_session_factory(engine)

    if rt.demo_mode and auto_migrate:
        with session_factory() as db:
            ensure_demo_workspace(db, settings=cfg, runtime=rt)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        engine.dispose()

    is_prod = rt.env == "production"
    app = FastAPI(
        title="Vaidh Multi-User Legal AI API",
        version="0.2.0-phase1",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )
    app.state.runtime_config = rt
    app.state.vaidh_settings = cfg
    app.state.db_engine = engine
    app.state.session_factory = session_factory
    app.state.storage_backend = storage_backend or create_storage_backend(rt)
    app.state.bm25_retriever = None
    app.state.bm25_lock = threading.Lock()
    app.state.auth_rate_limiter = SlidingWindowRateLimiter(
        max_attempts=rt.auth_rate_limit_max_attempts,
        window_seconds=rt.auth_rate_limit_window_seconds,
    )
    app.state.processing_rate_limiter = SlidingWindowRateLimiter(
        max_attempts=rt.processing_rate_limit_max_attempts,
        window_seconds=rt.processing_rate_limit_window_seconds,
    )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        error_id = uuid.uuid4().hex[:12]
        logger.error("Unhandled API exception [%s]: %s", error_id, type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error.", "error_id": error_id},
        )

    @app.middleware("http")
    async def _security_and_body_limit_middleware(request: Request, call_next):
        if request.method.upper() in {"POST", "PUT", "PATCH"}:
            is_upload = _is_document_upload_path(request.url.path)
            raw_cl = request.headers.get("content-length")
            max_allowed = (
                (rt.max_upload_file_bytes + rt.max_upload_multipart_overhead_bytes)
                if is_upload
                else rt.max_request_body_bytes
            )
            if raw_cl is not None:
                try:
                    if int(raw_cl) > max_allowed:
                        return JSONResponse(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            content={"detail": "Request payload exceeds maximum allowed size."},
                        )
                except ValueError:
                    return JSONResponse(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        content={"detail": "Invalid Content-Length header."},
                    )
            if not is_upload:
                body_chunks: list[bytes] = []
                total = 0
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > rt.max_request_body_bytes:
                        return JSONResponse(
                            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                            content={"detail": "Request payload exceeds maximum allowed size."},
                        )
                    body_chunks.append(chunk)
                request._body = b"".join(body_chunks)

        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        if request.url.path.startswith("/api/v1/"):
            response.headers["Cache-Control"] = "no-store"
            response.headers["Pragma"] = "no-cache"
        if is_prod:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(rt.cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token"],
    )

    @app.get("/healthz")
    def healthz(db: Session = Depends(get_db), runtime: RuntimeConfig = Depends(get_runtime_config)) -> dict[str, Any]:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "db": "connected", "demo_mode": runtime.demo_mode}

    # -----------------------------------------------------------------------
    # Authentication Endpoints
    # -----------------------------------------------------------------------
    @app.post("/api/v1/auth/register", response_model=AuthSessionResponse, status_code=status.HTTP_201_CREATED)
    def register(
        request: Request,
        payload: RegisterRequest,
        response: Response,
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> AuthSessionResponse:
        email_norm = payload.email.strip().lower()
        _enforce_rate_limit(app, scope="register", ip=get_client_ip(request, runtime), identifier=email_norm)

        existing = db.scalar(select(User).where(User.email == email_norm))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Unable to register with the supplied account details.",
            )

        try:
            pw_hash = hash_password(payload.password)
        except PasswordPolicyError as exc:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

        user = User(
            email=email_norm,
            full_name=payload.full_name.strip(),
            password_hash=pw_hash,
            is_active=True,
            is_demo_user=False,
        )
        db.add(user)
        try:
            db.flush()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Unable to register with the supplied account details.",
            ) from exc

        org_name = (payload.organization_name or f"{user.full_name} Workspace").strip()
        org = Organization(slug=_slugify(org_name), name=org_name, is_demo=False)
        db.add(org)
        db.flush()

        db.add(OrganizationMembership(organization_id=org.id, user_id=user.id, role="owner"))
        sess, raw_token = create_user_session(
            db, user_id=user.id, secret=runtime.session_secret, ttl_hours=runtime.session_ttl_hours
        )
        record_db_audit(
            db,
            event_type="auth_register",
            outcome="allowed",
            user_id=user.id,
            organization_id=org.id,
            reason="Registered new user account and default private organization.",
        )
        db.commit()

        csrf_token = _set_session_cookies(response, raw_token=raw_token, runtime=runtime)
        return AuthSessionResponse(
            access_token=raw_token,
            csrf_token=csrf_token,
            expires_at=sess.expires_at,
            user=_to_user_resp(user),
            organizations=_list_user_orgs(db, user.id),
        )

    @app.post("/api/v1/auth/login", response_model=AuthSessionResponse)
    def login(
        request: Request,
        payload: LoginRequest,
        response: Response,
        vaidh_session: str | None = Cookie(default=None),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> AuthSessionResponse:
        email_norm = payload.email.strip().lower()
        _enforce_rate_limit(app, scope="login", ip=get_client_ip(request, runtime), identifier=email_norm)

        user = db.scalar(select(User).where(User.email == email_norm))
        if user is None:
            verify_dummy_password(payload.password)
            pw_ok = False
        else:
            pw_ok = verify_password(payload.password, user.password_hash)

        if user is None or not pw_ok or not user.is_active:
            record_db_audit(
                db,
                event_type="auth_login_failed",
                outcome="failed",
                user_id=user.id if user else None,
                reason="Invalid email or password during login attempt.",
            )
            db.commit()
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

        if vaidh_session:
            revoke_session_by_raw_token(db, raw_token=vaidh_session, secret=runtime.session_secret)

        sess, raw_token = create_user_session(
            db, user_id=user.id, secret=runtime.session_secret, ttl_hours=runtime.session_ttl_hours
        )
        record_db_audit(
            db,
            event_type="auth_login_success",
            outcome="allowed",
            user_id=user.id,
            reason="User authenticated with Argon2id password.",
        )
        db.commit()

        csrf_token = _set_session_cookies(response, raw_token=raw_token, runtime=runtime)
        return AuthSessionResponse(
            access_token=raw_token,
            csrf_token=csrf_token,
            expires_at=sess.expires_at,
            user=_to_user_resp(user),
            organizations=_list_user_orgs(db, user.id),
        )

    @app.post("/api/v1/auth/logout")
    def logout(
        response: Response,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> dict[str, str]:
        user, sess = auth
        revoke_session(db, sess)
        record_db_audit(
            db,
            event_type="auth_logout",
            outcome="allowed",
            user_id=user.id,
            reason="Session revoked upon explicit user logout.",
        )
        db.commit()
        _clear_session_cookies(response, runtime=runtime)
        return {"status": "logged_out"}

    @app.get("/api/v1/auth/me", response_model=MeResponse)
    def me(
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> MeResponse:
        user, _ = auth
        return MeResponse(
            user=_to_user_resp(user),
            organizations=_list_user_orgs(db, user.id),
            demo_mode=runtime.demo_mode,
        )

    # -----------------------------------------------------------------------
    # Organization & Dynamic Matter Management (Strict Backend ACLs)
    # -----------------------------------------------------------------------
    @app.post("/api/v1/organizations", response_model=OrganizationSummary, status_code=status.HTTP_201_CREATED)
    def create_organization(
        payload: CreateOrganizationRequest,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
    ) -> OrganizationSummary:
        user, _ = auth
        org = Organization(slug=_slugify(payload.name), name=payload.name.strip(), is_demo=False)
        db.add(org)
        db.flush()
        db.add(OrganizationMembership(organization_id=org.id, user_id=user.id, role="owner"))
        record_db_audit(
            db,
            event_type="organization_created",
            outcome="allowed",
            user_id=user.id,
            organization_id=org.id,
            reason="Created private organization.",
        )
        db.commit()
        return OrganizationSummary(id=org.id, slug=org.slug, name=org.name, role="owner", is_demo=org.is_demo)

    @app.get("/api/v1/organizations", response_model=list[OrganizationSummary])
    def list_organizations(
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> list[OrganizationSummary]:
        user, _ = auth
        orgs = _list_user_orgs(db, user.id)
        if not runtime.demo_mode:
            orgs = [o for o in orgs if not o.is_demo]
        return orgs

    @app.post("/api/v1/matters", response_model=MatterResponse, status_code=status.HTTP_201_CREATED)
    def create_matter(
        payload: CreateMatterRequest,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
    ) -> MatterResponse:
        user, _ = auth
        try:
            require_org_membership(db, user_id=user.id, organization_id=payload.organization_id, min_role="lawyer")
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        existing = db.scalar(
            select(Matter).where(
                Matter.organization_id == payload.organization_id,
                Matter.matter_code == payload.matter_code,
            )
        )
        if existing is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Matter code already exists in organization.")

        matter = Matter(
            organization_id=payload.organization_id,
            matter_code=payload.matter_code,
            title=payload.title.strip(),
            description=payload.description,
            status="active",
            is_demo=False,
            created_by_user_id=user.id,
        )
        db.add(matter)
        try:
            db.flush()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Matter code already exists in organization.",
            ) from exc
        db.add(
            MatterMembership(
                matter_id=matter.id,
                organization_id=matter.organization_id,
                user_id=user.id,
                role="owner",
                granted_by_user_id=user.id,
            )
        )
        record_db_audit(
            db,
            event_type="matter_created",
            outcome="allowed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="matter",
            target_resource_id=matter.id,
            reason="Created new dynamic matter with owner membership.",
        )
        db.commit()
        return MatterResponse(
            id=matter.id,
            organization_id=matter.organization_id,
            matter_code=matter.matter_code,
            title=matter.title,
            description=matter.description,
            status=matter.status,
            is_demo=matter.is_demo,
            my_role="owner",
            created_at=matter.created_at,
            updated_at=matter.updated_at,
        )

    @app.get("/api/v1/matters", response_model=list[MatterResponse])
    def list_my_matters(
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> list[MatterResponse]:
        user, _ = auth
        stmt = (
            select(Matter, MatterMembership)
            .join(MatterMembership, MatterMembership.matter_id == Matter.id)
            .join(
                OrganizationMembership,
                (OrganizationMembership.organization_id == Matter.organization_id)
                & (OrganizationMembership.user_id == user.id),
            )
            .where(MatterMembership.user_id == user.id)
            .order_by(Matter.created_at.desc())
        )
        rows = db.execute(stmt).all()
        out: list[MatterResponse] = []
        for m, mm in rows:
            if m.is_demo and not runtime.demo_mode:
                continue
            out.append(
                MatterResponse(
                    id=m.id,
                    organization_id=m.organization_id,
                    matter_code=m.matter_code,
                    title=m.title,
                    description=m.description,
                    status=m.status,
                    is_demo=m.is_demo,
                    my_role=mm.role,
                    created_at=m.created_at,
                    updated_at=m.updated_at,
                )
            )
        return out

    @app.get("/api/v1/matters/{matter_id}", response_model=MatterResponse)
    def get_matter(
        matter_id: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> MatterResponse:
        user, _ = auth
        try:
            matter, _, mm = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="viewer", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        return MatterResponse(
            id=matter.id,
            organization_id=matter.organization_id,
            matter_code=matter.matter_code,
            title=matter.title,
            description=matter.description,
            status=matter.status,
            is_demo=matter.is_demo,
            my_role=mm.role,
            created_at=matter.created_at,
            updated_at=matter.updated_at,
        )

    @app.patch("/api/v1/matters/{matter_id}", response_model=MatterResponse)
    def update_matter(
        matter_id: str,
        payload: UpdateMatterRequest,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> MatterResponse:
        user, _ = auth
        try:
            matter, _, mm = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="editor", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        if payload.title is not None:
            matter.title = payload.title.strip()
        if payload.description is not None:
            matter.description = payload.description
        if payload.status is not None:
            matter.status = payload.status
        record_db_audit(
            db,
            event_type="matter_updated",
            outcome="allowed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="matter",
            target_resource_id=matter.id,
            reason="Updated authorized matter metadata.",
        )
        db.commit()
        db.refresh(matter)
        return MatterResponse(
            id=matter.id,
            organization_id=matter.organization_id,
            matter_code=matter.matter_code,
            title=matter.title,
            description=matter.description,
            status=matter.status,
            is_demo=matter.is_demo,
            my_role=mm.role,
            created_at=matter.created_at,
            updated_at=matter.updated_at,
        )

    @app.post("/api/v1/matters/{matter_id}/members", status_code=status.HTTP_201_CREATED)
    def add_matter_member(
        matter_id: str,
        payload: GrantMatterMemberRequest,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> dict[str, str]:
        user, _ = auth
        try:
            matter, _, _ = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="owner", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        target_user = db.scalar(select(User).where(User.email == payload.email.strip().lower()))
        target_org_mem = (
            db.scalar(
                select(OrganizationMembership).where(
                    OrganizationMembership.organization_id == matter.organization_id,
                    OrganizationMembership.user_id == target_user.id,
                )
            )
            if target_user is not None
            else None
        )
        if target_user is None or target_org_mem is None:
            record_db_audit(
                db,
                event_type="cross_org_grant_blocked",
                outcome="blocked",
                user_id=user.id,
                organization_id=matter.organization_id,
                active_matter_id=matter.id,
                target_resource_type="user",
                target_resource_id=target_user.id if target_user else None,
                reason="Blocked granting matter membership: target user unavailable or outside owning organization.",
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Unable to grant access: target user is unavailable or does not belong to the matter's organization.",
            )

        existing = db.scalar(
            select(MatterMembership).where(
                MatterMembership.matter_id == matter.id,
                MatterMembership.user_id == target_user.id,
            )
        )
        if (
            existing is not None
            and existing.role == "owner"
            and payload.role != "owner"
        ):
            owner_count = db.scalar(
                select(func.count())
                .select_from(MatterMembership)
                .where(MatterMembership.matter_id == matter.id, MatterMembership.role == "owner")
            )
            if (owner_count or 0) <= 1:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Cannot demote the last remaining owner of a matter.",
                )

        if existing is None:
            db.add(
                MatterMembership(
                    matter_id=matter.id,
                    organization_id=matter.organization_id,
                    user_id=target_user.id,
                    role=payload.role,
                    granted_by_user_id=user.id,
                )
            )
        else:
            existing.role = payload.role
        record_db_audit(
            db,
            event_type="matter_member_granted",
            outcome="allowed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="user",
            target_resource_id=target_user.id,
            reason=f"Granted matter role '{payload.role}'.",
        )
        db.commit()
        return {"matter_id": matter.id, "user_id": target_user.id, "role": payload.role}

    # -----------------------------------------------------------------------
    # Matter-Scoped Documents, Immutable Versions & Citations
    # -----------------------------------------------------------------------
    @app.post(
        "/api/v1/matters/{matter_id}/documents/versions",
        response_model=DocumentVersionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def register_matter_document_version(
        matter_id: str,
        payload: RegisterDocumentVersionRequest,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> DocumentVersionResponse:
        user, _ = auth
        try:
            matter, _, _ = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="editor", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        if payload.extracted_text is not None and len(payload.extracted_text) > runtime.max_extracted_text_chars:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"extracted_text exceeds maximum length ({runtime.max_extracted_text_chars} characters).",
            )

        doc = db.scalar(
            select(Document).where(Document.matter_id == matter.id, Document.document_key == payload.document_key)
        )
        if doc is None:
            doc = Document(
                organization_id=matter.organization_id,
                matter_id=matter.id,
                document_key=payload.document_key,
                title=payload.title.strip(),
                document_type=payload.document_type,
                created_by_user_id=user.id,
            )
            db.add(doc)
            try:
                db.flush()
            except IntegrityError:
                db.rollback()
                doc = db.scalar(
                    select(Document).where(Document.matter_id == matter.id, Document.document_key == payload.document_key)
                )
                if doc is None:
                    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Document key conflict.")
        else:
            locked_doc = _lock_document_for_write(db, doc.id)
            if locked_doc is not None:
                doc = locked_doc
            if doc.lifecycle_state != "active":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Archived documents cannot receive new versions.",
                )

        existing_ver = db.scalar(
            select(DocumentVersion).where(
                DocumentVersion.document_id == doc.id,
                DocumentVersion.version_label == payload.version_label,
            )
        )
        if existing_ver is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Version label already exists for document.")

        existing_vers = list(
            db.scalars(
                select(DocumentVersion).where(DocumentVersion.document_id == doc.id)
            ).all()
        )
        next_ver_num = max((int(getattr(v, "version_number", 0) or 0) for v in existing_vers), default=0) + 1

        prev_active = next((v for v in existing_vers if v.is_active), None)
        if payload.make_active and prev_active is not None:
            prev_active.is_active = False
            db.flush()

        ver = DocumentVersion(
            document_id=doc.id,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            version_label=payload.version_label,
            version_number=next_ver_num,
            filename=pathlib.Path(payload.filename).name,
            storage_uri=payload.storage_uri,
            sha256=payload.sha256.lower(),
            is_active=payload.make_active,
            revision_of_version_id=prev_active.id if prev_active else None,
            extracted_text=payload.extracted_text,
            metadata_json={"registered_by": user.id, "version_number": next_ver_num},
        )
        db.add(ver)
        try:
            db.flush()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Version conflict: duplicate version label or concurrent active version update.",
            ) from exc
        if payload.make_active:
            doc.active_version_id = ver.id

        record_db_audit(
            db,
            event_type="document_version_registered",
            outcome="allowed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="document_version",
            target_resource_id=ver.id,
            reason=f"Registered immutable version '{ver.version_label}'.",
        )
        db.commit()
        return DocumentVersionResponse(
            id=ver.id,
            document_id=ver.document_id,
            matter_id=ver.matter_id,
            organization_id=ver.organization_id,
            version_label=ver.version_label,
            version_number=ver.version_number,
            filename=ver.filename,
            sha256=ver.sha256,
            is_active=ver.is_active,
            revision_of_version_id=ver.revision_of_version_id,
            created_at=ver.created_at,
        )

    async def _parse_bounded_pdf_upload(
        *,
        matter_id: str,
        request: Request,
        user: User,
        db: Session,
        runtime: RuntimeConfig,
    ):
        try:
            await run_in_threadpool(
                require_matter_access,
                db,
                user_id=user.id,
                matter_id=matter_id,
                min_role="editor",
                demo_mode=runtime.demo_mode,
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        content_type_header = (request.headers.get("content-type") or "").strip().lower()
        if not content_type_header.startswith("multipart/form-data"):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Content-Type must be 'multipart/form-data'.",
            )

        max_envelope_bytes = runtime.max_upload_file_bytes + runtime.max_upload_multipart_overhead_bytes
        _install_bounded_upload_receive(request, max_total_bytes=max_envelope_bytes)

        try:
            form = await request.form(
                max_files=runtime.max_upload_multipart_files,
                max_fields=runtime.max_upload_multipart_fields,
                max_part_size=runtime.max_upload_field_bytes,
            )
        except _UploadPayloadTooLargeError as exc:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail="Upload request body exceeds maximum allowed size.",
            ) from exc

        try:
            upload_obj = form.get("file")
            if not isinstance(upload_obj, StarletteUploadFile):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Missing required PDF 'file' field.",
                )

            extra_files = [
                k for k, v in form.multi_items() if isinstance(v, StarletteUploadFile) and k != "file"
            ]
            if extra_files or len(form.getlist("file")) != 1:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Exactly one PDF file upload under 'file' is permitted.",
                )
            return form, upload_obj
        except Exception:
            await form.close()
            raise

    def _opt_form_str(form, key: str, default: str | None = None) -> str | None:
        val = form.get(key)
        if val is None:
            return default
        if not isinstance(val, str):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Form field '{key}' must be text.",
            )
        return val

    @app.get("/api/v1/matters/{matter_id}/documents", response_model=list[DocumentSummaryResponse])
    def list_documents_in_matter(
        matter_id: str,
        include_archived: bool = True,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> list[DocumentSummaryResponse]:
        user, _ = auth
        return list_matter_documents(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            include_archived=include_archived,
        )

    @app.post(
        "/api/v1/matters/{matter_id}/documents/upload",
        response_model=UploadedDocumentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_matter_pdf(
        matter_id: str,
        request: Request,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
        storage: ObjectStorageBackend = Depends(get_storage_backend),
    ) -> UploadedDocumentResponse:
        user, _ = auth
        form, upload_obj = await _parse_bounded_pdf_upload(
            matter_id=matter_id,
            request=request,
            user=user,
            db=db,
            runtime=runtime,
        )
        try:
            title_val = _opt_form_str(form, "title", None)
            doc_key_val = _opt_form_str(form, "document_key", None)
            doc_type_val = _opt_form_str(form, "document_type", "client_document") or "client_document"
            allow_dup_val = _parse_bool_form(
                _opt_form_str(form, "allow_duplicate", None),
                default=False,
                field_name="allow_duplicate",
            )

            return await run_in_threadpool(
                upload_matter_document,
                db,
                storage=storage,
                runtime=runtime,
                user=user,
                matter_id=matter_id,
                upload_file=upload_obj,
                title=title_val,
                document_key=doc_key_val,
                document_type=doc_type_val,
                allow_duplicate=allow_dup_val,
            )
        finally:
            await form.close()

    @app.post(
        "/api/v1/matters/{matter_id}/documents/{document_id}/versions/upload",
        response_model=UploadedDocumentResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_document_version_pdf(
        matter_id: str,
        document_id: str,
        request: Request,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
        storage: ObjectStorageBackend = Depends(get_storage_backend),
    ) -> UploadedDocumentResponse:
        user, _ = auth
        form, upload_obj = await _parse_bounded_pdf_upload(
            matter_id=matter_id,
            request=request,
            user=user,
            db=db,
            runtime=runtime,
        )
        try:
            ver_label_val = _opt_form_str(form, "version_label", None)
            make_active_val = _parse_bool_form(
                _opt_form_str(form, "make_active", None),
                default=True,
                field_name="make_active",
            )
            allow_dup_val = _parse_bool_form(
                _opt_form_str(form, "allow_duplicate", None),
                default=False,
                field_name="allow_duplicate",
            )

            return await run_in_threadpool(
                upload_document_version,
                db,
                storage=storage,
                runtime=runtime,
                user=user,
                matter_id=matter_id,
                document_id=document_id,
                upload_file=upload_obj,
                version_label=ver_label_val,
                make_active=make_active_val,
                allow_duplicate=allow_dup_val,
            )
        finally:
            await form.close()

    @app.post(
        "/api/v1/matters/{matter_id}/documents/{document_id}/archive",
        response_model=DocumentSummaryResponse,
    )
    def archive_document_endpoint(
        matter_id: str,
        document_id: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> DocumentSummaryResponse:
        user, _ = auth
        return archive_matter_document(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            document_id=document_id,
        )

    @app.get(
        "/api/v1/matters/{matter_id}/documents/{document_id}/versions/{version_id}/processing",
        response_model=DocumentProcessingStatusResponse,
    )
    def get_document_version_processing_endpoint(
        matter_id: str,
        document_id: str,
        version_id: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> DocumentProcessingStatusResponse:
        user, _ = auth
        return get_document_version_processing_status(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            document_id=document_id,
            version_id=version_id,
        )

    @app.post(
        "/api/v1/matters/{matter_id}/documents/{document_id}/versions/{version_id}/process",
        response_model=ProcessingJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def process_document_version_endpoint(
        matter_id: str,
        document_id: str,
        version_id: str,
        request: Request,
        payload: ProcessDocumentVersionRequest | None = None,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> ProcessingJobResponse:
        user, _ = auth
        _enforce_rate_limit(
            app,
            scope="doc_process",
            ip=get_client_ip(request, runtime),
            identifier=f"{user.id}:{matter_id}",
            limiter=app.state.processing_rate_limiter,
            detail="Too many document processing requests. Please try again later.",
        )
        req_opts = payload or ProcessDocumentVersionRequest()
        return dispatch_document_version_processing_job(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            document_id=document_id,
            version_id=version_id,
            language=req_opts.language,
            force_ocr=req_opts.force_ocr,
            priority=req_opts.priority,
            retry_only=False,
        )

    @app.post(
        "/api/v1/matters/{matter_id}/documents/{document_id}/versions/{version_id}/process/retry",
        response_model=ProcessingJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def retry_document_version_processing_endpoint(
        matter_id: str,
        document_id: str,
        version_id: str,
        request: Request,
        payload: ProcessDocumentVersionRequest | None = None,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> ProcessingJobResponse:
        user, _ = auth
        _enforce_rate_limit(
            app,
            scope="doc_process_retry",
            ip=get_client_ip(request, runtime),
            identifier=f"{user.id}:{matter_id}",
            limiter=app.state.processing_rate_limiter,
            detail="Too many document processing requests. Please try again later.",
        )
        req_opts = payload or ProcessDocumentVersionRequest()
        return dispatch_document_version_processing_job(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            document_id=document_id,
            version_id=version_id,
            language=req_opts.language,
            force_ocr=req_opts.force_ocr,
            priority=req_opts.priority,
            retry_only=True,
        )

    @app.get(
        "/api/v1/matters/{matter_id}/processing-jobs",
        response_model=ProcessingJobListResponse,
    )
    def list_processing_jobs_endpoint(
        matter_id: str,
        status_filter: str | None = Query(default=None, alias="status"),
        document_id: str | None = Query(default=None),
        version_id: str | None = Query(default=None),
        queued_from: datetime | None = Query(default=None),
        queued_to: datetime | None = Query(default=None),
        limit: int = Query(default=25, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=10000),
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> ProcessingJobListResponse:
        user, _ = auth
        return list_matter_processing_jobs(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            status_filter=status_filter,
            document_id=document_id,
            version_id=version_id,
            queued_from=queued_from,
            queued_to=queued_to,
            limit=limit,
            offset=offset,
        )

    @app.get(
        "/api/v1/matters/{matter_id}/processing-jobs/{job_id}",
        response_model=ProcessingJobResponse,
    )
    def get_processing_job_endpoint(
        matter_id: str,
        job_id: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> ProcessingJobResponse:
        user, _ = auth
        return get_matter_processing_job(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            job_id=job_id,
        )

    @app.post(
        "/api/v1/matters/{matter_id}/processing-jobs/{job_id}/retry",
        response_model=ProcessingJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def retry_processing_job_endpoint(
        matter_id: str,
        job_id: str,
        request: Request,
        payload: ProcessDocumentVersionRequest | None = None,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> ProcessingJobResponse:
        user, _ = auth
        _enforce_rate_limit(
            app,
            scope="doc_process_retry",
            ip=get_client_ip(request, runtime),
            identifier=f"{user.id}:{matter_id}",
            limiter=app.state.processing_rate_limiter,
            detail="Too many document processing requests. Please try again later.",
        )
        return retry_matter_processing_job(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            job_id=job_id,
            language=payload.language if payload is not None else None,
            force_ocr=payload.force_ocr if payload is not None else None,
            priority=payload.priority if payload is not None else None,
        )

    @app.get("/api/v1/matters/{matter_id}/documents/{document_id}/versions/{version_id}/download")
    def download_document_version(
        matter_id: str,
        document_id: str,
        version_id: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
        storage: ObjectStorageBackend = Depends(get_storage_backend),
    ) -> StreamingResponse:
        user, _ = auth
        stream, byte_size, filename, media_type = prepare_authorized_download(
            db,
            storage=storage,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            document_id=document_id,
            version_id=version_id,
        )
        return StreamingResponse(
            stream,
            media_type=media_type,
            headers={
                "Content-Disposition": build_content_disposition(filename),
                "Content-Length": str(byte_size),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/v1/matters/{matter_id}/documents/{document_id}/versions", response_model=list[DocumentVersionResponse])
    def list_document_versions(
        matter_id: str,
        document_id: str,
        include_incomplete: bool = False,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> list[DocumentVersionResponse]:
        user, _ = auth
        return list_document_versions_for_matter(
            db,
            runtime=runtime,
            user=user,
            matter_id=matter_id,
            document_id=document_id,
            include_incomplete=include_incomplete,
        )

    @app.post(
        "/api/v1/matters/{matter_id}/documents/{document_id}/versions/{version_id}/activate",
        response_model=DocumentVersionResponse,
    )
    def activate_document_version(
        matter_id: str,
        document_id: str,
        version_id: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> DocumentVersionResponse:
        user, _ = auth
        try:
            matter, _, _ = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="editor", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        doc = _lock_document_for_write(db, document_id)
        if doc is None or doc.matter_id != matter.id or doc.organization_id != matter.organization_id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found in authorized matter.")
        if doc.lifecycle_state != "active":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Archived documents cannot change active versions.",
            )

        target = db.scalar(
            select(DocumentVersion).where(
                DocumentVersion.id == version_id,
                DocumentVersion.document_id == document_id,
                DocumentVersion.matter_id == matter.id,
                DocumentVersion.organization_id == matter.organization_id,
            )
        )
        if target is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Version not found in authorized matter.")

        for v in db.scalars(
            select(DocumentVersion).where(
                DocumentVersion.document_id == document_id,
                DocumentVersion.matter_id == matter.id,
                DocumentVersion.is_active.is_(True),
            )
        ).all():
            if v.id != target.id:
                v.is_active = False
        db.flush()
        target.is_active = True
        doc.active_version_id = target.id

        record_db_audit(
            db,
            event_type="version_activated",
            outcome="allowed",
            user_id=user.id,
            organization_id=matter.organization_id,
            active_matter_id=matter.id,
            target_resource_type="document_version",
            target_resource_id=target.id,
            reason=f"Switched active document version to '{target.version_label}'.",
        )
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Concurrent version activation conflict.",
            ) from exc
        return DocumentVersionResponse(
            id=target.id,
            document_id=target.document_id,
            matter_id=target.matter_id,
            organization_id=target.organization_id,
            version_label=target.version_label,
            filename=target.filename,
            sha256=target.sha256,
            is_active=target.is_active,
            created_at=target.created_at,
        )

    @app.post(
        "/api/v1/matters/{matter_id}/citations",
        response_model=CitationResolutionResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_citation(
        matter_id: str,
        payload: CreateCitationRequest,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> CitationResolutionResponse:
        user, _ = auth
        try:
            matter, _, _ = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="editor", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        ver = db.scalar(
            select(DocumentVersion).where(
                DocumentVersion.id == payload.document_version_id,
                DocumentVersion.document_id == payload.document_id,
                DocumentVersion.matter_id == matter.id,
                DocumentVersion.organization_id == matter.organization_id,
            )
        )
        if ver is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document version not found in matter.")

        src_text = ver.extracted_text or ""
        if payload.offset_end > len(src_text) or payload.offset_start >= payload.offset_end:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="Invalid citation offsets.")
        quoted = src_text[payload.offset_start : payload.offset_end]

        existing_cit = db.scalar(
            select(Citation).where(
                Citation.matter_id == matter.id,
                Citation.citation_key == payload.citation_key,
            )
        )
        if existing_cit is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Citation key already exists in this matter.")

        cit = Citation(
            citation_key=payload.citation_key,
            organization_id=matter.organization_id,
            matter_id=matter.id,
            document_id=ver.document_id,
            document_version_id=ver.id,
            page=payload.page,
            offset_start=payload.offset_start,
            offset_end=payload.offset_end,
            quoted_text=quoted,
            created_by_user_id=user.id,
        )
        db.add(cit)
        try:
            db.commit()
        except IntegrityError as exc:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Citation key already exists in this matter.",
            ) from exc
        return resolve_citation(matter_id=matter.id, citation_key=cit.citation_key, auth=auth, db=db, runtime=runtime)

    @app.get("/api/v1/matters/{matter_id}/citations/{citation_key}", response_model=CitationResolutionResponse)
    def resolve_citation(
        matter_id: str,
        citation_key: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> CitationResolutionResponse:
        user, _ = auth
        try:
            matter, _, _ = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="viewer", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        cit = db.scalar(
            select(Citation).where(
                Citation.citation_key == citation_key,
                Citation.matter_id == matter.id,
                Citation.organization_id == matter.organization_id,
            )
        )
        if cit is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Citation not found in authorized matter.")

        cited_ver = db.scalar(
            select(DocumentVersion).where(
                DocumentVersion.id == cit.document_version_id,
                DocumentVersion.matter_id == matter.id,
                DocumentVersion.organization_id == matter.organization_id,
            )
        )
        active_ver = db.scalar(
            select(DocumentVersion).where(
                DocumentVersion.document_id == cit.document_id,
                DocumentVersion.matter_id == matter.id,
                DocumentVersion.organization_id == matter.organization_id,
                DocumentVersion.is_active.is_(True),
            )
        )
        is_sup = active_ver is not None and active_ver.id != cit.document_version_id
        notice = (
            f"Note: citation points to {cited_ver.version_label} ({cited_ver.filename}); "
            f"newer active version {active_ver.version_label} ({active_ver.filename}) exists."
            if is_sup and cited_ver and active_ver
            else None
        )
        return CitationResolutionResponse(
            citation_key=cit.citation_key,
            matter_id=cit.matter_id,
            organization_id=cit.organization_id,
            document_id=cit.document_id,
            cited_version_id=cit.document_version_id,
            cited_version_label=cited_ver.version_label if cited_ver else "unknown",
            active_version_id=active_ver.id if active_ver else None,
            active_version_label=active_ver.version_label if active_ver else None,
            is_superseded=is_sup,
            superseded_notice=notice,
            page=cit.page,
            offset_start=cit.offset_start,
            offset_end=cit.offset_end,
            quoted_text=cit.quoted_text,
        )

    @app.get("/api/v1/matters/{matter_id}/audit-events", response_model=list[AuditEventResponse])
    def get_matter_audit_events(
        matter_id: str,
        auth: tuple[User, UserSession] = Depends(get_current_user_session),
        db: Session = Depends(get_db),
        runtime: RuntimeConfig = Depends(get_runtime_config),
    ) -> list[AuditEventResponse]:
        user, _ = auth
        try:
            matter, _, _ = require_matter_access(
                db, user_id=user.id, matter_id=matter_id, min_role="owner", demo_mode=runtime.demo_mode
            )
        except ClientIsolationError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        events = db.scalars(
            select(SecurityAuditEvent)
            .where(
                SecurityAuditEvent.organization_id == matter.organization_id,
                (SecurityAuditEvent.active_matter_id == matter.id)
                | (SecurityAuditEvent.target_matter_id == matter.id),
            )
            .order_by(SecurityAuditEvent.created_at.desc())
            .limit(100)
        ).all()
        return [
            AuditEventResponse(
                id=e.id,
                created_at=e.created_at,
                event_type=e.event_type,
                outcome=e.outcome,
                user_id=e.user_id,
                organization_id=e.organization_id,
                active_matter_id=e.active_matter_id,
                target_resource_type=e.target_resource_type,
                target_resource_id=e.target_resource_id,
                target_matter_id=e.target_matter_id,
                reason=e.reason,
                metadata_json=e.metadata_json,
            )
            for e in events
        ]

    # -----------------------------------------------------------------------
    # Shared Read-Only Public Legal Corpus Endpoints
    # -----------------------------------------------------------------------
    @app.get("/api/v1/public-corpus/status")
    def public_corpus_status(
        _auth: tuple[User, UserSession] = Depends(get_current_user_session),
        vaidh_cfg: VaidhSettings = Depends(get_vaidh_settings),
    ) -> dict[str, Any]:
        bm25_path = vaidh_cfg.paths.indexes_dir / "bm25_index.pkl"
        return {
            "scope": "public_shared",
            "read_only": True,
            "bm25_ready": bm25_path.exists(),
        }

    @app.post("/api/v1/public-corpus/search")
    def public_corpus_search(
        payload: PublicSearchRequest,
        _auth: tuple[User, UserSession] = Depends(get_current_user_session),
        vaidh_cfg: VaidhSettings = Depends(get_vaidh_settings),
    ) -> dict[str, Any]:
        from vaidh.retrieval import BM25Retriever, SearchFilters

        bm25_path = vaidh_cfg.paths.indexes_dir / "bm25_index.pkl"
        if not bm25_path.exists():
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Public corpus BM25 index is not built.",
            )
        if app.state.bm25_retriever is None:
            with app.state.bm25_lock:
                if app.state.bm25_retriever is None:
                    app.state.bm25_retriever = BM25Retriever.load(bm25_path)

        filters = SearchFilters(
            court=payload.court,
            decision_date_to=payload.decision_date_to,
            document_type=payload.document_type,
        )
        hits = app.state.bm25_retriever.search(payload.query, top_k=payload.top_k, filters=filters)
        return {
            "scope": "public_shared",
            "read_only": True,
            "query": payload.query,
            "results": [
                {
                    "rank": h.rank,
                    "score": h.score,
                    "document_id": h.document_id,
                    "chunk_id": h.chunk_id,
                    "title": h.title,
                    "court": h.court,
                    "decision_date": h.decision_date,
                    "document_type": h.document_type,
                    "offset_start": h.offset_start,
                    "offset_end": h.offset_end,
                    "text": h.text,
                }
                for h in hits
            ],
        }

    return app


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str):
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app(auto_migrate=False)
        return _DEFAULT_APP
    raise AttributeError(name)
