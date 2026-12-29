"""Environment-driven runtime, database, and security configuration (zero hardcoded secrets)."""

from __future__ import annotations

import ipaddress
import os
import pathlib
import secrets
from dataclasses import dataclass, field

from dotenv import load_dotenv

DEFAULT_PLACEHOLDER_SECRETS = frozenset(
    {
        "",
        "change-me",
        "change_me",
        "change_me_generate_random_secret",
        "change-me-generate-with-secrets-token-urlsafe-32",
    }
)


@dataclass(frozen=True)
class RuntimeConfig:
    """Validated runtime settings for FastAPI, SQLAlchemy/PostgreSQL, and session security."""

    env: str
    demo_mode: bool
    database_url: str
    session_secret: str
    session_ttl_hours: int
    cookie_secure: bool
    cors_origins: tuple[str, ...]
    api_host: str
    api_port: int
    auth_rate_limit_max_attempts: int = 10
    auth_rate_limit_window_seconds: int = 300
    max_request_body_bytes: int = 2_097_152
    max_upload_file_bytes: int = 20_971_520
    max_upload_multipart_overhead_bytes: int = 131_072
    max_upload_multipart_files: int = 1
    max_upload_multipart_fields: int = 8
    max_upload_field_bytes: int = 16_384
    stale_upload_grace_seconds: int = 300
    upload_lease_ttl_seconds: int = 300
    upload_lease_heartbeat_seconds: int = 60
    recovery_claim_ttl_seconds: int = 120
    processing_rate_limit_max_attempts: int = 30
    processing_rate_limit_window_seconds: int = 300
    processing_lease_ttl_seconds: int = 300
    processing_lease_heartbeat_seconds: int = 60
    processing_heartbeat_shutdown_timeout_seconds: float = 5.0
    max_ocr_pages_per_document: int = 25
    max_pdf_pages: int = 200
    max_extracted_text_chars: int = 1_000_000
    worker_id: str = ""
    worker_poll_interval_seconds: float = 1.0
    worker_reaper_interval_seconds: float = 30.0
    max_concurrent_jobs_per_org: int = 2
    processing_job_max_attempts: int = 3
    processing_retry_base_delay_seconds: float = 15.0
    processing_retry_max_delay_seconds: float = 600.0
    processing_retry_jitter_ratio: float = 0.2
    db_lock_timeout_ms: int = 2000
    db_statement_timeout_ms: int = 5000
    db_pool_size: int = 5
    db_max_overflow: int = 5
    db_pool_timeout_seconds: int = 10
    trusted_proxies: tuple[str, ...] = ()
    storage_backend: str = "local"
    storage_root: pathlib.Path = field(
        default_factory=lambda: pathlib.Path("workspace/private_documents").resolve(),
        repr=False,
    )

    @classmethod
    def from_env(
        cls,
        project_root: pathlib.Path | str | None = None,
        *,
        env_file: pathlib.Path | str | None = None,
    ) -> "RuntimeConfig":
        """Load runtime configuration from OS environment (and optional .env without overriding)."""
        if env_file is not None:
            load_dotenv(env_file, override=False)
        elif project_root is not None:
            candidate = pathlib.Path(project_root) / ".env"
            if candidate.exists():
                load_dotenv(candidate, override=False)

        env = os.environ.get("VAIDH_ENV", "development").strip().lower() or "development"
        demo_raw = os.environ.get("VAIDH_DEMO_MODE", "false").strip().lower()
        demo_mode = demo_raw in {"1", "true", "yes", "on"}

        default_sqlite_path = (
            pathlib.Path(project_root).resolve() / "workspace" / "indexes" / "vaidh_app.sqlite"
            if project_root
            else pathlib.Path("workspace/indexes/vaidh_app.sqlite").resolve()
        )
        database_url = os.environ.get("VAIDH_DATABASE_URL", "").strip()
        if not database_url:
            if env == "production":
                raise RuntimeError("VAIDH_DATABASE_URL must be explicitly set when VAIDH_ENV=production.")
            database_url = f"sqlite:///{default_sqlite_path.as_posix()}"

        raw_secret = os.environ.get("VAIDH_SESSION_SECRET", "").strip()
        if (
            raw_secret.lower() in DEFAULT_PLACEHOLDER_SECRETS
            or "change_me" in raw_secret.lower()
            or "change-me" in raw_secret.lower()
        ):
            if env == "production":
                raise RuntimeError(
                    "VAIDH_SESSION_SECRET must be set to a strong non-placeholder secret in production."
                )
            # Ephemeral CSPRNG fallback strictly for non-production local development/test runs
            raw_secret = secrets.token_urlsafe(32)

        ttl_hours = max(1, int(os.environ.get("VAIDH_SESSION_TTL_HOURS", "24")))
        cookie_secure_raw = os.environ.get(
            "VAIDH_COOKIE_SECURE", "true" if env == "production" else "false"
        ).strip().lower()
        cookie_secure = cookie_secure_raw in {"1", "true", "yes", "on"}
        if env == "production" and not cookie_secure:
            raise RuntimeError("VAIDH_COOKIE_SECURE must be true when VAIDH_ENV=production.")

        cors_raw = os.environ.get("VAIDH_CORS_ORIGINS", "http://localhost:8501")
        cors_origins = tuple(o.strip() for o in cors_raw.split(",") if o.strip())
        if any(o == "*" for o in cors_origins):
            raise RuntimeError("Wildcard '*' is forbidden in VAIDH_CORS_ORIGINS when credentials are enabled.")

        trusted_raw = os.environ.get("VAIDH_TRUSTED_PROXIES", "")
        trusted_proxies_list: list[str] = []
        for entry in trusted_raw.split(","):
            item = entry.strip()
            if not item:
                continue
            try:
                ipaddress.ip_network(item, strict=False)
            except ValueError as exc:
                raise RuntimeError(f"Invalid IP/CIDR entry in VAIDH_TRUSTED_PROXIES: {item!r}") from exc
            trusted_proxies_list.append(item)

        storage_backend = os.environ.get("VAIDH_STORAGE_BACKEND", "local").strip().lower() or "local"
        if storage_backend not in {"local", "s3"}:
            raise RuntimeError(f"Unsupported VAIDH_STORAGE_BACKEND: {storage_backend!r}. Expected 'local' or 's3'.")

        raw_storage_root = os.environ.get("VAIDH_STORAGE_ROOT", "workspace/private_documents").strip()
        if "\x00" in raw_storage_root:
            raise RuntimeError("Invalid null byte in VAIDH_STORAGE_ROOT.")
        if storage_backend == "local" and not raw_storage_root:
            raise RuntimeError("VAIDH_STORAGE_ROOT must be set when VAIDH_STORAGE_BACKEND=local.")
        root_candidate = pathlib.Path(raw_storage_root or "workspace/private_documents")
        if not root_candidate.is_absolute():
            anchor = pathlib.Path(project_root).resolve() if project_root is not None else pathlib.Path.cwd().resolve()
            root_candidate = anchor / root_candidate
        storage_root = root_candidate.resolve()

        return cls(
            env=env,
            demo_mode=demo_mode,
            database_url=database_url,
            session_secret=raw_secret,
            session_ttl_hours=ttl_hours,
            cookie_secure=cookie_secure,
            cors_origins=cors_origins,
            api_host=os.environ.get("VAIDH_API_HOST", "127.0.0.1").strip() or "127.0.0.1",
            api_port=int(os.environ.get("VAIDH_API_PORT", "8000")),
            auth_rate_limit_max_attempts=max(1, int(os.environ.get("VAIDH_AUTH_RATE_LIMIT_MAX_ATTEMPTS", "10"))),
            auth_rate_limit_window_seconds=max(
                10, int(os.environ.get("VAIDH_AUTH_RATE_LIMIT_WINDOW_SECONDS", "300"))
            ),
            max_request_body_bytes=max(1024, int(os.environ.get("VAIDH_MAX_REQUEST_BODY_BYTES", "2097152"))),
            max_upload_file_bytes=max(1024, int(os.environ.get("VAIDH_MAX_UPLOAD_FILE_BYTES", "20971520"))),
            max_upload_multipart_overhead_bytes=max(
                4096, int(os.environ.get("VAIDH_MAX_UPLOAD_MULTIPART_OVERHEAD_BYTES", "131072"))
            ),
            max_upload_multipart_files=max(1, int(os.environ.get("VAIDH_MAX_UPLOAD_MULTIPART_FILES", "1"))),
            max_upload_multipart_fields=max(1, int(os.environ.get("VAIDH_MAX_UPLOAD_MULTIPART_FIELDS", "8"))),
            max_upload_field_bytes=max(512, int(os.environ.get("VAIDH_MAX_UPLOAD_FIELD_BYTES", "16384"))),
            stale_upload_grace_seconds=max(10, int(os.environ.get("VAIDH_STALE_UPLOAD_GRACE_SECONDS", "300"))),
            upload_lease_ttl_seconds=max(10, int(os.environ.get("VAIDH_UPLOAD_LEASE_TTL_SECONDS", "300"))),
            upload_lease_heartbeat_seconds=max(
                1, int(os.environ.get("VAIDH_UPLOAD_LEASE_HEARTBEAT_SECONDS", "60"))
            ),
            recovery_claim_ttl_seconds=max(10, int(os.environ.get("VAIDH_RECOVERY_CLAIM_TTL_SECONDS", "120"))),
            processing_rate_limit_max_attempts=max(
                1, int(os.environ.get("VAIDH_PROCESSING_RATE_LIMIT_MAX_ATTEMPTS", "30"))
            ),
            processing_rate_limit_window_seconds=max(
                10, int(os.environ.get("VAIDH_PROCESSING_RATE_LIMIT_WINDOW_SECONDS", "300"))
            ),
            processing_lease_ttl_seconds=max(
                10, int(os.environ.get("VAIDH_PROCESSING_LEASE_TTL_SECONDS", "300"))
            ),
            processing_lease_heartbeat_seconds=max(
                1, int(os.environ.get("VAIDH_PROCESSING_LEASE_HEARTBEAT_SECONDS", "60"))
            ),
            processing_heartbeat_shutdown_timeout_seconds=max(
                0.05,
                float(os.environ.get("VAIDH_PROCESSING_HEARTBEAT_SHUTDOWN_TIMEOUT_SECONDS", "5.0")),
            ),
            max_ocr_pages_per_document=max(1, int(os.environ.get("VAIDH_MAX_OCR_PAGES", "25"))),
            max_pdf_pages=max(1, int(os.environ.get("VAIDH_MAX_PDF_PAGES", "200"))),
            max_extracted_text_chars=max(1000, int(os.environ.get("VAIDH_MAX_EXTRACTED_TEXT_CHARS", "1000000"))),
            worker_id=os.environ.get("VAIDH_WORKER_ID", "").strip()[:128],
            worker_poll_interval_seconds=max(
                0.05, float(os.environ.get("VAIDH_WORKER_POLL_INTERVAL_SECONDS", "1.0"))
            ),
            worker_reaper_interval_seconds=max(
                0.1, float(os.environ.get("VAIDH_WORKER_REAPER_INTERVAL_SECONDS", "30.0"))
            ),
            max_concurrent_jobs_per_org=max(
                1, int(os.environ.get("VAIDH_MAX_CONCURRENT_JOBS_PER_ORG", "2"))
            ),
            processing_job_max_attempts=max(
                1, int(os.environ.get("VAIDH_PROCESSING_JOB_MAX_ATTEMPTS", "3"))
            ),
            processing_retry_base_delay_seconds=max(
                0.0, float(os.environ.get("VAIDH_PROCESSING_RETRY_BASE_DELAY_SECONDS", "15.0"))
            ),
            processing_retry_max_delay_seconds=max(
                0.0,
                max(
                    float(os.environ.get("VAIDH_PROCESSING_RETRY_BASE_DELAY_SECONDS", "15.0")),
                    float(os.environ.get("VAIDH_PROCESSING_RETRY_MAX_DELAY_SECONDS", "600.0")),
                ),
            ),
            processing_retry_jitter_ratio=max(
                0.0, min(0.5, float(os.environ.get("VAIDH_PROCESSING_RETRY_JITTER_RATIO", "0.2")))
            ),
            db_lock_timeout_ms=max(100, int(os.environ.get("VAIDH_DB_LOCK_TIMEOUT_MS", "2000"))),
            db_statement_timeout_ms=max(500, int(os.environ.get("VAIDH_DB_STATEMENT_TIMEOUT_MS", "5000"))),
            db_pool_size=max(1, int(os.environ.get("VAIDH_DB_POOL_SIZE", "5"))),
            db_max_overflow=max(0, int(os.environ.get("VAIDH_DB_MAX_OVERFLOW", "5"))),
            db_pool_timeout_seconds=max(1, int(os.environ.get("VAIDH_DB_POOL_TIMEOUT_SECONDS", "10"))),
            trusted_proxies=tuple(trusted_proxies_list),
            storage_backend=storage_backend,
            storage_root=storage_root,
        )
