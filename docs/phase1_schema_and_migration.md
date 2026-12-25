# Phase 1 Database Schema, Auth & Migration Strategy

## 1. Existing Interfaces Inspected
- `src/vaidh/ingestion/version_manager.py` (`VersionManager`): SQLite-only tables (`document_versions`, `citations`), optional `active_matter_id=None`, no `users` / `organizations` / `matters` tables. Preserved as backward-compatible local/demo engine for Tasks 1–5.
- `src/vaidh/security/isolation.py` (`ClientScopeGuard`): Manifest-driven ownership for `matter-a`, `matter-b`, and `public_shared` + JSONL audit log. Note: `evaluate_claim_checks` previously called `reset_security_audit_log()`; in Phase 1 production DB audit events are strictly append-only (no reset/truncate).
- `src/vaidh/security/cache.py` (`MatterScopedCache`): Previously restricted keys via static `VALID_CACHE_SCOPES = frozenset({"matter-a", "matter-b", "public_shared"})`. Updated to validate dynamic matter identifiers (`^[a-zA-Z0-9][a-zA-Z0-9_-]{1,127}$`) safely without path traversal while keeping `matter-a`, `matter-b`, and `public_shared` valid.

## 2. Target PostgreSQL / SQLAlchemy Schema (10 Entities)
1. **`users`** (`id`, `email` unique normalized lowercase, `full_name`, `password_hash` Argon2id, `is_active`, `is_demo_user`, `created_at`, `updated_at`)
2. **`user_sessions`** (`id`, `user_id` FK->`users.id`, `token_hash` HMAC-SHA256 unique indexed, `expires_at`, `revoked_at`, `created_at`, `last_seen_at`)
3. **`organizations`** (`id`, `slug` unique indexed, `name`, `is_demo`, `created_at`)
4. **`organization_memberships`** (`id`, `organization_id` FK->`organizations.id`, `user_id` FK->`users.id`, `role`, `created_at`, unique `(organization_id, user_id)`)
5. **`matters`** (`id` dynamic UUID4 PK, `organization_id` FK->`organizations.id`, `matter_code` unique per org, `title`, `description`, `status`, `is_demo`, `created_by_user_id` FK->`users.id`, `created_at`, `updated_at`)
6. **`matter_memberships`** (`id`, `matter_id` FK->`matters.id`, `organization_id` FK->`organizations.id`, `user_id` FK->`users.id`, `role` `owner|editor|viewer`, `granted_by_user_id`, `created_at`, unique `(matter_id, user_id)`)
7. **`documents`** (`id`, `organization_id` FK, `matter_id` FK, `document_key` unique per matter, `title`, `document_type`, `active_version_id`, `created_by_user_id`, `created_at`, `updated_at`)
8. **`document_versions`** (`id`, `document_id` FK->`documents.id`, `organization_id` FK, `matter_id` FK, `version_label` unique per doc, `filename`, `storage_uri`, `sha256`, `is_active`, `revision_of_version_id` self-FK, `extracted_text`, `metadata_json`, `created_at`)
9. **`citations`** (`id`, `citation_key` unique, `organization_id` FK, `matter_id` FK, `document_id` FK, `document_version_id` FK, `page`, `offset_start`, `offset_end`, `quoted_text`, `created_by_user_id`, `created_at`)
10. **`security_audit_events`** (**strictly append-only**: `id`, `created_at`, `event_type`, `outcome`, `user_id`, `organization_id`, `active_matter_id`, `target_resource_type`, `target_resource_id`, `target_matter_id`, `reason`, `metadata_json` — never exposes passwords, tokens, private text, or raw server paths)

## 3. Migration Strategy (`alembic`)
- Root `alembic.ini` + `alembic/env.py` resolved from `VAIDH_DATABASE_URL` (supporting `postgresql+psycopg://...` in PostgreSQL deployments and `sqlite:///...` for isolated local tests).
- Initial migration `alembic/versions/0001_initial_phase1_schema.py` creates all 10 tables, foreign keys, unique constraints, and indexes using SQLAlchemy dialect-portable types (`String`, `Text`, `Boolean`, `Integer`, `DateTime(timezone=True)`, `JSON`), verified both live via SQLite execution and offline via `alembic upgrade head --sql` against PostgreSQL DDL.
