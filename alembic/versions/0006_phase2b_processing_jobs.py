"""Phase 2B.2 persistent processing_jobs schema, tenant composite FKs, and active-job uniqueness.

Revision ID: 0006_phase2b_processing_jobs
Revises: 0005_phase2a_version_integrity
Create Date: 2026-12-29 14:30:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0006_phase2b_processing_jobs"
down_revision = "0005_phase2a_version_integrity"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    op.create_table(
        "processing_jobs",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("organization_id", sa.String(length=36), nullable=False),
        sa.Column("matter_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("document_version_id", sa.String(length=36), nullable=False),
        sa.Column("requested_by_user_id", sa.String(length=36), nullable=True),
        sa.Column("parent_job_id", sa.String(length=36), nullable=True),
        sa.Column(
            "job_type",
            sa.String(length=32),
            nullable=False,
            server_default="extract_ocr_ner_chunk",
        ),
        sa.Column("language", sa.String(length=16), nullable=False, server_default="en"),
        sa.Column("force_ocr", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("status", sa.String(length=32), nullable=False, server_default="queued"),
        sa.Column("priority", sa.Integer(), nullable=False, server_default="100"),
        sa.Column("attempt_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer(), nullable=False, server_default="3"),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("queued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("dead_lettered_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("worker_id", sa.String(length=128), nullable=True),
        sa.Column("lease_token", sa.String(length=64), nullable=True),
        sa.Column("lease_epoch", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error", sa.String(length=500), nullable=True),
        sa.Column("last_error_code", sa.String(length=64), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_version_id",
            "document_id",
            "matter_id",
            "organization_id",
            "id",
            name="uq_proc_jobs_scope_id",
        ),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["matter_id"], ["matters.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["document_version_id"], ["document_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["requested_by_user_id"], ["users.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["parent_job_id"], ["processing_jobs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(
            ["matter_id", "organization_id"],
            ["matters.id", "matters.organization_id"],
            name="fk_proc_jobs_matter_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id"],
            ["documents.id", "documents.matter_id", "documents.organization_id"],
            name="fk_proc_jobs_doc_scope",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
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
        sa.CheckConstraint("length(trim(job_type)) > 0", name="ck_proc_jobs_job_type_nonempty"),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'completed', 'dead_letter', 'canceled')",
            name="ck_proc_jobs_status",
        ),
        sa.CheckConstraint("language IN ('en', 'hi')", name="ck_proc_jobs_language"),
        sa.CheckConstraint(
            "attempt_count >= 0 AND max_attempts >= 1 AND attempt_count <= max_attempts",
            name="ck_proc_jobs_attempts",
        ),
        sa.CheckConstraint("priority >= 0", name="ck_proc_jobs_priority"),
        sa.CheckConstraint("lease_epoch >= 0", name="ck_proc_jobs_epoch"),
        sa.CheckConstraint("parent_job_id IS NULL OR parent_job_id <> id", name="ck_proc_jobs_no_self_parent"),
    )

    op.create_index("ix_processing_jobs_organization_id", "processing_jobs", ["organization_id"], unique=False)
    op.create_index("ix_processing_jobs_matter_id", "processing_jobs", ["matter_id"], unique=False)
    op.create_index("ix_processing_jobs_document_id", "processing_jobs", ["document_id"], unique=False)
    op.create_index(
        "ix_processing_jobs_document_version_id",
        "processing_jobs",
        ["document_version_id"],
        unique=False,
    )
    op.create_index(
        "ix_proc_jobs_claim_ready",
        "processing_jobs",
        ["status", "available_at", "priority", "queued_at"],
        unique=False,
    )
    op.create_index("ix_proc_jobs_org_status", "processing_jobs", ["organization_id", "status"], unique=False)
    op.create_index("ix_proc_jobs_running_lease", "processing_jobs", ["status", "lease_expires_at"], unique=False)
    op.create_index(
        "ix_proc_jobs_matter_status",
        "processing_jobs",
        ["matter_id", "status", "queued_at"],
        unique=False,
    )
    op.create_index(
        "ix_proc_jobs_version_history",
        "processing_jobs",
        ["document_version_id", "queued_at"],
        unique=False,
    )
    op.create_index(
        "uq_proc_jobs_active_version_type",
        "processing_jobs",
        ["document_version_id", "job_type"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
        sqlite_where=sa.text("status IN ('queued', 'running')"),
    )

    if dialect == "postgresql":
        # Replace single-column parent_job_id FK with PG 15+ composite FK ensuring parent_job_id stays in matching version/doc/matter/org
        op.execute(
            """
            DO $$
            DECLARE
                fk_name text;
            BEGIN
                FOR fk_name IN
                    SELECT c.conname
                    FROM pg_constraint c
                    JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey)
                    WHERE c.conrelid = 'processing_jobs'::regclass
                      AND c.contype = 'f'
                      AND a.attname = 'parent_job_id'
                      AND array_length(c.conkey, 1) = 1
                LOOP
                    EXECUTE format('ALTER TABLE processing_jobs DROP CONSTRAINT %I', fk_name);
                END LOOP;
            END $$;
            """
        )
        op.execute(
            """
            ALTER TABLE processing_jobs
            ADD CONSTRAINT fk_proc_jobs_scoped_parent
            FOREIGN KEY (document_version_id, document_id, matter_id, organization_id, parent_job_id)
            REFERENCES processing_jobs (document_version_id, document_id, matter_id, organization_id, id)
            ON DELETE SET NULL (parent_job_id);
            """
        )
    else:
        # SQLite lacks column-level ON DELETE SET NULL on composite FKs; enforce parent_job_id version scope via triggers
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_proc_jobs_parent_scope_insert
            BEFORE INSERT ON processing_jobs
            FOR EACH ROW
            WHEN NEW.parent_job_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'parent_job_id must reference another job in the same document_version, document, matter, and organization')
                WHERE NEW.parent_job_id = NEW.id
                   OR NOT EXISTS (
                       SELECT 1
                       FROM processing_jobs pj
                       WHERE pj.id = NEW.parent_job_id
                         AND pj.document_version_id = NEW.document_version_id
                         AND pj.document_id = NEW.document_id
                         AND pj.matter_id = NEW.matter_id
                         AND pj.organization_id = NEW.organization_id
                   );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_proc_jobs_parent_scope_update
            BEFORE UPDATE OF parent_job_id, id, document_version_id, document_id, matter_id, organization_id ON processing_jobs
            FOR EACH ROW
            WHEN NEW.parent_job_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'parent_job_id must reference another job in the same document_version, document, matter, and organization')
                WHERE NEW.parent_job_id = NEW.id
                   OR NOT EXISTS (
                       SELECT 1
                       FROM processing_jobs pj
                       WHERE pj.id = NEW.parent_job_id
                         AND pj.document_version_id = NEW.document_version_id
                         AND pj.document_id = NEW.document_id
                         AND pj.matter_id = NEW.matter_id
                         AND pj.organization_id = NEW.organization_id
                   );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_proc_jobs_parent_ref_update
            BEFORE UPDATE OF id, document_version_id, document_id, matter_id, organization_id ON processing_jobs
            FOR EACH ROW
            WHEN EXISTS (
                SELECT 1
                FROM processing_jobs pj
                WHERE pj.parent_job_id = OLD.id
            )
            AND (
                NEW.id != OLD.id
                OR NEW.document_version_id != OLD.document_version_id
                OR NEW.document_id != OLD.document_id
                OR NEW.matter_id != OLD.matter_id
                OR NEW.organization_id != OLD.organization_id
            )
            BEGIN
                SELECT RAISE(ABORT, 'cannot change ownership of processing_job referenced as parent_job_id');
            END;
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    if dialect == "postgresql":
        op.execute("ALTER TABLE processing_jobs DROP CONSTRAINT IF EXISTS fk_proc_jobs_scoped_parent;")
    else:
        op.execute("DROP TRIGGER IF EXISTS trg_proc_jobs_parent_ref_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_proc_jobs_parent_scope_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_proc_jobs_parent_scope_insert;")

    op.drop_index("uq_proc_jobs_active_version_type", table_name="processing_jobs")
    op.drop_index("ix_proc_jobs_version_history", table_name="processing_jobs")
    op.drop_index("ix_proc_jobs_matter_status", table_name="processing_jobs")
    op.drop_index("ix_proc_jobs_running_lease", table_name="processing_jobs")
    op.drop_index("ix_proc_jobs_org_status", table_name="processing_jobs")
    op.drop_index("ix_proc_jobs_claim_ready", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_document_version_id", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_document_id", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_matter_id", table_name="processing_jobs")
    op.drop_index("ix_processing_jobs_organization_id", table_name="processing_jobs")
    op.drop_table("processing_jobs")
