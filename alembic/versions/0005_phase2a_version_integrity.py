"""Phase 2A.4 version numbering persistence and scoped revision integrity.

Revision ID: 0005_phase2a_version_integrity
Revises: 0004_phase2a_persistent_docs
Create Date: 2026-12-28 14:35:00
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0005_phase2a_version_integrity"
down_revision = "0004_phase2a_persistent_docs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    if dialect == "postgresql":
        op.add_column("document_versions", sa.Column("version_number", sa.Integer(), nullable=True))
        op.execute(
            """
            WITH ranked AS (
                SELECT id,
                       ROW_NUMBER() OVER (
                           PARTITION BY document_id
                           ORDER BY created_at ASC, id ASC
                       ) AS seq_num
                FROM document_versions
            )
            UPDATE document_versions dv
            SET version_number = ranked.seq_num
            FROM ranked
            WHERE dv.id = ranked.id;
            """
        )
        op.alter_column(
            "document_versions",
            "version_number",
            existing_type=sa.Integer(),
            nullable=False,
            server_default=sa.text("1"),
        )
        op.create_check_constraint(
            "ck_doc_versions_version_number_pos",
            "document_versions",
            "version_number >= 1",
        )
        op.create_unique_constraint(
            "uq_doc_version_doc_number",
            "document_versions",
            ["document_id", "version_number"],
        )
        op.create_check_constraint(
            "ck_doc_versions_no_self_revision",
            "document_versions",
            "revision_of_version_id IS NULL OR revision_of_version_id <> id",
        )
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
                    WHERE c.conrelid = 'document_versions'::regclass
                      AND c.contype = 'f'
                      AND a.attname = 'revision_of_version_id'
                      AND array_length(c.conkey, 1) = 1
                LOOP
                    EXECUTE format('ALTER TABLE document_versions DROP CONSTRAINT %I', fk_name);
                END LOOP;
            END $$;
            """
        )
        op.execute(
            """
            ALTER TABLE document_versions
            ADD CONSTRAINT fk_doc_versions_scoped_revision
            FOREIGN KEY (document_id, matter_id, organization_id, revision_of_version_id)
            REFERENCES document_versions (document_id, matter_id, organization_id, id)
            ON DELETE SET NULL (revision_of_version_id);
            """
        )
    else:
        # In-place SQLite DDL avoids batch table rebuilds so existing 0003/0004 triggers and partial indexes stay intact.
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN version_number INTEGER NOT NULL DEFAULT 1 "
            "CONSTRAINT ck_doc_versions_version_number_pos CHECK (version_number >= 1);"
        )
        op.execute(
            """
            WITH ranked AS (
                SELECT id,
                       ROW_NUMBER() OVER (
                           PARTITION BY document_id
                           ORDER BY created_at ASC, id ASC
                       ) AS seq_num
                FROM document_versions
            )
            UPDATE document_versions
            SET version_number = (
                SELECT ranked.seq_num
                FROM ranked
                WHERE ranked.id = document_versions.id
            );
            """
        )
        op.create_index(
            "uq_doc_version_doc_number",
            "document_versions",
            ["document_id", "version_number"],
            unique=True,
        )
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_doc_versions_rev_scope_insert
            BEFORE INSERT ON document_versions
            FOR EACH ROW
            WHEN NEW.revision_of_version_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'revision_of_version_id must reference another version in the same document, matter, and organization')
                WHERE NEW.revision_of_version_id = NEW.id
                   OR NOT EXISTS (
                       SELECT 1
                       FROM document_versions dv
                       WHERE dv.id = NEW.revision_of_version_id
                         AND dv.document_id = NEW.document_id
                         AND dv.matter_id = NEW.matter_id
                         AND dv.organization_id = NEW.organization_id
                   );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_doc_versions_rev_scope_update
            BEFORE UPDATE OF revision_of_version_id, id, document_id, matter_id, organization_id ON document_versions
            FOR EACH ROW
            WHEN NEW.revision_of_version_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'revision_of_version_id must reference another version in the same document, matter, and organization')
                WHERE NEW.revision_of_version_id = NEW.id
                   OR NOT EXISTS (
                       SELECT 1
                       FROM document_versions dv
                       WHERE dv.id = NEW.revision_of_version_id
                         AND dv.document_id = NEW.document_id
                         AND dv.matter_id = NEW.matter_id
                         AND dv.organization_id = NEW.organization_id
                   );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_doc_versions_rev_ref_update
            BEFORE UPDATE OF id, document_id, matter_id, organization_id ON document_versions
            FOR EACH ROW
            WHEN EXISTS (
                SELECT 1
                FROM document_versions dv
                WHERE dv.revision_of_version_id = OLD.id
            )
            AND (
                NEW.id != OLD.id
                OR NEW.document_id != OLD.document_id
                OR NEW.matter_id != OLD.matter_id
                OR NEW.organization_id != OLD.organization_id
            )
            BEGIN
                SELECT RAISE(ABORT, 'cannot change ownership of document_version referenced as revision_of_version_id');
            END;
            """
        )


def downgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name

    if dialect == "postgresql":
        op.execute("ALTER TABLE document_versions DROP CONSTRAINT IF EXISTS fk_doc_versions_scoped_revision;")
        op.create_foreign_key(
            "fk_doc_versions_revision_of_version_id",
            "document_versions",
            "document_versions",
            ["revision_of_version_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.drop_constraint("ck_doc_versions_no_self_revision", "document_versions", type_="check")
        op.drop_constraint("uq_doc_version_doc_number", "document_versions", type_="unique")
        op.drop_constraint("ck_doc_versions_version_number_pos", "document_versions", type_="check")
        op.drop_column("document_versions", "version_number")
    else:
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_rev_ref_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_rev_scope_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_rev_scope_insert;")
        op.drop_index("uq_doc_version_doc_number", table_name="document_versions")
        op.execute("ALTER TABLE document_versions DROP COLUMN version_number;")
