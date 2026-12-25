"""Phase 1.1 active-version ownership integrity: composite scoped FK (PG 15+) & SQLite triggers.

Revision ID: 0003_active_version_ownership
Revises: 0002_phase1_security_integrity
Create Date: 2026-12-25 12:15:00
"""

from typing import Sequence, Union

from alembic import op

revision: str = "0003_active_version_ownership"
down_revision: Union[str, Sequence[str], None] = "0002_phase1_security_integrity"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    dialect = op.get_bind().dialect.name

    if dialect == "postgresql":
        # 1. Composite unique target on document_versions (document_id, matter_id, organization_id, id)
        op.create_unique_constraint(
            "uq_doc_versions_scope_id",
            "document_versions",
            ["document_id", "matter_id", "organization_id", "id"],
        )
        # 2. Replace single-column FK with PostgreSQL 15+ composite scoped FK + ON DELETE SET NULL (active_version_id)
        op.drop_constraint("fk_documents_active_version_id", "documents", type_="foreignkey")
        op.execute(
            """
            ALTER TABLE documents
            ADD CONSTRAINT fk_documents_scoped_active_version
            FOREIGN KEY (id, matter_id, organization_id, active_version_id)
            REFERENCES document_versions (document_id, matter_id, organization_id, id)
            ON DELETE SET NULL (active_version_id);
            """
        )
    else:
        # SQLite lacks PG 15+ column-list ON DELETE SET NULL (active_version_id) on composite FKs.
        # Add composite unique index without rebuilding document_versions (preserves uq_doc_version_single_active)
        # and pair fk_documents_active_version_id (ON DELETE SET NULL) with strict triggers.
        op.create_index(
            "uq_doc_versions_scope_id",
            "document_versions",
            ["document_id", "matter_id", "organization_id", "id"],
            unique=True,
        )
        op.execute(
            """
            CREATE TRIGGER trg_documents_active_version_scope_insert
            BEFORE INSERT ON documents
            FOR EACH ROW
            WHEN NEW.active_version_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'active_version_id must belong to matching document, matter, and organization')
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM document_versions dv
                    WHERE dv.id = NEW.active_version_id
                      AND dv.document_id = NEW.id
                      AND dv.matter_id = NEW.matter_id
                      AND dv.organization_id = NEW.organization_id
                );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_documents_active_version_scope_update
            BEFORE UPDATE OF active_version_id, id, matter_id, organization_id ON documents
            FOR EACH ROW
            WHEN NEW.active_version_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'active_version_id must belong to matching document, matter, and organization')
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM document_versions dv
                    WHERE dv.id = NEW.active_version_id
                      AND dv.document_id = NEW.id
                      AND dv.matter_id = NEW.matter_id
                      AND dv.organization_id = NEW.organization_id
                );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_doc_versions_active_ref_update
            BEFORE UPDATE OF id, document_id, matter_id, organization_id ON document_versions
            FOR EACH ROW
            WHEN EXISTS (
                SELECT 1 FROM documents d WHERE d.active_version_id = OLD.id
            )
            AND (
                NEW.id != OLD.id
                OR NEW.document_id != OLD.document_id
                OR NEW.matter_id != OLD.matter_id
                OR NEW.organization_id != OLD.organization_id
            )
            BEGIN
                SELECT RAISE(ABORT, 'cannot change ownership of document_version referenced as active_version_id');
            END;
            """
        )


def downgrade() -> None:
    dialect = op.get_bind().dialect.name

    if dialect == "postgresql":
        op.drop_constraint("fk_documents_scoped_active_version", "documents", type_="foreignkey")
        op.create_foreign_key(
            "fk_documents_active_version_id",
            "documents",
            "document_versions",
            ["active_version_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.drop_constraint("uq_doc_versions_scope_id", "document_versions", type_="unique")
    else:
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_active_ref_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_documents_active_version_scope_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_documents_active_version_scope_insert;")
        op.drop_index("uq_doc_versions_scope_id", table_name="document_versions")
