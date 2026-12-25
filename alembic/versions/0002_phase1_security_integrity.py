"""Phase 1 security & integrity hardening: scoped citations, single active version, FK & audit append-only.

Revision ID: 0002_phase1_security_integrity
Revises: 0001_initial_phase1
Create Date: 2026-12-25 12:00:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_phase1_security_integrity"
down_revision: Union[str, Sequence[str], None] = "0001_initial_phase1"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    dialect = op.get_bind().dialect.name

    # 1. Scope citation_key uniqueness to (matter_id, citation_key) instead of global unique
    op.drop_index("ix_citations_citation_key", table_name="citations")
    op.create_index("ix_citations_citation_key", "citations", ["citation_key"], unique=False)
    if dialect == "postgresql":
        op.create_unique_constraint("uq_citation_matter_key", "citations", ["matter_id", "citation_key"])
    else:
        with op.batch_alter_table("citations") as batch_op:
            batch_op.create_unique_constraint("uq_citation_matter_key", ["matter_id", "citation_key"])

    # 2. Enforce at most one active document version per document at the DB constraint level
    if dialect == "postgresql":
        op.create_index(
            "uq_doc_version_single_active",
            "document_versions",
            ["document_id"],
            unique=True,
            postgresql_where=sa.text("is_active IS TRUE"),
        )
    else:
        op.create_index(
            "uq_doc_version_single_active",
            "document_versions",
            ["document_id"],
            unique=True,
            sqlite_where=sa.text("is_active = 1"),
        )

    # 3. Add explicit FK for Document.active_version_id safely after both tables exist
    if dialect == "postgresql":
        op.create_foreign_key(
            "fk_documents_active_version_id",
            "documents",
            "document_versions",
            ["active_version_id"],
            ["id"],
            ondelete="SET NULL",
        )
    else:
        with op.batch_alter_table("documents") as batch_op:
            batch_op.create_foreign_key(
                "fk_documents_active_version_id",
                "document_versions",
                ["active_version_id"],
                ["id"],
                ondelete="SET NULL",
            )

    # 4. Enforce append-only protection on security_audit_events at the DB trigger level
    if dialect == "postgresql":
        op.execute(
            """
            CREATE OR REPLACE FUNCTION prevent_security_audit_mutation()
            RETURNS TRIGGER AS $$
            BEGIN
                RAISE EXCEPTION 'security_audit_events is strictly append-only; UPDATE and DELETE are forbidden';
            END;
            $$ LANGUAGE plpgsql;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_security_audit_append_only
            BEFORE UPDATE OR DELETE ON security_audit_events
            FOR EACH ROW
            EXECUTE FUNCTION prevent_security_audit_mutation();
            """
        )
    elif dialect == "sqlite":
        op.execute(
            """
            CREATE TRIGGER trg_security_audit_no_update
            BEFORE UPDATE ON security_audit_events
            BEGIN
                SELECT RAISE(ABORT, 'security_audit_events is strictly append-only; UPDATE is forbidden');
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_security_audit_no_delete
            BEFORE DELETE ON security_audit_events
            BEGIN
                SELECT RAISE(ABORT, 'security_audit_events is strictly append-only; DELETE is forbidden');
            END;
            """
        )


def downgrade() -> None:
    dialect = op.get_bind().dialect.name

    # Note: downgrade removes triggers/constraints intentionally for migration reversibility.
    if dialect == "postgresql":
        op.execute("DROP TRIGGER IF EXISTS trg_security_audit_append_only ON security_audit_events;")
        op.execute("DROP FUNCTION IF EXISTS prevent_security_audit_mutation();")
        op.drop_constraint("fk_documents_active_version_id", "documents", type_="foreignkey")
    elif dialect == "sqlite":
        op.execute("DROP TRIGGER IF EXISTS trg_security_audit_no_delete;")
        op.execute("DROP TRIGGER IF EXISTS trg_security_audit_no_update;")
        with op.batch_alter_table("documents") as batch_op:
            batch_op.drop_constraint("fk_documents_active_version_id", type_="foreignkey")
    else:
        with op.batch_alter_table("documents") as batch_op:
            batch_op.drop_constraint("fk_documents_active_version_id", type_="foreignkey")

    op.drop_index("uq_doc_version_single_active", table_name="document_versions")

    if dialect == "postgresql":
        op.drop_constraint("uq_citation_matter_key", "citations", type_="unique")
    else:
        with op.batch_alter_table("citations") as batch_op:
            batch_op.drop_constraint("uq_citation_matter_key", type_="unique")

    op.drop_index("ix_citations_citation_key", table_name="citations")
    op.create_index("ix_citations_citation_key", "citations", ["citation_key"], unique=True)
