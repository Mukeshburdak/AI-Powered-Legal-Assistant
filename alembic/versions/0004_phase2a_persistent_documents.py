"""Phase 2A.2 persistent document metadata, chunks, entities, and tenant ownership FKs.

Revision ID: 0004_phase2a_persistent_docs
Revises: 0003_active_version_ownership
Create Date: 2026-12-27 12:45:00
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004_phase2a_persistent_docs"
down_revision: Union[str, Sequence[str], None] = "0003_active_version_ownership"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    dialect = op.get_bind().dialect.name

    if dialect == "postgresql":
        # 1. Parent composite unique targets for tenant-scoped foreign keys
        op.create_unique_constraint("uq_matters_org_id", "matters", ["id", "organization_id"])
        op.create_unique_constraint("uq_documents_scope_id", "documents", ["id", "matter_id", "organization_id"])
        op.create_unique_constraint(
            "uq_doc_versions_matter_org_id", "document_versions", ["matter_id", "organization_id", "id"]
        )

        # 2. Extend documents with lifecycle & archive metadata
        op.add_column(
            "documents",
            sa.Column("lifecycle_state", sa.String(length=32), nullable=False, server_default="active"),
        )
        op.add_column("documents", sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True))
        op.add_column("documents", sa.Column("archived_by_user_id", sa.String(length=36), nullable=True))
        op.create_foreign_key(
            "fk_documents_archived_by_user",
            "documents",
            "users",
            ["archived_by_user_id"],
            ["id"],
            ondelete="SET NULL",
        )
        op.create_check_constraint(
            "ck_documents_lifecycle_state", "documents", "lifecycle_state IN ('active', 'archived')"
        )
        op.create_index("ix_documents_matter_lifecycle", "documents", ["matter_id", "lifecycle_state"], unique=False)

        # 3. Extend document_versions with storage, processing & intra-matter duplicate metadata
        op.add_column(
            "document_versions",
            sa.Column("storage_backend", sa.String(length=32), nullable=False, server_default="local"),
        )
        op.add_column("document_versions", sa.Column("object_key", sa.String(length=512), nullable=True))
        op.add_column(
            "document_versions",
            sa.Column("mime_type", sa.String(length=128), nullable=False, server_default="application/pdf"),
        )
        op.add_column("document_versions", sa.Column("byte_size", sa.BigInteger(), nullable=True))
        op.add_column("document_versions", sa.Column("page_count", sa.Integer(), nullable=True))
        op.add_column(
            "document_versions",
            sa.Column("upload_status", sa.String(length=32), nullable=False, server_default="stored"),
        )
        op.add_column(
            "document_versions",
            sa.Column("processing_status", sa.String(length=32), nullable=False, server_default="pending"),
        )
        op.add_column("document_versions", sa.Column("processing_error", sa.String(length=500), nullable=True))
        op.add_column("document_versions", sa.Column("processed_at", sa.DateTime(timezone=True), nullable=True))
        op.add_column("document_versions", sa.Column("uploaded_by_user_id", sa.String(length=36), nullable=True))
        op.add_column("document_versions", sa.Column("duplicate_of_version_id", sa.String(length=36), nullable=True))

        op.create_foreign_key(
            "fk_doc_versions_uploaded_by_user",
            "document_versions",
            "users",
            ["uploaded_by_user_id"],
            ["id"],
            ondelete="SET NULL",
        )
        # PG 15+ composite self-FK ensures duplicates stay within the same matter & organization
        op.execute(
            """
            ALTER TABLE document_versions
            ADD CONSTRAINT fk_doc_versions_scoped_duplicate
            FOREIGN KEY (matter_id, organization_id, duplicate_of_version_id)
            REFERENCES document_versions (matter_id, organization_id, id)
            ON DELETE SET NULL (duplicate_of_version_id);
            """
        )
        op.create_check_constraint(
            "ck_doc_versions_storage_backend", "document_versions", "storage_backend IN ('local', 's3')"
        )
        op.create_check_constraint(
            "ck_doc_versions_byte_size_nonneg", "document_versions", "byte_size IS NULL OR byte_size >= 0"
        )
        op.create_check_constraint(
            "ck_doc_versions_page_count_pos", "document_versions", "page_count IS NULL OR page_count >= 1"
        )
        op.create_check_constraint(
            "ck_doc_versions_upload_status",
            "document_versions",
            "upload_status IN ('staging', 'stored', 'failed')",
        )
        op.create_check_constraint(
            "ck_doc_versions_processing_status",
            "document_versions",
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
        )
        op.create_check_constraint(
            "ck_doc_versions_no_self_duplicate",
            "document_versions",
            "duplicate_of_version_id IS NULL OR duplicate_of_version_id <> id",
        )
        op.create_index(
            "uq_doc_versions_object_key",
            "document_versions",
            ["object_key"],
            unique=True,
            postgresql_where=sa.text("object_key IS NOT NULL"),
        )
        op.create_index("ix_doc_versions_matter_sha256", "document_versions", ["matter_id", "sha256"], unique=False)
        op.create_index(
            "ix_doc_versions_matter_proc_status",
            "document_versions",
            ["matter_id", "processing_status"],
            unique=False,
        )
    else:
        # SQLite: execute in-place ALTER TABLE ADD COLUMN + CREATE UNIQUE INDEX + triggers
        # instead of batch_alter_table so migration 0003 triggers on documents & document_versions
        # remain intact during upgrade.
        op.create_index("uq_matters_org_id", "matters", ["id", "organization_id"], unique=True)
        op.create_index("uq_documents_scope_id", "documents", ["id", "matter_id", "organization_id"], unique=True)
        op.create_index(
            "uq_doc_versions_matter_org_id",
            "document_versions",
            ["matter_id", "organization_id", "id"],
            unique=True,
        )

        op.execute(
            "ALTER TABLE documents ADD COLUMN lifecycle_state VARCHAR(32) NOT NULL DEFAULT 'active' "
            "CONSTRAINT ck_documents_lifecycle_state CHECK (lifecycle_state IN ('active', 'archived'));"
        )
        op.execute("ALTER TABLE documents ADD COLUMN archived_at DATETIME;")
        op.execute(
            "ALTER TABLE documents ADD COLUMN archived_by_user_id VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL;"
        )
        op.create_index("ix_documents_matter_lifecycle", "documents", ["matter_id", "lifecycle_state"], unique=False)

        op.execute(
            "ALTER TABLE document_versions ADD COLUMN storage_backend VARCHAR(32) NOT NULL DEFAULT 'local' "
            "CONSTRAINT ck_doc_versions_storage_backend CHECK (storage_backend IN ('local', 's3'));"
        )
        op.execute("ALTER TABLE document_versions ADD COLUMN object_key VARCHAR(512);")
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN mime_type VARCHAR(128) NOT NULL DEFAULT 'application/pdf';"
        )
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN byte_size BIGINT "
            "CONSTRAINT ck_doc_versions_byte_size_nonneg CHECK (byte_size IS NULL OR byte_size >= 0);"
        )
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN page_count INTEGER "
            "CONSTRAINT ck_doc_versions_page_count_pos CHECK (page_count IS NULL OR page_count >= 1);"
        )
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN upload_status VARCHAR(32) NOT NULL DEFAULT 'stored' "
            "CONSTRAINT ck_doc_versions_upload_status CHECK (upload_status IN ('staging', 'stored', 'failed'));"
        )
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN processing_status VARCHAR(32) NOT NULL DEFAULT 'pending' "
            "CONSTRAINT ck_doc_versions_processing_status CHECK (processing_status IN ('pending', 'processing', 'completed', 'failed'));"
        )
        op.execute("ALTER TABLE document_versions ADD COLUMN processing_error VARCHAR(500);")
        op.execute("ALTER TABLE document_versions ADD COLUMN processed_at DATETIME;")
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN uploaded_by_user_id VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL;"
        )
        op.execute(
            "ALTER TABLE document_versions ADD COLUMN duplicate_of_version_id VARCHAR(36) "
            "REFERENCES document_versions(id) ON DELETE SET NULL "
            "CONSTRAINT ck_doc_versions_no_self_duplicate CHECK (duplicate_of_version_id IS NULL OR duplicate_of_version_id <> id);"
        )

        op.create_index(
            "uq_doc_versions_object_key",
            "document_versions",
            ["object_key"],
            unique=True,
            sqlite_where=sa.text("object_key IS NOT NULL"),
        )
        op.create_index("ix_doc_versions_matter_sha256", "document_versions", ["matter_id", "sha256"], unique=False)
        op.create_index(
            "ix_doc_versions_matter_proc_status",
            "document_versions",
            ["matter_id", "processing_status"],
            unique=False,
        )

        op.execute(
            """
            CREATE TRIGGER trg_doc_versions_dup_scope_insert
            BEFORE INSERT ON document_versions
            FOR EACH ROW
            WHEN NEW.duplicate_of_version_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'duplicate_of_version_id must belong to matching matter and organization and not self')
                WHERE NEW.duplicate_of_version_id = NEW.id
                   OR NOT EXISTS (
                       SELECT 1
                       FROM document_versions dv
                       WHERE dv.id = NEW.duplicate_of_version_id
                         AND dv.matter_id = NEW.matter_id
                         AND dv.organization_id = NEW.organization_id
                   );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_doc_versions_dup_scope_update
            BEFORE UPDATE OF duplicate_of_version_id, id, matter_id, organization_id ON document_versions
            FOR EACH ROW
            WHEN NEW.duplicate_of_version_id IS NOT NULL
            BEGIN
                SELECT RAISE(ABORT, 'duplicate_of_version_id must belong to matching matter and organization and not self')
                WHERE NEW.duplicate_of_version_id = NEW.id
                   OR NOT EXISTS (
                       SELECT 1
                       FROM document_versions dv
                       WHERE dv.id = NEW.duplicate_of_version_id
                         AND dv.matter_id = NEW.matter_id
                         AND dv.organization_id = NEW.organization_id
                   );
            END;
            """
        )
        op.execute(
            """
            CREATE TRIGGER trg_doc_versions_dup_ref_update
            BEFORE UPDATE OF id, matter_id, organization_id ON document_versions
            FOR EACH ROW
            WHEN EXISTS (
                SELECT 1 FROM document_versions dv WHERE dv.duplicate_of_version_id = OLD.id
            )
            AND (
                NEW.id != OLD.id
                OR NEW.matter_id != OLD.matter_id
                OR NEW.organization_id != OLD.organization_id
            )
            BEGIN
                SELECT RAISE(ABORT, 'cannot change tenant ownership of version referenced by duplicate_of_version_id');
            END;
            """
        )

    # 4. Create document_chunks (all-NOT NULL composite FKs supported natively by both PostgreSQL & SQLite)
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("organization_id", sa.String(length=36), nullable=False),
        sa.Column("matter_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("document_version_id", sa.String(length=36), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("page_start", sa.Integer(), nullable=False),
        sa.Column("page_end", sa.Integer(), nullable=False),
        sa.Column("offset_start", sa.Integer(), nullable=False),
        sa.Column("offset_end", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("text_sha256", sa.String(length=64), nullable=False),
        sa.Column("extraction_method", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_version_id", "chunk_index", name="uq_doc_chunks_ver_idx"),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["matter_id"], ["matters.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["document_version_id"], ["document_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["matter_id", "organization_id"],
            ["matters.id", "matters.organization_id"],
            name="fk_doc_chunks_matter_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id"],
            ["documents.id", "documents.matter_id", "documents.organization_id"],
            name="fk_doc_chunks_doc_scope",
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
            name="fk_doc_chunks_version_scope",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("chunk_index >= 0", name="ck_doc_chunks_index_nonneg"),
        sa.CheckConstraint("page_start >= 1 AND page_end >= page_start", name="ck_doc_chunks_page_range"),
        sa.CheckConstraint("offset_start >= 0 AND offset_end > offset_start", name="ck_doc_chunks_offset_range"),
        sa.CheckConstraint("length(trim(text)) > 0", name="ck_doc_chunks_text_nonempty"),
    )
    op.create_index("ix_document_chunks_organization_id", "document_chunks", ["organization_id"], unique=False)
    op.create_index("ix_document_chunks_matter_id", "document_chunks", ["matter_id"], unique=False)
    op.create_index("ix_document_chunks_document_id", "document_chunks", ["document_id"], unique=False)
    op.create_index("ix_document_chunks_document_version_id", "document_chunks", ["document_version_id"], unique=False)
    op.create_index(
        "ix_doc_chunks_scope_lookup",
        "document_chunks",
        ["matter_id", "document_id", "document_version_id"],
        unique=False,
    )

    # 5. Create document_entities (all-NOT NULL composite FKs supported natively by both PostgreSQL & SQLite)
    op.create_table(
        "document_entities",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("organization_id", sa.String(length=36), nullable=False),
        sa.Column("matter_id", sa.String(length=36), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("document_version_id", sa.String(length=36), nullable=False),
        sa.Column("label", sa.String(length=64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("normalized_value", sa.String(length=500), nullable=True),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=True),
        sa.Column("extraction_method", sa.String(length=64), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("language", sa.String(length=16), nullable=False, server_default="en"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["organization_id"], ["organizations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["matter_id"], ["matters.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["document_version_id"], ["document_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["matter_id", "organization_id"],
            ["matters.id", "matters.organization_id"],
            name="fk_doc_entities_matter_org",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "matter_id", "organization_id"],
            ["documents.id", "documents.matter_id", "documents.organization_id"],
            name="fk_doc_entities_doc_scope",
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
            name="fk_doc_entities_version_scope",
            ondelete="CASCADE",
        ),
        sa.CheckConstraint("length(trim(label)) > 0", name="ck_doc_entities_label_nonempty"),
        sa.CheckConstraint("length(trim(text)) > 0", name="ck_doc_entities_text_nonempty"),
        sa.CheckConstraint("start_char >= 0 AND end_char > start_char", name="ck_doc_entities_offsets"),
        sa.CheckConstraint("page_number IS NULL OR page_number >= 1", name="ck_doc_entities_page_pos"),
        sa.CheckConstraint(
            "confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)",
            name="ck_doc_entities_confidence",
        ),
    )
    op.create_index("ix_document_entities_organization_id", "document_entities", ["organization_id"], unique=False)
    op.create_index("ix_document_entities_matter_id", "document_entities", ["matter_id"], unique=False)
    op.create_index("ix_document_entities_document_id", "document_entities", ["document_id"], unique=False)
    op.create_index(
        "ix_document_entities_document_version_id", "document_entities", ["document_version_id"], unique=False
    )
    op.create_index("ix_document_entities_label", "document_entities", ["label"], unique=False)
    op.create_index("ix_doc_entities_matter_label", "document_entities", ["matter_id", "label"], unique=False)
    op.create_index(
        "ix_doc_entities_scope_lookup",
        "document_entities",
        ["matter_id", "document_id", "document_version_id"],
        unique=False,
    )


def downgrade() -> None:
    dialect = op.get_bind().dialect.name

    # 1. Drop dependent child tables first
    op.drop_table("document_entities")
    op.drop_table("document_chunks")

    if dialect == "postgresql":
        op.drop_index("ix_doc_versions_matter_proc_status", table_name="document_versions")
        op.drop_index("ix_doc_versions_matter_sha256", table_name="document_versions")
        op.drop_index("uq_doc_versions_object_key", table_name="document_versions")
        op.drop_constraint("ck_doc_versions_no_self_duplicate", "document_versions", type_="check")
        op.drop_constraint("ck_doc_versions_processing_status", "document_versions", type_="check")
        op.drop_constraint("ck_doc_versions_upload_status", "document_versions", type_="check")
        op.drop_constraint("ck_doc_versions_page_count_pos", "document_versions", type_="check")
        op.drop_constraint("ck_doc_versions_byte_size_nonneg", "document_versions", type_="check")
        op.drop_constraint("ck_doc_versions_storage_backend", "document_versions", type_="check")
        op.drop_constraint("fk_doc_versions_scoped_duplicate", "document_versions", type_="foreignkey")
        op.drop_constraint("fk_doc_versions_uploaded_by_user", "document_versions", type_="foreignkey")

        for col in (
            "duplicate_of_version_id",
            "uploaded_by_user_id",
            "processed_at",
            "processing_error",
            "processing_status",
            "upload_status",
            "page_count",
            "byte_size",
            "mime_type",
            "object_key",
            "storage_backend",
        ):
            op.drop_column("document_versions", col)

        op.drop_index("ix_documents_matter_lifecycle", table_name="documents")
        op.drop_constraint("ck_documents_lifecycle_state", "documents", type_="check")
        op.drop_constraint("fk_documents_archived_by_user", "documents", type_="foreignkey")
        op.drop_column("documents", "archived_by_user_id")
        op.drop_column("documents", "archived_at")
        op.drop_column("documents", "lifecycle_state")

        op.drop_constraint("uq_doc_versions_matter_org_id", "document_versions", type_="unique")
        op.drop_constraint("uq_documents_scope_id", "documents", type_="unique")
        op.drop_constraint("uq_matters_org_id", "matters", type_="unique")
    else:
        # Drop triggers referencing document_versions/documents BEFORE SQLite batch table rebuilds
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_dup_ref_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_dup_scope_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_dup_scope_insert;")
        op.execute("DROP TRIGGER IF EXISTS trg_doc_versions_active_ref_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_documents_active_version_scope_update;")
        op.execute("DROP TRIGGER IF EXISTS trg_documents_active_version_scope_insert;")

        op.drop_index("ix_doc_versions_matter_proc_status", table_name="document_versions")
        op.drop_index("ix_doc_versions_matter_sha256", table_name="document_versions")
        op.drop_index("uq_doc_versions_object_key", table_name="document_versions")
        op.drop_index("uq_doc_versions_matter_org_id", table_name="document_versions")
        op.execute("DROP INDEX IF EXISTS uq_doc_version_single_active;")
        op.execute("DROP INDEX IF EXISTS uq_doc_versions_scope_id;")

        with op.batch_alter_table("document_versions") as batch_op:
            for ck_name in (
                "ck_doc_versions_no_self_duplicate",
                "ck_doc_versions_processing_status",
                "ck_doc_versions_upload_status",
                "ck_doc_versions_page_count_pos",
                "ck_doc_versions_byte_size_nonneg",
                "ck_doc_versions_storage_backend",
            ):
                batch_op.drop_constraint(ck_name, type_="check")
            for col in (
                "duplicate_of_version_id",
                "uploaded_by_user_id",
                "processed_at",
                "processing_error",
                "processing_status",
                "upload_status",
                "page_count",
                "byte_size",
                "mime_type",
                "object_key",
                "storage_backend",
            ):
                batch_op.drop_column(col)

        op.drop_index("ix_documents_matter_lifecycle", table_name="documents")
        op.drop_index("uq_documents_scope_id", table_name="documents")
        with op.batch_alter_table("documents") as batch_op:
            batch_op.drop_constraint("ck_documents_lifecycle_state", type_="check")
            batch_op.drop_column("archived_by_user_id")
            batch_op.drop_column("archived_at")
            batch_op.drop_column("lifecycle_state")

        op.drop_index("uq_matters_org_id", table_name="matters")

        # Restore exact 0003 indexes & triggers on SQLite
        op.create_index(
            "uq_doc_versions_scope_id",
            "document_versions",
            ["document_id", "matter_id", "organization_id", "id"],
            unique=True,
        )
        op.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_doc_version_single_active "
            "ON document_versions (document_id) WHERE is_active = 1;"
        )
        op.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_documents_active_version_scope_insert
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
            CREATE TRIGGER IF NOT EXISTS trg_documents_active_version_scope_update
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
            CREATE TRIGGER IF NOT EXISTS trg_doc_versions_active_ref_update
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
