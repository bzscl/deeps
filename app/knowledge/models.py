"""SQLAlchemy Core table definitions for the self-hosted knowledge base.

PostgreSQL stores document/chunk content and business state.  Milvus stores
only vectors keyed by ``knowledge_chunks.id``; no vector column belongs here.
The tables reuse the application's shared metadata so ``Database.initialize``
creates them together with the existing application tables.
"""

from __future__ import annotations

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
    UniqueConstraint,
)

from app.core.database import json_type, metadata


KNOWLEDGE_BASE_STATUSES = frozenset({"active", "deleted"})
DOCUMENT_STATUSES = frozenset(
    {
        "uploaded",
        "parsing",
        "chunking",
        "embedding",
        "indexing",
        "ready",
        "failed",
        "deleted",
    }
)
INGESTION_JOB_STATUSES = frozenset(
    {"queued", "running", "completed", "failed", "cancelled", "interrupted"}
)


knowledge_bases = Table(
    "knowledge_bases",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "owner_user_id",
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("name", String(120), nullable=False),
    Column("description", Text, nullable=False, server_default=""),
    Column("embedding_model", String(200), nullable=False),
    Column("embedding_dimension", Integer, nullable=False),
    Column("status", String(20), nullable=False, server_default="active"),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


knowledge_documents = Table(
    "knowledge_documents",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "knowledge_base_id",
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("filename", String(500), nullable=False),
    Column("storage_path", Text, nullable=False),
    Column("file_hash", String(64), nullable=False),
    Column("mime_type", String(120)),
    Column("file_size", BigInteger, nullable=False),
    Column("status", String(20), nullable=False, server_default="uploaded"),
    Column("chunk_count", Integer, nullable=False, server_default="0"),
    Column("token_count", Integer, nullable=False, server_default="0"),
    Column("error_message", Text),
    Column("metadata_json", json_type, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint(
        "knowledge_base_id",
        "file_hash",
        name="uq_knowledge_documents_base_file_hash",
    ),
)


knowledge_chunks = Table(
    "knowledge_chunks",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "knowledge_base_id",
        String(36),
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "document_id",
        String(36),
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("chunk_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("content_hash", String(64), nullable=False),
    Column("page_start", Integer),
    Column("page_end", Integer),
    Column("heading_path", json_type, nullable=False),
    Column("source_block_indices", json_type, nullable=False),
    Column("estimated_tokens", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    UniqueConstraint(
        "document_id",
        "chunk_index",
        name="uq_knowledge_chunks_document_chunk_index",
    ),
)


knowledge_parent_chunks = Table(
    "knowledge_parent_chunks",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("document_id", ForeignKey("knowledge_documents.id", ondelete="CASCADE"), nullable=False),
    Column("parent_index", Integer, nullable=False),
    Column("content", Text, nullable=False),
    Column("page_start", Integer),
    Column("page_end", Integer),
    Column("estimated_tokens", Integer, nullable=False),
    UniqueConstraint("document_id", "parent_index", name="uq_knowledge_parent_index"),
)

knowledge_chunk_contexts = Table(
    "knowledge_chunk_contexts",
    metadata,
    Column("chunk_id", ForeignKey("knowledge_chunks.id", ondelete="CASCADE"), primary_key=True),
    Column("parent_id", ForeignKey("knowledge_parent_chunks.id", ondelete="CASCADE"), nullable=False),
    Column("term_count", Integer, nullable=False),
)

knowledge_chunk_terms = Table(
    "knowledge_chunk_terms",
    metadata,
    Column("knowledge_base_id", ForeignKey("knowledge_bases.id", ondelete="CASCADE"), primary_key=True),
    Column("term", String(80), primary_key=True),
    Column("chunk_id", ForeignKey("knowledge_chunk_contexts.chunk_id", ondelete="CASCADE"), primary_key=True),
    Column("frequency", Integer, nullable=False),
)
Index("idx_knowledge_chunk_terms_child", knowledge_chunk_terms.c.chunk_id)


knowledge_ingestion_jobs = Table(
    "knowledge_ingestion_jobs",
    metadata,
    Column("id", String(36), primary_key=True),
    Column(
        "document_id",
        String(36),
        ForeignKey("knowledge_documents.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("status", String(20), nullable=False, server_default="queued"),
    Column("progress", Integer, nullable=False, server_default="0"),
    Column("current_stage", String(50), nullable=False, server_default="queued"),
    Column("retry_count", Integer, nullable=False, server_default="0"),
    Column("error_message", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
)


Index(
    "idx_knowledge_bases_owner_updated",
    knowledge_bases.c.owner_user_id,
    knowledge_bases.c.updated_at,
)
Index(
    "idx_knowledge_documents_base_created",
    knowledge_documents.c.knowledge_base_id,
    knowledge_documents.c.created_at,
)
Index(
    "idx_knowledge_chunks_base_document",
    knowledge_chunks.c.knowledge_base_id,
    knowledge_chunks.c.document_id,
)
Index(
    "idx_knowledge_ingestion_jobs_document_created",
    knowledge_ingestion_jobs.c.document_id,
    knowledge_ingestion_jobs.c.created_at,
)


__all__ = [
    "DOCUMENT_STATUSES",
    "INGESTION_JOB_STATUSES",
    "KNOWLEDGE_BASE_STATUSES",
    "knowledge_bases",
    "knowledge_chunks",
    "knowledge_documents",
    "knowledge_ingestion_jobs",
]
