"""Transactional repository for knowledge-base metadata and chunk content."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from typing import Any, Iterable, Mapping, Sequence

from sqlalchemy import delete, insert, select, update
from sqlalchemy.engine import Connection, RowMapping

from app.core.database import Database, db, utc_now
from app.knowledge.models import (
    DOCUMENT_STATUSES,
    INGESTION_JOB_STATUSES,
    knowledge_bases,
    knowledge_chunks,
    knowledge_documents,
    knowledge_ingestion_jobs,
)
from app.knowledge.schemas import ChunkCandidate


_TERMINAL_JOB_STATUSES = frozenset(
    {"completed", "failed", "cancelled", "interrupted"}
)


def _new_id() -> str:
    return str(uuid.uuid4())


def _public_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def _row_dict(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {key: _public_value(value) for key, value in row.items()}


def _rows_dict(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [_row_dict(row) or {} for row in rows]


def _clean_name(name: str) -> str:
    value = name.strip()
    if not value:
        raise ValueError("知识库名称不能为空")
    return value[:120]


def _ensure_document_status(status: str) -> None:
    if status not in DOCUMENT_STATUSES:
        raise ValueError(f"不支持的文档状态: {status}")


def _ensure_job_status(status: str) -> None:
    if status not in INGESTION_JOB_STATUSES:
        raise ValueError(f"不支持的入库任务状态: {status}")


class KnowledgeRepository:
    """Persist knowledge-base state without knowing anything about Milvus.

    Methods that are called from a user-facing API require ``owner_user_id``
    and join through ``knowledge_bases``.  Pipeline-only mutation methods use
    internal IDs because the ingestion worker already operates on a validated
    document/job.
    """

    def __init__(self, database: Database | None = None) -> None:
        self.database = database or db

    # Knowledge bases -----------------------------------------------------
    def create_knowledge_base(
        self,
        owner_user_id: str,
        name: str,
        description: str = "",
        embedding_model: str = "intfloat/multilingual-e5-small",
        embedding_dimension: int = 384,
    ) -> dict[str, Any]:
        if embedding_dimension <= 0:
            raise ValueError("embedding_dimension 必须大于 0")
        if not embedding_model.strip():
            raise ValueError("embedding_model 不能为空")

        now = utc_now()
        knowledge_base_id = _new_id()
        with self.database.engine.begin() as connection:
            connection.execute(
                insert(knowledge_bases).values(
                    id=knowledge_base_id,
                    owner_user_id=owner_user_id,
                    name=_clean_name(name),
                    description=description.strip(),
                    embedding_model=embedding_model.strip(),
                    embedding_dimension=embedding_dimension,
                    status="active",
                    created_at=now,
                    updated_at=now,
                )
            )
            row = self._select_owned_base(
                connection, owner_user_id, knowledge_base_id
            )
        return _row_dict(row) or {}

    @staticmethod
    def _select_owned_base(
        connection: Connection,
        owner_user_id: str,
        knowledge_base_id: str,
    ) -> RowMapping | None:
        return (
            connection.execute(
                select(knowledge_bases).where(
                    knowledge_bases.c.id == knowledge_base_id,
                    knowledge_bases.c.owner_user_id == owner_user_id,
                    knowledge_bases.c.status == "active",
                )
            )
            .mappings()
            .first()
        )

    def get_knowledge_base(
        self, owner_user_id: str, knowledge_base_id: str
    ) -> dict[str, Any] | None:
        with self.database.engine.begin() as connection:
            row = self._select_owned_base(
                connection, owner_user_id, knowledge_base_id
            )
        return _row_dict(row)

    def list_knowledge_bases(
        self, owner_user_id: str, limit: int = 100
    ) -> list[dict[str, Any]]:
        query = (
            select(knowledge_bases)
            .where(
                knowledge_bases.c.owner_user_id == owner_user_id,
                knowledge_bases.c.status == "active",
            )
            .order_by(knowledge_bases.c.updated_at.desc())
            .limit(max(1, min(limit, 200)))
        )
        with self.database.engine.begin() as connection:
            rows = connection.execute(query).mappings().all()
        return _rows_dict(rows)

    def update_knowledge_base(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
    ) -> bool:
        values: dict[str, Any] = {"updated_at": utc_now()}
        if name is not None:
            values["name"] = _clean_name(name)
        if description is not None:
            values["description"] = description.strip()
        if len(values) == 1:
            return False

        with self.database.engine.begin() as connection:
            result = connection.execute(
                update(knowledge_bases)
                .where(
                    knowledge_bases.c.id == knowledge_base_id,
                    knowledge_bases.c.owner_user_id == owner_user_id,
                    knowledge_bases.c.status == "active",
                )
                .values(**values)
            )
        return result.rowcount == 1

    def delete_knowledge_base(
        self, owner_user_id: str, knowledge_base_id: str
    ) -> bool:
        """Soft-delete a base and its documents; Milvus cleanup is external."""

        now = utc_now()
        with self.database.engine.begin() as connection:
            result = connection.execute(
                update(knowledge_bases)
                .where(
                    knowledge_bases.c.id == knowledge_base_id,
                    knowledge_bases.c.owner_user_id == owner_user_id,
                    knowledge_bases.c.status == "active",
                )
                .values(status="deleted", updated_at=now)
            )
            if result.rowcount == 1:
                connection.execute(
                    update(knowledge_documents)
                    .where(
                        knowledge_documents.c.knowledge_base_id == knowledge_base_id,
                        knowledge_documents.c.status != "deleted",
                    )
                    .values(status="deleted", updated_at=now)
                )
        return result.rowcount == 1

    # Documents -----------------------------------------------------------
    def create_document(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        filename: str,
        storage_path: str,
        file_hash: str,
        mime_type: str | None,
        file_size: int,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not filename.strip():
            raise ValueError("filename 不能为空")
        if not storage_path.strip():
            raise ValueError("storage_path 不能为空")
        if len(file_hash) != 64:
            raise ValueError("file_hash 必须是 64 位 SHA-256 十六进制字符串")
        try:
            int(file_hash, 16)
        except ValueError as exc:
            raise ValueError("file_hash 必须是 SHA-256 十六进制字符串") from exc
        if file_size < 0:
            raise ValueError("file_size 不能小于 0")

        now = utc_now()
        document_id = _new_id()
        with self.database.engine.begin() as connection:
            if self._select_owned_base(
                connection, owner_user_id, knowledge_base_id
            ) is None:
                raise LookupError("知识库不存在或不属于当前用户")
            connection.execute(
                insert(knowledge_documents).values(
                    id=document_id,
                    knowledge_base_id=knowledge_base_id,
                    filename=filename.strip()[:500],
                    storage_path=storage_path.strip(),
                    file_hash=file_hash.lower(),
                    mime_type=mime_type.strip()[:120] if mime_type else None,
                    file_size=file_size,
                    status="uploaded",
                    chunk_count=0,
                    token_count=0,
                    error_message=None,
                    metadata_json=dict(metadata or {}),
                    created_at=now,
                    updated_at=now,
                )
            )
            row = (
                connection.execute(
                    select(knowledge_documents).where(
                        knowledge_documents.c.id == document_id
                    )
                )
                .mappings()
                .one()
            )
        return _row_dict(row) or {}

    def get_document(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> dict[str, Any] | None:
        query = (
            select(knowledge_documents)
            .select_from(
                knowledge_documents.join(
                    knowledge_bases,
                    knowledge_bases.c.id == knowledge_documents.c.knowledge_base_id,
                )
            )
            .where(
                knowledge_documents.c.id == document_id,
                knowledge_documents.c.knowledge_base_id == knowledge_base_id,
                knowledge_documents.c.status != "deleted",
                knowledge_bases.c.owner_user_id == owner_user_id,
                knowledge_bases.c.status == "active",
            )
        )
        with self.database.engine.begin() as connection:
            row = connection.execute(query).mappings().first()
        return _row_dict(row)

    def list_documents(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = (
            select(knowledge_documents)
            .select_from(
                knowledge_documents.join(
                    knowledge_bases,
                    knowledge_bases.c.id == knowledge_documents.c.knowledge_base_id,
                )
            )
            .where(
                knowledge_documents.c.knowledge_base_id == knowledge_base_id,
                knowledge_documents.c.status != "deleted",
                knowledge_bases.c.owner_user_id == owner_user_id,
                knowledge_bases.c.status == "active",
            )
            .order_by(knowledge_documents.c.created_at.desc())
            .limit(max(1, min(limit, 500)))
        )
        with self.database.engine.begin() as connection:
            rows = connection.execute(query).mappings().all()
        return _rows_dict(rows)

    def get_document_by_hash(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        file_hash: str,
        *,
        include_deleted: bool = False,
    ) -> dict[str, Any] | None:
        conditions = [
            knowledge_documents.c.knowledge_base_id == knowledge_base_id,
            knowledge_documents.c.file_hash == file_hash.lower(),
            knowledge_bases.c.owner_user_id == owner_user_id,
            knowledge_bases.c.status == "active",
        ]
        if not include_deleted:
            conditions.append(knowledge_documents.c.status != "deleted")
        query = (
            select(knowledge_documents)
            .select_from(
                knowledge_documents.join(
                    knowledge_bases,
                    knowledge_bases.c.id == knowledge_documents.c.knowledge_base_id,
                )
            )
            .where(*conditions)
        )
        with self.database.engine.begin() as connection:
            row = connection.execute(query).mappings().first()
        return _row_dict(row)

    def restore_deleted_document(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        document_id: str,
        *,
        filename: str,
        storage_path: str,
        file_hash: str,
        mime_type: str | None,
        file_size: int,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Reuse a soft-deleted document row for the same content hash.

        ``knowledge_documents`` intentionally uses a regular unique constraint
        on ``(knowledge_base_id, file_hash)`` so SQLite and existing databases
        behave consistently.  Reusing the tombstoned row therefore allows a
        user to upload the same file again without requiring a destructive
        database migration to a partial unique index.
        """

        if not filename.strip() or not storage_path.strip():
            raise ValueError("filename 和 storage_path 不能为空")
        if len(file_hash) != 64:
            raise ValueError("file_hash 必须是 64 位 SHA-256 十六进制字符串")
        if file_size < 0:
            raise ValueError("file_size 不能小于 0")

        now = utc_now()
        with self.database.engine.begin() as connection:
            owned = (
                select(knowledge_documents.c.id)
                .select_from(
                    knowledge_documents.join(
                        knowledge_bases,
                        knowledge_bases.c.id == knowledge_documents.c.knowledge_base_id,
                    )
                )
                .where(
                    knowledge_documents.c.id == document_id,
                    knowledge_documents.c.knowledge_base_id == knowledge_base_id,
                    knowledge_documents.c.file_hash == file_hash.lower(),
                    knowledge_documents.c.status == "deleted",
                    knowledge_bases.c.owner_user_id == owner_user_id,
                    knowledge_bases.c.status == "active",
                )
            )
            if connection.execute(owned).first() is None:
                return None

            # A deleted document may still have historical chunks. Remove
            # them before reopening the row so a failed re-ingestion cannot
            # expose stale content if the document later becomes ready.
            connection.execute(
                delete(knowledge_chunks).where(
                    knowledge_chunks.c.document_id == document_id
                )
            )
            connection.execute(
                update(knowledge_documents)
                .where(knowledge_documents.c.id == document_id)
                .values(
                    filename=filename.strip()[:500],
                    storage_path=storage_path.strip(),
                    mime_type=mime_type.strip()[:120] if mime_type else None,
                    file_size=file_size,
                    status="uploaded",
                    chunk_count=0,
                    token_count=0,
                    error_message=None,
                    metadata_json=dict(metadata or {}),
                    updated_at=now,
                )
            )
            row = (
                connection.execute(
                    select(knowledge_documents).where(
                        knowledge_documents.c.id == document_id
                    )
                )
                .mappings()
                .one()
            )
        return _row_dict(row) or {}

    def update_document_status(
        self,
        document_id: str,
        status: str,
        *,
        error_message: str | None = None,
        chunk_count: int | None = None,
        token_count: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        _ensure_document_status(status)
        if chunk_count is not None and chunk_count < 0:
            raise ValueError("chunk_count 不能小于 0")
        if token_count is not None and token_count < 0:
            raise ValueError("token_count 不能小于 0")

        values: dict[str, Any] = {
            "status": status,
            "error_message": (error_message or "")[:2000] or None,
            "updated_at": utc_now(),
        }
        if chunk_count is not None:
            values["chunk_count"] = chunk_count
        if token_count is not None:
            values["token_count"] = token_count
        if metadata is not None:
            values["metadata_json"] = dict(metadata)

        with self.database.engine.begin() as connection:
            result = connection.execute(
                update(knowledge_documents)
                .where(
                    knowledge_documents.c.id == document_id,
                    knowledge_documents.c.status != "deleted",
                )
                .values(**values)
            )
        return result.rowcount == 1

    def delete_document(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        document_id: str,
    ) -> bool:
        """Soft-delete a document; the service must also delete Milvus rows."""

        owned_document = (
            select(knowledge_documents.c.id)
            .select_from(
                knowledge_documents.join(
                    knowledge_bases,
                    knowledge_bases.c.id == knowledge_documents.c.knowledge_base_id,
                )
            )
            .where(
                knowledge_documents.c.id == document_id,
                knowledge_documents.c.knowledge_base_id == knowledge_base_id,
                knowledge_documents.c.status != "deleted",
                knowledge_bases.c.owner_user_id == owner_user_id,
                knowledge_bases.c.status == "active",
            )
        )
        with self.database.engine.begin() as connection:
            result = connection.execute(
                update(knowledge_documents)
                .where(knowledge_documents.c.id.in_(owned_document))
                .values(status="deleted", updated_at=utc_now())
            )
        return result.rowcount == 1

    # Chunks --------------------------------------------------------------
    def replace_document_chunks(
        self,
        document_id: str,
        knowledge_base_id: str,
        chunks: Sequence[ChunkCandidate],
    ) -> list[dict[str, Any]]:
        """Replace every PostgreSQL chunk for a document in one transaction."""

        indices = [chunk.index for chunk in chunks]
        if len(indices) != len(set(indices)):
            raise ValueError("同一文档中的 chunk.index 不能重复")
        if any(not chunk.content.strip() for chunk in chunks):
            raise ValueError("Chunk 正文不能为空")

        now = utc_now()
        rows = [
            {
                "id": _new_id(),
                "knowledge_base_id": knowledge_base_id,
                "document_id": document_id,
                "chunk_index": chunk.index,
                "content": chunk.content,
                "content_hash": hashlib.sha256(
                    chunk.content.encode("utf-8")
                ).hexdigest(),
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "heading_path": list(chunk.heading_path),
                "source_block_indices": list(chunk.source_block_indices),
                "estimated_tokens": chunk.estimated_tokens,
                "created_at": now,
            }
            for chunk in chunks
        ]

        with self.database.engine.begin() as connection:
            document = (
                connection.execute(
                    select(knowledge_documents.c.id).where(
                        knowledge_documents.c.id == document_id,
                        knowledge_documents.c.knowledge_base_id == knowledge_base_id,
                        knowledge_documents.c.status != "deleted",
                    )
                )
                .mappings()
                .first()
            )
            if document is None:
                raise LookupError("文档不存在，或文档与知识库不匹配")

            connection.execute(
                delete(knowledge_chunks).where(
                    knowledge_chunks.c.document_id == document_id
                )
            )
            if rows:
                connection.execute(insert(knowledge_chunks), rows)
            connection.execute(
                update(knowledge_documents)
                .where(knowledge_documents.c.id == document_id)
                .values(
                    chunk_count=len(rows),
                    token_count=sum(chunk.estimated_tokens for chunk in chunks),
                    updated_at=now,
                )
            )

        return [
            {key: _public_value(value) for key, value in row.items()} for row in rows
        ]

    def get_chunks_by_ids(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        chunk_ids: Sequence[str],
    ) -> list[dict[str, Any]]:
        """Restore ready chunk content in the same order as Milvus results."""

        if not chunk_ids:
            return []
        unique_ids = list(dict.fromkeys(chunk_ids))
        query = (
            select(
                knowledge_chunks,
                knowledge_documents.c.filename,
                knowledge_documents.c.mime_type,
                knowledge_documents.c.metadata_json.label("document_metadata"),
            )
            .select_from(
                knowledge_chunks.join(
                    knowledge_documents,
                    knowledge_documents.c.id == knowledge_chunks.c.document_id,
                ).join(
                    knowledge_bases,
                    knowledge_bases.c.id == knowledge_chunks.c.knowledge_base_id,
                )
            )
            .where(
                knowledge_chunks.c.id.in_(unique_ids),
                knowledge_chunks.c.knowledge_base_id == knowledge_base_id,
                knowledge_documents.c.status == "ready",
                knowledge_bases.c.owner_user_id == owner_user_id,
                knowledge_bases.c.status == "active",
            )
        )
        with self.database.engine.begin() as connection:
            rows = connection.execute(query).mappings().all()
        by_id = {str(row["id"]): _row_dict(row) or {} for row in rows}
        return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]

    # Ingestion jobs ------------------------------------------------------
    def create_ingestion_job(self, document_id: str) -> dict[str, Any]:
        now = utc_now()
        job_id = _new_id()
        with self.database.engine.begin() as connection:
            document = connection.execute(
                select(knowledge_documents.c.id).where(
                    knowledge_documents.c.id == document_id,
                    knowledge_documents.c.status != "deleted",
                )
            ).first()
            if document is None:
                raise LookupError("文档不存在")
            connection.execute(
                insert(knowledge_ingestion_jobs).values(
                    id=job_id,
                    document_id=document_id,
                    status="queued",
                    progress=0,
                    current_stage="queued",
                    retry_count=0,
                    error_message=None,
                    created_at=now,
                    updated_at=now,
                    started_at=None,
                    finished_at=None,
                )
            )
            row = (
                connection.execute(
                    select(knowledge_ingestion_jobs).where(
                        knowledge_ingestion_jobs.c.id == job_id
                    )
                )
                .mappings()
                .one()
            )
        return _row_dict(row) or {}

    def get_ingestion_job(
        self, job_id: str, *, owner_user_id: str | None = None
    ) -> dict[str, Any] | None:
        query = select(knowledge_ingestion_jobs)
        if owner_user_id is None:
            query = query.where(knowledge_ingestion_jobs.c.id == job_id)
        else:
            query = (
                query.select_from(
                    knowledge_ingestion_jobs.join(
                        knowledge_documents,
                        knowledge_documents.c.id
                        == knowledge_ingestion_jobs.c.document_id,
                    ).join(
                        knowledge_bases,
                        knowledge_bases.c.id
                        == knowledge_documents.c.knowledge_base_id,
                    )
                )
                .where(
                    knowledge_ingestion_jobs.c.id == job_id,
                    knowledge_documents.c.status != "deleted",
                    knowledge_bases.c.owner_user_id == owner_user_id,
                    knowledge_bases.c.status == "active",
                )
            )
        with self.database.engine.begin() as connection:
            row = connection.execute(query).mappings().first()
        return _row_dict(row)

    def update_ingestion_job(
        self,
        job_id: str,
        status: str,
        progress: int,
        current_stage: str,
        *,
        error_message: str | None = None,
        increment_retry: bool = False,
    ) -> bool:
        _ensure_job_status(status)
        if not 0 <= progress <= 100:
            raise ValueError("progress 必须在 0 到 100 之间")
        if not current_stage.strip():
            raise ValueError("current_stage 不能为空")

        now = utc_now()
        with self.database.engine.begin() as connection:
            current = (
                connection.execute(
                    select(knowledge_ingestion_jobs).where(
                        knowledge_ingestion_jobs.c.id == job_id
                    )
                )
                .mappings()
                .first()
            )
            if current is None:
                return False

            values: dict[str, Any] = {
                "status": status,
                "progress": progress,
                "current_stage": current_stage.strip()[:50],
                "error_message": (error_message or "")[:2000] or None,
                "retry_count": int(current["retry_count"])
                + (1 if increment_retry else 0),
                "updated_at": now,
            }
            if status == "running" and current["started_at"] is None:
                values["started_at"] = now
            if status == "running":
                # A failed/interrupted job may be retried with the same ID.
                values["finished_at"] = None
            if status in _TERMINAL_JOB_STATUSES:
                values["finished_at"] = now
                if status == "completed":
                    values["progress"] = 100

            result = connection.execute(
                update(knowledge_ingestion_jobs)
                .where(knowledge_ingestion_jobs.c.id == job_id)
                .values(**values)
            )
        return result.rowcount == 1


# Shared repository for API/service code. Tests should inject their own Database.
knowledge_repository = KnowledgeRepository()


__all__ = ["KnowledgeRepository", "knowledge_repository"]
