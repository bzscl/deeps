"""Document ingestion pipeline for the self-hosted knowledge base.

The pipeline is deliberately synchronous: parsing, local TEI calls, database
writes and Milvus calls are all blocking operations.  A FastAPI endpoint can
run :meth:`DocumentIngestionService.ingest_document` with
``asyncio.to_thread`` without changing this domain code.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence
from uuid import uuid4

from app.knowledge.chunker import DocumentChunker, ParentChildDocumentChunker
from app.knowledge.embeddings import EmbeddingProvider
from app.knowledge.milvus_store import MilvusStore
from app.knowledge.parser import parse_document
from app.knowledge.repository import KnowledgeRepository, knowledge_repository
from app.knowledge.schemas import ChunkCandidate, ParsedDocument

logger = logging.getLogger(__name__)

class EmbeddingClient(Protocol):
    """Small interface required from an embedding provider."""

    model: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    """Small interface required from MilvusStore."""

    dimension: int

    def insert_chunks(
        self, rows: list[dict[str, Any]], flush: bool = False
    ) -> dict[str, Any]: ...

    def delete_document(self, document_id: str) -> dict[str, Any]: ...

    def delete_chunks(self, chunk_ids: list[str]) -> None: ...


Parser = Callable[[str | Path], ParsedDocument]


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Summary returned after one document becomes searchable."""

    job_id: str
    knowledge_base_id: str
    document_id: str
    status: str
    chunk_count: int
    token_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DocumentIngestionError(RuntimeError):
    """An ingestion stage failed after the job had been accepted."""

    def __init__(
        self,
        stage: str,
        document_id: str,
        job_id: str | None,
        message: str,
    ) -> None:
        super().__init__(f"文档入库失败（{stage}）：{message}")
        self.stage = stage
        self.document_id = document_id
        self.job_id = job_id


class DocumentIngestionService:
    """Coordinate parser, chunker, TEI, PostgreSQL and Milvus.

    PostgreSQL and Milvus cannot share one transaction.  The service therefore
    keeps the document outside the ``ready`` state until both stores contain
    matching chunk IDs.  Retrieval only exposes chunks belonging to ready
    documents, which hides partial writes from users.
    """

    def __init__(
        self,
        repository: KnowledgeRepository | None = None,
        embedding_provider: EmbeddingClient | None = None,
        vector_store: VectorStore | None = None,
        chunker: DocumentChunker | None = None,
        parser: Parser = parse_document,
    ) -> None:
        self.repository = repository or knowledge_repository

        self._owns_embedding_provider = embedding_provider is None
        self.embedding_provider = embedding_provider or EmbeddingProvider()

        self._owns_vector_store = vector_store is None
        self.vector_store = vector_store or MilvusStore(
            dimension=self.embedding_provider.dimension
        )

        self.chunker = chunker or ParentChildDocumentChunker()
        self.parser = parser

    def close(self) -> None:
        """Close resources created by this service instance."""

        if self._owns_embedding_provider:
            close_embedding = getattr(self.embedding_provider, "close", None)
            if callable(close_embedding):
                close_embedding()

        if self._owns_vector_store:
            client = getattr(self.vector_store, "client", None)
            close_milvus = getattr(client, "close", None)
            if callable(close_milvus):
                close_milvus()

    def __enter__(self) -> DocumentIngestionService:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def _validate_configuration(self, knowledge_base: dict[str, Any]) -> None:
        expected_dimension = int(knowledge_base["embedding_dimension"])
        expected_model = str(knowledge_base["embedding_model"])

        if self.embedding_provider.dimension != expected_dimension:
            raise ValueError(
                "EmbeddingProvider 维度与知识库不一致："
                f"知识库={expected_dimension}，"
                f"Provider={self.embedding_provider.dimension}"
            )
        if self.vector_store.dimension != expected_dimension:
            raise ValueError(
                "MilvusStore 维度与知识库不一致："
                f"知识库={expected_dimension}，"
                f"Milvus={self.vector_store.dimension}"
            )
        if self.embedding_provider.model != expected_model:
            raise ValueError(
                "Embedding 模型与知识库不一致："
                f"知识库={expected_model}，"
                f"Provider={self.embedding_provider.model}"
            )

    @staticmethod
    def _validate_vectors(
        vectors: Sequence[Sequence[float]],
        chunks: Sequence[ChunkCandidate],
        expected_dimension: int,
    ) -> None:
        if len(vectors) != len(chunks):
            raise RuntimeError(
                "Embedding 数量与 Chunk 数量不一致："
                f"Chunk={len(chunks)}，Embedding={len(vectors)}"
            )
        for index, vector in enumerate(vectors):
            if len(vector) != expected_dimension:
                raise RuntimeError(
                    f"第 {index} 个向量维度错误："
                    f"期望={expected_dimension}，实际={len(vector)}"
                )

    def _update_running_job(
        self,
        job_id: str,
        progress: int,
        stage: str,
        *,
        increment_retry: bool = False,
    ) -> None:
        updated = self.repository.update_ingestion_job(
            job_id,
            "running",
            progress,
            stage,
            increment_retry=increment_retry,
        )
        if not updated:
            raise LookupError("入库任务不存在")

    def ingest_document(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        document_id: str,
        *,
        job_id: str | None = None,
    ) -> IngestionResult:
        """Run all ingestion stages and return only after Milvus is searchable.

        When ``job_id`` is omitted, a queued ingestion job is created.  A
        failed or interrupted job may be passed again and its retry counter is
        increased.  Completed and cancelled jobs are not reusable.
        """

        stage = "validation"
        active_job_id: str | None = None
        milvus_touched = False
        staged_ids: list[str] = []
        published = False

        knowledge_base = self.repository.get_knowledge_base(
            owner_user_id, knowledge_base_id
        )
        if knowledge_base is None:
            raise LookupError("知识库不存在或不属于当前用户")

        document = self.repository.get_document(
            owner_user_id, knowledge_base_id, document_id
        )
        if document is None:
            raise LookupError("文档不存在或不属于当前知识库")
        rebuilding = document["status"] == "ready"

        try:
            self._validate_configuration(knowledge_base)

            retrying = False
            if job_id is None:
                job = self.repository.create_ingestion_job(document_id)
                active_job_id = str(job["id"])
            else:
                job = self.repository.get_ingestion_job(
                    job_id, owner_user_id=owner_user_id
                )
                if job is None or str(job["document_id"]) != document_id:
                    raise LookupError("入库任务不存在或不属于当前文档")
                if job["status"] not in {"queued", "failed", "interrupted"}:
                    raise RuntimeError(
                        f"状态为 {job['status']} 的入库任务不能再次执行"
                    )
                retrying = job["status"] in {"failed", "interrupted"}
                active_job_id = job_id

            self._update_running_job(
                active_job_id, 5, stage, increment_retry=retrying
            )

            file_path = Path(str(document["storage_path"])).expanduser()
            if not file_path.is_file():
                raise FileNotFoundError(f"待入库文件不存在：{file_path}")

            stage = "parsing"
            if not rebuilding:
                self.repository.update_document_status(document_id, "parsing")
            self._update_running_job(active_job_id, 10, stage)
            parsed_document = self.parser(file_path)

            stage = "chunking"
            if not rebuilding:
                self.repository.update_document_status(document_id, "chunking")
            self._update_running_job(active_job_id, 30, stage)
            chunks = self.chunker.chunk_document(parsed_document)
            if not chunks:
                raise ValueError("文档解析成功，但没有生成任何 Chunk")

            stage = "embedding"
            if not rebuilding:
                self.repository.update_document_status(document_id, "embedding")
            self._update_running_job(active_job_id, 45, stage)
            embedding_texts = [
                chunk.build_embedding_text(str(document["filename"]))
                for chunk in chunks
            ]
            vectors = self.embedding_provider.embed_documents(embedding_texts)
            expected_dimension = int(knowledge_base["embedding_dimension"])
            self._validate_vectors(vectors, chunks, expected_dimension)

            stage = "indexing"
            self._update_running_job(active_job_id, 80, stage)
            if rebuilding:
                previous_ids = self.repository.get_document_chunk_ids(document_id)
                staged_ids = [str(uuid4()) for _ in chunks]
                chunk_ids = staged_ids
            else:
                self.repository.update_document_status(document_id, "indexing")
                milvus_touched = True
                self.vector_store.delete_document(document_id)
                stored_chunks = self.repository.replace_document_chunks(document_id, knowledge_base_id, chunks)
                chunk_ids = [row["id"] for row in stored_chunks]
            vector_rows = [
                {
                    "chunk_id": chunk_id,
                    "knowledge_base_id": knowledge_base_id,
                    "document_id": document_id,
                    "embedding": list(vector),
                }
                for chunk_id, vector in zip(chunk_ids, vectors, strict=True)
            ]
            insert_result = self.vector_store.insert_chunks(
                vector_rows, flush=True
            )
            inserted_count = insert_result.get("insert_count")
            if inserted_count is not None and int(inserted_count) != len(vector_rows):
                raise RuntimeError(
                    "Milvus 实际写入数量不正确："
                    f"期望={len(vector_rows)}，实际={inserted_count}"
                )

            metadata = dict(document.get("metadata_json") or {})
            # A rebuild can switch between the native and MinerU parsers.
            for key in ("mineru_tier", "paragraph_count", "table_count", "page_count"):
                metadata.pop(key, None)
            metadata.update(parsed_document.metadata)
            metadata.update(
                {
                    "extension": parsed_document.extension,
                    "block_count": parsed_document.block_count,
                    "character_count": parsed_document.character_count,
                    "chunk_layout": "parent_child" if chunks[0].parent else "flat",
                }
            )
            token_count = sum(chunk.estimated_tokens for chunk in chunks)
            if rebuilding:
                # Staged vectors become searchable only when PostgreSQL publishes their IDs.
                self.repository.replace_document_chunks(
                    document_id, knowledge_base_id, chunks,
                    chunk_ids=staged_ids, ready_metadata=metadata,
                )
                published = True
                self._delete_retired_vectors(previous_ids, document_id)
            else:
                document_ready = self.repository.update_document_status(
                    document_id, "ready", chunk_count=len(chunks), token_count=token_count, metadata=metadata,
                )
                if not document_ready:
                    raise RuntimeError("文档状态更新为 ready 失败")
                published = True

            job_completed = self.repository.update_ingestion_job(
                active_job_id, "completed", 100, "completed"
            )
            if not job_completed:
                raise RuntimeError("入库任务完成状态保存失败")

            return IngestionResult(
                job_id=active_job_id,
                knowledge_base_id=knowledge_base_id,
                document_id=document_id,
                status="ready",
                chunk_count=len(chunks),
                token_count=token_count,
            )

        except Exception as exc:
            # Do not let best-effort cleanup hide the actual ingestion error.
            if staged_ids and not published:
                self._delete_retired_vectors(staged_ids, document_id)
            if milvus_touched and not published:
                try:
                    self.vector_store.delete_document(document_id)
                except Exception:
                    pass

            error_message = f"{stage}: {exc}"[:2000]
            if active_job_id is not None:
                if not rebuilding and not published:
                    try:
                        self.repository.update_document_status(
                            document_id, "failed", error_message=error_message
                        )
                    except Exception:
                        pass
                try:
                    self.repository.update_ingestion_job(
                        active_job_id,
                        "failed",
                        0,
                        stage,
                        error_message=error_message,
                    )
                except Exception:
                    pass

            raise DocumentIngestionError(
                stage,
                document_id,
                active_job_id,
                str(exc),
            ) from exc

    def _delete_retired_vectors(self, ids: list[str], document_id: str) -> None:
        try:
            self.vector_store.delete_chunks(ids)
        except Exception:
            logger.warning("Could not remove unpublished or retired vectors for %s", document_id, exc_info=True)


def ingest_document(
    owner_user_id: str,
    knowledge_base_id: str,
    document_id: str,
    *,
    job_id: str | None = None,
) -> IngestionResult:
    """Convenience entry point using configured PostgreSQL, TEI and Milvus."""

    with DocumentIngestionService() as service:
        return service.ingest_document(
            owner_user_id,
            knowledge_base_id,
            document_id,
            job_id=job_id,
        )


__all__ = [
    "DocumentIngestionError",
    "DocumentIngestionService",
    "IngestionResult",
    "ingest_document",
]
