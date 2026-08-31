"""Dense retrieval over local TEI embeddings, Milvus and PostgreSQL."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Protocol, Sequence

from app.knowledge.embeddings import EmbeddingProvider
from app.knowledge.milvus_store import MilvusStore
from app.knowledge.repository import KnowledgeRepository, knowledge_repository


class QueryEmbeddingClient(Protocol):
    model: str
    dimension: int

    def embed_query(self, query: str) -> list[float]: ...


class SearchVectorStore(Protocol):
    dimension: int

    def search(
        self,
        knowledge_base_id: str,
        query_vector: list[float],
        limit: int = 8,
    ) -> list[dict[str, Any]]: ...


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One ready PostgreSQL chunk enriched with its Milvus score."""

    chunk_id: str
    knowledge_base_id: str
    document_id: str
    filename: str
    mime_type: str | None
    chunk_index: int
    content: str
    content_hash: str
    page_start: int | None
    page_end: int | None
    heading_path: tuple[str, ...]
    source_block_indices: tuple[int, ...]
    estimated_tokens: int
    document_metadata: dict[str, Any]
    score: float

    @property
    def citation(self) -> str:
        """Return a compact human-readable source location."""

        location = self.filename
        if self.page_start is not None:
            if self.page_end is not None and self.page_end != self.page_start:
                location += f"，第 {self.page_start}-{self.page_end} 页"
            else:
                location += f"，第 {self.page_start} 页"
        if self.heading_path:
            location += "，" + " > ".join(self.heading_path)
        return location

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["heading_path"] = list(self.heading_path)
        value["source_block_indices"] = list(self.source_block_indices)
        value["citation"] = self.citation
        return value


class KnowledgeRetriever:
    """Retrieve only chunks the current user may read.

    Milvus chooses candidate IDs and ranking. PostgreSQL remains authoritative
    for ownership, document readiness and source content. Stale Milvus IDs are
    silently skipped because they cannot be restored from an accessible ready
    document.
    """

    def __init__(
        self,
        repository: KnowledgeRepository | None = None,
        embedding_provider: QueryEmbeddingClient | None = None,
        vector_store: SearchVectorStore | None = None,
    ) -> None:
        self.repository = repository or knowledge_repository

        self._owns_embedding_provider = embedding_provider is None
        self.embedding_provider = embedding_provider or EmbeddingProvider()

        self._owns_vector_store = vector_store is None
        self.vector_store = vector_store or MilvusStore(
            dimension=self.embedding_provider.dimension
        )

    def close(self) -> None:
        if self._owns_embedding_provider:
            close_embedding = getattr(self.embedding_provider, "close", None)
            if callable(close_embedding):
                close_embedding()

        if self._owns_vector_store:
            client = getattr(self.vector_store, "client", None)
            close_milvus = getattr(client, "close", None)
            if callable(close_milvus):
                close_milvus()

    def __enter__(self) -> KnowledgeRetriever:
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
    def _normalize_hits(
        hits: Sequence[dict[str, Any]],
        min_score: float | None,
    ) -> tuple[list[str], dict[str, float]]:
        """Validate, threshold and deduplicate Milvus results."""

        chunk_ids: list[str] = []
        scores: dict[str, float] = {}
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            raw_chunk_id = hit.get("chunk_id")
            raw_score = hit.get("score")
            if not isinstance(raw_chunk_id, str) or not raw_chunk_id:
                continue
            if isinstance(raw_score, bool) or not isinstance(raw_score, int | float):
                continue
            score = float(raw_score)
            if not math.isfinite(score):
                continue
            if min_score is not None and score < min_score:
                continue

            # Milvus primary keys should already be unique. Keeping the first
            # occurrence preserves the vector engine's ranking if malformed
            # or mocked results contain duplicates.
            if raw_chunk_id not in scores:
                chunk_ids.append(raw_chunk_id)
                scores[raw_chunk_id] = score
        return chunk_ids, scores

    @staticmethod
    def _to_retrieved_chunk(
        row: dict[str, Any], score: float
    ) -> RetrievedChunk:
        metadata = row.get("document_metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        heading_path = row.get("heading_path")
        if not isinstance(heading_path, (list, tuple)):
            heading_path = []
        source_indices = row.get("source_block_indices")
        if not isinstance(source_indices, (list, tuple)):
            source_indices = []

        return RetrievedChunk(
            chunk_id=str(row["id"]),
            knowledge_base_id=str(row["knowledge_base_id"]),
            document_id=str(row["document_id"]),
            filename=str(row["filename"]),
            mime_type=(str(row["mime_type"]) if row.get("mime_type") else None),
            chunk_index=int(row["chunk_index"]),
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
            page_start=(
                int(row["page_start"])
                if row.get("page_start") is not None
                else None
            ),
            page_end=(
                int(row["page_end"])
                if row.get("page_end") is not None
                else None
            ),
            heading_path=tuple(str(item) for item in heading_path),
            source_block_indices=tuple(int(item) for item in source_indices),
            estimated_tokens=int(row["estimated_tokens"]),
            document_metadata=dict(metadata),
            score=score,
        )

    def retrieve(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        query: str,
        *,
        limit: int = 8,
        min_score: float | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a query, search Milvus and restore authorized chunk content."""

        if not isinstance(query, str):
            raise TypeError("query 必须是字符串")
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("query 不能为空")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("limit 必须是整数")
        if not 1 <= limit <= 100:
            raise ValueError("limit 必须在 1 到 100 之间")
        if min_score is not None:
            if (
                isinstance(min_score, bool)
                or not isinstance(min_score, int | float)
            ):
                raise TypeError("min_score 必须是数字")
            if not math.isfinite(min_score) or not -1.0 <= min_score <= 1.0:
                raise ValueError("COSINE min_score 必须在 -1 到 1 之间")

        knowledge_base = self.repository.get_knowledge_base(
            owner_user_id, knowledge_base_id
        )
        if knowledge_base is None:
            raise LookupError("知识库不存在或不属于当前用户")
        self._validate_configuration(knowledge_base)

        query_vector = self.embedding_provider.embed_query(clean_query)
        if len(query_vector) != int(knowledge_base["embedding_dimension"]):
            raise RuntimeError(
                "查询向量维度错误："
                f"期望={knowledge_base['embedding_dimension']}，"
                f"实际={len(query_vector)}"
            )

        hits = self.vector_store.search(
            knowledge_base_id,
            query_vector,
            limit=limit,
        )
        chunk_ids, scores = self._normalize_hits(hits, min_score)
        if not chunk_ids:
            return []

        rows = self.repository.get_chunks_by_ids(
            owner_user_id, knowledge_base_id, chunk_ids
        )
        results = [
            self._to_retrieved_chunk(row, scores[str(row["id"])])
            for row in rows
            if str(row["id"]) in scores
        ]
        return results[:limit]

    def retrieve_dicts(
        self,
        owner_user_id: str,
        knowledge_base_id: str,
        query: str,
        *,
        limit: int = 8,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """JSON-friendly wrapper for API and tool callers."""

        return [
            result.to_dict()
            for result in self.retrieve(
                owner_user_id,
                knowledge_base_id,
                query,
                limit=limit,
                min_score=min_score,
            )
        ]


def build_retrieval_context(results: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks as a source-labelled LLM context block."""

    sections: list[str] = []
    for index, result in enumerate(results, start=1):
        sections.append(
            "\n".join(
                [
                    f"[资料 {index}]",
                    f"来源：{result.citation}",
                    f"相似度：{result.score:.4f}",
                    result.content,
                ]
            )
        )
    return "\n\n".join(sections)


def retrieve(
    owner_user_id: str,
    knowledge_base_id: str,
    query: str,
    *,
    limit: int = 8,
    min_score: float | None = None,
) -> list[RetrievedChunk]:
    """Convenience entry point using configured PostgreSQL, TEI and Milvus."""

    with KnowledgeRetriever() as retriever:
        return retriever.retrieve(
            owner_user_id,
            knowledge_base_id,
            query,
            limit=limit,
            min_score=min_score,
        )


__all__ = [
    "KnowledgeRetriever",
    "RetrievedChunk",
    "build_retrieval_context",
    "retrieve",
]
