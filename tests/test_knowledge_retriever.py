"""Tests for dense retrieval without calling TEI or Milvus."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from typing import Any

from app.core.database import Database
from app.knowledge.repository import KnowledgeRepository
from app.knowledge.retriever import KnowledgeRetriever, build_retrieval_context
from app.knowledge.chunker import ParentChildDocumentChunker
from app.knowledge.schemas import ChunkCandidate, ParsedBlock, ParsedDocument


class FakeQueryEmbeddings:
    model = "intfloat/multilingual-e5-small"
    dimension = 4

    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_query(self, query: str) -> list[float]:
        self.queries.append(query)
        return [1.0, 0.0, 0.0, 0.0]


class FakeSearchStore:
    dimension = 4

    def __init__(self, hits: list[dict[str, Any]]) -> None:
        self.hits = hits
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        knowledge_base_id: str,
        query_vector: list[float],
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        self.calls.append(
            {
                "knowledge_base_id": knowledge_base_id,
                "query_vector": query_vector,
                "limit": limit,
            }
        )
        return self.hits[:limit]


class KnowledgeRetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        database_path = Path(self.temp_dir.name) / "retriever.sqlite3"
        self.database = Database(
            f"sqlite+pysqlite:///{database_path.as_posix()}"
        )
        self.database.initialize()
        self.repository = KnowledgeRepository(self.database)
        self.owner = self.database.create_user(
            "retriever_owner", "owner@example.com", "password-hash"
        )
        self.other_user = self.database.create_user(
            "retriever_other", "other-retriever@example.com", "password-hash"
        )
        self.knowledge_base = self.repository.create_knowledge_base(
            self.owner["id"],
            "企业资料",
            embedding_model=FakeQueryEmbeddings.model,
            embedding_dimension=FakeQueryEmbeddings.dimension,
        )
        payload = b"fake report"
        self.document = self.repository.create_document(
            self.owner["id"],
            self.knowledge_base["id"],
            "risk-report.pdf",
            str(Path(self.temp_dir.name) / "risk-report.pdf"),
            hashlib.sha256(payload).hexdigest(),
            "application/pdf",
            len(payload),
            {"year": 2026},
        )
        self.chunks = self.repository.replace_document_chunks(
            self.document["id"],
            self.knowledge_base["id"],
            [
                ChunkCandidate(
                    index=0,
                    content="企业面临供应链中断风险。",
                    page_start=3,
                    page_end=3,
                    heading_path=("风险因素",),
                    source_block_indices=(0,),
                    estimated_tokens=14,
                ),
                ChunkCandidate(
                    index=1,
                    content="Supplier concentration is a material risk.",
                    page_start=8,
                    page_end=9,
                    heading_path=("Risk Factors", "Supply Chain"),
                    source_block_indices=(1, 2),
                    estimated_tokens=10,
                ),
            ],
        )
        self.repository.update_document_status(self.document["id"], "ready")

    def tearDown(self) -> None:
        self.database.dispose()
        self.temp_dir.cleanup()

    def _retriever(
        self, hits: list[dict[str, Any]]
    ) -> tuple[KnowledgeRetriever, FakeQueryEmbeddings, FakeSearchStore]:
        embeddings = FakeQueryEmbeddings()
        vector_store = FakeSearchStore(hits)
        retriever = KnowledgeRetriever(
            repository=self.repository,
            embedding_provider=embeddings,
            vector_store=vector_store,
        )
        return retriever, embeddings, vector_store

    def test_restores_content_in_milvus_order_and_skips_stale_ids(self) -> None:
        retriever, embeddings, vector_store = self._retriever(
            [
                {"chunk_id": self.chunks[1]["id"], "score": 0.94},
                {"chunk_id": "stale-chunk-id", "score": 0.92},
                {"chunk_id": self.chunks[0]["id"], "score": 0.81},
                {"chunk_id": self.chunks[1]["id"], "score": 0.99},
                {"chunk_id": None, "score": 1.0},
            ]
        )

        results = retriever.retrieve(
            self.owner["id"],
            self.knowledge_base["id"],
            "企业有哪些供应链风险？",
            limit=5,
        )

        self.assertEqual(
            [self.chunks[1]["id"], self.chunks[0]["id"]],
            [result.chunk_id for result in results],
        )
        self.assertEqual([0.94, 0.81], [result.score for result in results])
        self.assertEqual(["企业有哪些供应链风险？"], embeddings.queries)
        self.assertEqual(5, vector_store.calls[0]["limit"])
        self.assertEqual("risk-report.pdf", results[0].filename)
        self.assertEqual({"year": 2026}, results[0].document_metadata)
        self.assertEqual("risk-report.pdf，第 8-9 页，Risk Factors > Supply Chain", results[0].citation)

        context = build_retrieval_context(results)
        self.assertIn("[资料 1]", context)
        self.assertIn("相似度：0.9400", context)
        self.assertIn(results[0].content, context)

    def test_min_score_filters_results(self) -> None:
        retriever, _embeddings, _vector_store = self._retriever(
            [
                {"chunk_id": self.chunks[0]["id"], "score": 0.91},
                {"chunk_id": self.chunks[1]["id"], "score": 0.70},
            ]
        )
        results = retriever.retrieve_dicts(
            self.owner["id"],
            self.knowledge_base["id"],
            "supply chain risk",
            min_score=0.8,
        )
        self.assertEqual([self.chunks[0]["id"]], [row["chunk_id"] for row in results])
        self.assertEqual(["风险因素"], results[0]["heading_path"])
        self.assertIn("citation", results[0])

    def test_hybrid_merges_channels_preserves_child_citation_and_expands_parent(self) -> None:
        parsed = ParsedDocument(Path("risk-report.pdf"), "risk-report.pdf", ".pdf", [
            ParsedBlock(0, "供应集中风险与替代安排。" * 35, "paragraph", page_number=3),
            ParsedBlock(1, "ABMM518 is the exact control ID. " * 18 + "Expanded explanation.",
                        "paragraph", page_number=4),
        ])
        chunks = ParentChildDocumentChunker().chunk_document(parsed)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(chunk.page_start == chunk.page_end == chunk.parent.page_start for chunk in chunks))
        self.assertTrue(all(chunk.content in chunk.parent.content for chunk in chunks))
        stored = self.repository.replace_document_chunks(self.document["id"], self.knowledge_base["id"], chunks)
        dense_ids = [chunk["id"] for chunk in stored if chunk["page_start"] == 3]
        retriever, _, _ = self._retriever([{"chunk_id": chunk_id, "score": 0.9} for chunk_id in dense_ids])
        results = retriever.retrieve(self.owner["id"], self.knowledge_base["id"], "ABMM518", min_score=0.65)
        self.assertEqual({3, 4}, {result.page_start for result in results})
        self.assertEqual(len(results), len({result.parent_id for result in results}))
        sparse_only = next(result for result in results if result.page_start == 4)
        self.assertIsNone(sparse_only.score)
        self.assertGreater(sparse_only.bm25_score, 0)
        self.assertIn("第 4 页", sparse_only.citation)
        self.assertIn("Expanded explanation.", build_retrieval_context(results))
        self.assertEqual([], self.repository.search_bm25(
            self.other_user["id"], self.knowledge_base["id"], ["abmm518"], 8,
        ))
        self.repository.update_document_status(self.document["id"], "indexing")
        self.assertEqual([], self.repository.search_bm25(
            self.owner["id"], self.knowledge_base["id"], ["abmm518"], 8,
        ))

    def test_wrong_owner_is_rejected_before_external_calls(self) -> None:
        retriever, embeddings, vector_store = self._retriever(
            [{"chunk_id": self.chunks[0]["id"], "score": 0.9}]
        )

        with self.assertRaises(LookupError):
            retriever.retrieve(
                self.other_user["id"],
                self.knowledge_base["id"],
                "private query",
            )
        self.assertEqual([], embeddings.queries)
        self.assertEqual([], vector_store.calls)

    def test_query_parameters_are_validated(self) -> None:
        retriever, _embeddings, _vector_store = self._retriever([])
        with self.assertRaises(ValueError):
            retriever.retrieve(
                self.owner["id"], self.knowledge_base["id"], "   "
            )
        with self.assertRaises(ValueError):
            retriever.retrieve(
                self.owner["id"],
                self.knowledge_base["id"],
                "query",
                limit=0,
            )
        with self.assertRaises(ValueError):
            retriever.retrieve(
                self.owner["id"],
                self.knowledge_base["id"],
                "query",
                min_score=1.1,
            )


if __name__ == "__main__":
    unittest.main()
