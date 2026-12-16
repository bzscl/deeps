"""Tests for the document ingestion coordinator without external services."""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

from docx import Document

from app.core.database import Database
from app.knowledge.ingestion import (
    DocumentIngestionError,
    DocumentIngestionService,
)
from app.knowledge.repository import KnowledgeRepository
from app.knowledge.lexical import lexical_terms
from app.knowledge.parser import parse_document


class FakeEmbeddingProvider:
    model = "intfloat/multilingual-e5-small"
    dimension = 4

    def __init__(self) -> None:
        self.received_texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.received_texts = list(texts)
        return [
            [1.0, float(index), 0.0, 0.0]
            for index, _text in enumerate(texts)
        ]


class FakeMilvusStore:
    dimension = 4

    def __init__(self, *, fail_insert: bool = False) -> None:
        self.fail_insert = fail_insert
        self.deleted_document_ids: list[str] = []
        self.deleted_chunks: list[str] = []
        self.rows: list[dict[str, Any]] = []
        self.flush: bool | None = None

    def delete_document(self, document_id: str) -> dict[str, Any]:
        self.deleted_document_ids.append(document_id)
        count = len(self.rows)
        self.rows = [row for row in self.rows if row["document_id"] != document_id]
        return {"delete_count": count - len(self.rows)}

    def insert_chunks(
        self, rows: list[dict[str, Any]], flush: bool = False
    ) -> dict[str, Any]:
        self.rows.extend(rows)
        self.flush = flush
        if self.fail_insert:
            raise RuntimeError("simulated Milvus failure")
        return {
            "insert_count": len(rows),
            "ids": [row["chunk_id"] for row in rows],
        }

    def delete_chunks(self, chunk_ids: list[str]) -> None:
        self.deleted_chunks.extend(chunk_ids)
        self.rows = [row for row in self.rows if row["chunk_id"] not in chunk_ids]


class KnowledgeIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        database_path = root / "ingestion.sqlite3"
        self.database = Database(
            f"sqlite+pysqlite:///{database_path.as_posix()}"
        )
        self.database.initialize()
        self.repository = KnowledgeRepository(self.database)
        self.user = self.database.create_user(
            "ingestion_user",
            "ingestion@example.com",
            "test-password-hash",
        )
        self.knowledge_base = self.repository.create_knowledge_base(
            self.user["id"],
            "测试知识库",
            embedding_model=FakeEmbeddingProvider.model,
            embedding_dimension=FakeEmbeddingProvider.dimension,
        )
        self.document_path = root / "bilingual.txt"
        self.document_path.write_text(
            "企业面临供应链中断风险。\n\n"
            "The company has supplier concentration risk.",
            encoding="utf-8",
        )
        content = self.document_path.read_bytes()
        self.document = self.repository.create_document(
            self.user["id"],
            self.knowledge_base["id"],
            self.document_path.name,
            str(self.document_path),
            hashlib.sha256(content).hexdigest(),
            "text/plain",
            len(content),
            {"uploaded_by": "test"},
        )

    def tearDown(self) -> None:
        self.database.dispose()
        self.temp_dir.cleanup()

    def _service(
        self, vector_store: FakeMilvusStore
    ) -> tuple[DocumentIngestionService, FakeEmbeddingProvider]:
        embeddings = FakeEmbeddingProvider()
        service = DocumentIngestionService(
            repository=self.repository,
            embedding_provider=embeddings,
            vector_store=vector_store,
        )
        return service, embeddings

    @unittest.skipUnless(os.getenv("TEST_MINERU") == "1", "Requires the local MinerU runtime")
    def test_mineru_table_is_searchable_and_survives_failed_rebuild(self) -> None:
        path = self.document_path.with_suffix(".docx")
        doc = Document()
        doc.add_heading("业务报告", 1)
        table = doc.add_table(2, 2)
        table.cell(0, 0).text = "地区"
        table.cell(0, 1).text = "销售额"
        table.cell(1, 0).text = "华东"
        table.cell(1, 1).text = "867亿元"
        doc.save(path)
        content = path.read_bytes()
        user, base = self.user["id"], self.knowledge_base["id"]
        document = self.repository.create_document(
            user, base, path.name, str(path), hashlib.sha256(content).hexdigest(),
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document", len(content),
        )
        service, embeddings = self._service(FakeMilvusStore())
        service.parser = partial(parse_document, parser="mineru")
        service.ingest_document(user, base, document["id"])
        self.assertTrue(any("867亿元" in text for text in embeddings.received_texts))
        stored = self.repository.get_document(user, base, document["id"])
        self.assertEqual("mineru", stored["metadata_json"]["parser"])
        with patch.dict(os.environ, MINERU_PYTHON=str(path.with_suffix(".missing"))):
            with self.assertRaises(DocumentIngestionError):
                service.ingest_document(user, base, document["id"])
        hits = self.repository.search_bm25(user, base, lexical_terms("华东 867"), 5)
        self.assertTrue(hits)
        chunk, = self.repository.get_chunks_by_ids(user, base, [hits[0]["chunk_id"]])
        self.assertIn("867亿元", chunk["parent_content"])

    def test_complete_pipeline_uses_same_chunk_ids_in_both_stores(self) -> None:
        milvus = FakeMilvusStore()
        service, embeddings = self._service(milvus)

        result = service.ingest_document(
            self.user["id"],
            self.knowledge_base["id"],
            self.document["id"],
        )

        self.assertEqual("ready", result.status)
        self.assertGreater(result.chunk_count, 0)
        self.assertTrue(milvus.flush)
        self.assertEqual([self.document["id"]], milvus.deleted_document_ids)
        self.assertTrue(all(len(row["embedding"]) == 4 for row in milvus.rows))
        self.assertTrue(any("bilingual.txt" in text for text in embeddings.received_texts))

        chunk_ids = [row["chunk_id"] for row in milvus.rows]
        stored_chunks = self.repository.get_chunks_by_ids(
            self.user["id"], self.knowledge_base["id"], chunk_ids
        )
        self.assertEqual(chunk_ids, [chunk["id"] for chunk in stored_chunks])

        document = self.repository.get_document(
            self.user["id"], self.knowledge_base["id"], self.document["id"]
        )
        self.assertEqual("ready", document["status"])
        self.assertEqual(result.chunk_count, document["chunk_count"])
        self.assertEqual("plain-text", document["metadata_json"]["parser"])

        job = self.repository.get_ingestion_job(result.job_id)
        self.assertEqual("completed", job["status"])
        self.assertEqual(100, job["progress"])

    def test_milvus_failure_marks_job_and_document_failed(self) -> None:
        milvus = FakeMilvusStore(fail_insert=True)
        service, _embeddings = self._service(milvus)

        with self.assertRaises(DocumentIngestionError) as caught:
            service.ingest_document(
                self.user["id"],
                self.knowledge_base["id"],
                self.document["id"],
            )

        error = caught.exception
        self.assertEqual("indexing", error.stage)
        self.assertIsNotNone(error.job_id)
        # Once before replacement and once as failure cleanup.
        self.assertEqual(
            [self.document["id"], self.document["id"]],
            milvus.deleted_document_ids,
        )
        self.assertEqual([], milvus.rows)

        document = self.repository.get_document(
            self.user["id"], self.knowledge_base["id"], self.document["id"]
        )
        self.assertEqual("failed", document["status"])
        self.assertIn("simulated Milvus failure", document["error_message"])

        job = self.repository.get_ingestion_job(error.job_id)
        self.assertEqual("failed", job["status"])
        self.assertEqual("indexing", job["current_stage"])

        # Reuse the failed job after Milvus recovers.
        milvus.fail_insert = False
        result = service.ingest_document(
            self.user["id"],
            self.knowledge_base["id"],
            self.document["id"],
            job_id=error.job_id,
        )
        self.assertEqual("ready", result.status)
        retried_job = self.repository.get_ingestion_job(error.job_id)
        self.assertEqual("completed", retried_job["status"])
        self.assertEqual(1, retried_job["retry_count"])

    def test_ready_document_rebuild_keeps_previous_index_on_failure(self) -> None:
        milvus = FakeMilvusStore()
        service, _ = self._service(milvus)
        owner, base, doc = self.user["id"], self.knowledge_base["id"], self.document["id"]
        service.ingest_document(owner, base, doc)
        original = self.repository.get_document_chunk_ids(doc)

        milvus.fail_insert = True
        with self.assertRaises(DocumentIngestionError):
            service.ingest_document(owner, base, doc)
        self.assertEqual("ready", self.repository.get_document(owner, base, doc)["status"])
        self.assertEqual(original, self.repository.get_document_chunk_ids(doc))
        self.assertEqual(set(original), {row["chunk_id"] for row in milvus.rows})

        milvus.fail_insert = False
        service.ingest_document(owner, base, doc)
        updated = self.repository.get_document_chunk_ids(doc)
        self.assertTrue(set(updated).isdisjoint(original))
        self.assertEqual(set(updated), {row["chunk_id"] for row in milvus.rows})
        self.assertGreaterEqual(set(milvus.deleted_chunks), set(original))
        self.assertEqual([doc], milvus.deleted_document_ids)

    def test_wrong_owner_is_rejected_without_creating_a_job(self) -> None:
        other_user = self.database.create_user(
            "other_user", "other@example.com", "test-password-hash"
        )
        service, _embeddings = self._service(FakeMilvusStore())

        with self.assertRaises(LookupError):
            service.ingest_document(
                other_user["id"],
                self.knowledge_base["id"],
                self.document["id"],
            )

        document = self.repository.get_document(
            self.user["id"], self.knowledge_base["id"], self.document["id"]
        )
        self.assertEqual("uploaded", document["status"])


if __name__ == "__main__":
    unittest.main()
