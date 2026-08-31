"""Tests for the first-stage PostgreSQL knowledge repository."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from app.core.database import Database
from app.knowledge.repository import KnowledgeRepository
from app.knowledge.schemas import ChunkCandidate


class KnowledgeRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        database_path = Path(self.temp_dir.name) / "knowledge.sqlite3"
        self.database_url = f"sqlite+pysqlite:///{database_path.as_posix()}"
        self.database = Database(self.database_url)
        self.database.initialize()
        self.repository = KnowledgeRepository(self.database)
        self.alice = self.database.create_user(
            "alice", "alice@example.com", "test-password-hash"
        )
        self.bob = self.database.create_user(
            "bob", "bob@example.com", "test-password-hash"
        )

    def tearDown(self) -> None:
        self.database.dispose()
        self.temp_dir.cleanup()

    def _create_base_and_document(self) -> tuple[dict, dict]:
        knowledge_base = self.repository.create_knowledge_base(
            self.alice["id"],
            "供应链资料",
            "中英文 PDF",
            "intfloat/multilingual-e5-small",
            384,
        )
        content = b"fake-pdf-content"
        document = self.repository.create_document(
            self.alice["id"],
            knowledge_base["id"],
            "risk-report.pdf",
            "data/knowledge/risk-report.pdf",
            hashlib.sha256(content).hexdigest(),
            "application/pdf",
            len(content),
            {"source": "unit-test"},
        )
        return knowledge_base, document

    def test_owner_isolation_and_soft_delete(self) -> None:
        knowledge_base, document = self._create_base_and_document()

        self.assertIsNotNone(
            self.repository.get_knowledge_base(
                self.alice["id"], knowledge_base["id"]
            )
        )
        self.assertIsNone(
            self.repository.get_knowledge_base(
                self.bob["id"], knowledge_base["id"]
            )
        )
        self.assertIsNone(
            self.repository.get_document(
                self.bob["id"], knowledge_base["id"], document["id"]
            )
        )
        with self.assertRaises(LookupError):
            self.repository.create_document(
                self.bob["id"],
                knowledge_base["id"],
                "forbidden.pdf",
                "data/forbidden.pdf",
                hashlib.sha256(b"forbidden").hexdigest(),
                "application/pdf",
                9,
            )

        self.assertTrue(
            self.repository.delete_knowledge_base(
                self.alice["id"], knowledge_base["id"]
            )
        )
        self.assertEqual([], self.repository.list_knowledge_bases(self.alice["id"]))
        self.assertEqual(
            [],
            self.repository.list_documents(self.alice["id"], knowledge_base["id"]),
        )

    def test_chunks_jobs_and_reopen(self) -> None:
        knowledge_base, document = self._create_base_and_document()
        job = self.repository.create_ingestion_job(document["id"])
        self.assertIsNone(
            self.repository.get_ingestion_job(
                job["id"], owner_user_id=self.bob["id"]
            )
        )
        self.assertTrue(
            self.repository.update_ingestion_job(
                job["id"], "running", 20, "parsing"
            )
        )

        candidates = [
            ChunkCandidate(
                index=0,
                content="企业面临供应链中断风险。",
                page_start=1,
                page_end=1,
                heading_path=("风险因素",),
                source_block_indices=(0, 1),
                estimated_tokens=14,
            ),
            ChunkCandidate(
                index=1,
                content="The company mitigates supplier concentration risk.",
                page_start=2,
                page_end=2,
                heading_path=("Risk mitigation",),
                source_block_indices=(2,),
                estimated_tokens=12,
            ),
        ]
        inserted = self.repository.replace_document_chunks(
            document["id"], knowledge_base["id"], candidates
        )
        self.assertEqual(2, len(inserted))
        self.assertTrue(
            self.repository.update_document_status(document["id"], "ready")
        )
        self.assertTrue(
            self.repository.update_ingestion_job(
                job["id"], "completed", 90, "completed"
            )
        )

        requested_ids = [inserted[1]["id"], inserted[0]["id"]]
        restored = self.repository.get_chunks_by_ids(
            self.alice["id"], knowledge_base["id"], requested_ids
        )
        self.assertEqual(requested_ids, [chunk["id"] for chunk in restored])
        self.assertEqual(candidates[1].content, restored[0]["content"])

        saved_document = self.repository.get_document(
            self.alice["id"], knowledge_base["id"], document["id"]
        )
        self.assertEqual(2, saved_document["chunk_count"])
        self.assertEqual(26, saved_document["token_count"])
        saved_job = self.repository.get_ingestion_job(job["id"])
        self.assertEqual("completed", saved_job["status"])
        self.assertEqual(100, saved_job["progress"])
        self.assertIsNotNone(saved_job["started_at"])
        self.assertIsNotNone(saved_job["finished_at"])

        reopened_database = Database(self.database_url)
        reopened_repository = KnowledgeRepository(reopened_database)
        try:
            reopened = reopened_repository.get_chunks_by_ids(
                self.alice["id"], knowledge_base["id"], requested_ids
            )
            self.assertEqual(requested_ids, [chunk["id"] for chunk in reopened])
        finally:
            reopened_database.dispose()

    def test_chunks_are_hidden_until_document_is_ready(self) -> None:
        knowledge_base, document = self._create_base_and_document()
        inserted = self.repository.replace_document_chunks(
            document["id"],
            knowledge_base["id"],
            [
                ChunkCandidate(
                    index=0,
                    content="not ready",
                    page_start=None,
                    page_end=None,
                    heading_path=(),
                    source_block_indices=(0,),
                    estimated_tokens=2,
                )
            ],
        )
        result = self.repository.get_chunks_by_ids(
            self.alice["id"], knowledge_base["id"], [inserted[0]["id"]]
        )
        self.assertEqual([], result)

    def test_soft_deleted_document_can_be_reused_for_same_hash(self) -> None:
        knowledge_base, document = self._create_base_and_document()
        content = b"fake-pdf-content"
        file_hash = hashlib.sha256(content).hexdigest()

        self.assertTrue(
            self.repository.delete_document(
                self.alice["id"], knowledge_base["id"], document["id"]
            )
        )
        self.assertIsNone(
            self.repository.get_document_by_hash(
                self.alice["id"], knowledge_base["id"], file_hash
            )
        )
        deleted = self.repository.get_document_by_hash(
            self.alice["id"], knowledge_base["id"], file_hash, include_deleted=True
        )
        self.assertEqual("deleted", deleted["status"])

        restored = self.repository.restore_deleted_document(
            self.alice["id"],
            knowledge_base["id"],
            document["id"],
            filename="risk-report-again.pdf",
            storage_path="data/knowledge/risk-report-again.pdf",
            file_hash=file_hash,
            mime_type="application/pdf",
            file_size=len(content),
            metadata={"reuploaded": True},
        )
        self.assertEqual(document["id"], restored["id"])
        self.assertEqual("uploaded", restored["status"])
        self.assertEqual("risk-report-again.pdf", restored["filename"])
        self.assertEqual(
            "uploaded",
            self.repository.get_document(
                self.alice["id"], knowledge_base["id"], document["id"]
            )["status"],
        )


if __name__ == "__main__":
    unittest.main()
