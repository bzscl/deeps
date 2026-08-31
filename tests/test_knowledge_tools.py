"""Tests for permission-aware Agent knowledge tools."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from app.api.context import (
    reset_session_context,
    set_session_context,
    set_user_context,
)
from app.knowledge.retriever import RetrievedChunk
from app.tools.knowledge_tools import (
    list_knowledge_bases,
    search_private_knowledge,
)


class FakeRepository:
    def __init__(self) -> None:
        self.user_ids: list[str] = []

    def list_knowledge_bases(self, user_id: str) -> list[dict]:
        self.user_ids.append(user_id)
        return [
            {
                "id": "kb-001",
                "name": "风险资料",
                "description": "中英文年报",
                "embedding_model": "test-model",
            }
        ]

    def list_documents(self, user_id: str, knowledge_base_id: str) -> list[dict]:
        self.user_ids.append(user_id)
        return [{"status": "ready"}, {"status": "failed"}]


class FakeRetriever:
    calls: list[tuple] = []

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info: object) -> None:
        return None

    def retrieve(
        self,
        user_id: str,
        knowledge_base_id: str,
        query: str,
        *,
        limit: int,
        min_score: float,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            (user_id, knowledge_base_id, query, limit, min_score)
        )
        return [
            RetrievedChunk(
                chunk_id="chunk-001",
                knowledge_base_id=knowledge_base_id,
                document_id="doc-001",
                filename="report.pdf",
                mime_type="application/pdf",
                chunk_index=0,
                content="供应链中断是主要风险。",
                content_hash="hash",
                page_start=3,
                page_end=3,
                heading_path=("风险因素",),
                source_block_indices=(0,),
                estimated_tokens=12,
                document_metadata={},
                score=0.91,
            )
        ]


class KnowledgeToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session_token = set_session_context("test")
        self.user_token = set_user_context("user-001")

    def tearDown(self) -> None:
        reset_session_context(
            self.session_token,
            user_token=self.user_token,
        )

    def test_list_uses_server_side_user_context(self) -> None:
        repository = FakeRepository()
        with patch(
            "app.tools.knowledge_tools.knowledge_repository", repository
        ):
            output = list_knowledge_bases.invoke({})

        payload = json.loads(output)
        knowledge_base = payload["knowledge_bases"][0]
        self.assertEqual("kb-001", knowledge_base["knowledge_base_id"])
        self.assertEqual(2, knowledge_base["document_count"])
        self.assertEqual(1, knowledge_base["ready_document_count"])
        self.assertEqual(["user-001", "user-001"], repository.user_ids)

    def test_search_uses_context_and_returns_source_labels(self) -> None:
        FakeRetriever.calls = []
        with patch(
            "app.tools.knowledge_tools.KnowledgeRetriever", FakeRetriever
        ):
            output = search_private_knowledge.invoke(
                {
                    "knowledge_base_id": "kb-001",
                    "query": "有哪些供应链风险？",
                    "limit": 5,
                    "min_score": 0.7,
                }
            )

        self.assertEqual(
            [
                (
                    "user-001",
                    "kb-001",
                    "有哪些供应链风险？",
                    5,
                    0.7,
                )
            ],
            FakeRetriever.calls,
        )
        self.assertIn("来源：report.pdf，第 3 页，风险因素", output)
        self.assertIn("供应链中断是主要风险", output)

    def test_missing_user_context_fails_closed(self) -> None:
        reset_session_context(
            self.session_token,
            user_token=self.user_token,
        )
        self.session_token = set_session_context("test")
        self.user_token = set_user_context("")

        output = list_knowledge_bases.invoke({})
        self.assertIn("缺少登录用户上下文", output)


if __name__ == "__main__":
    unittest.main()
