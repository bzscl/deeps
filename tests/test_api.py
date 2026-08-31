"""认证、对话恢复、文件权限和 WebSocket 鉴权的接口回归测试。"""

from __future__ import annotations

import os
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch


_temp_dir = tempfile.TemporaryDirectory()
# 生产默认 PostgreSQL；API 单元测试显式使用 SQLAlchemy 的临时 SQLite 方言，
# 避免测试依赖外部服务，同时覆盖同一套 Repository 行为。
_api_database_path = (Path(_temp_dir.name) / "api.sqlite3").as_posix()
os.environ["APP_DATABASE_URL"] = f"sqlite+pysqlite:///{_api_database_path}"
os.environ["APP_STORAGE_ROOT"] = str(Path(_temp_dir.name) / "storage")
os.environ["FRONTEND_ORIGINS"] = "http://localhost:5173"

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from app.api.server import app  # noqa: E402


class ApiTests(unittest.TestCase):
    """通过 FastAPI TestClient 模拟真实浏览器请求。"""
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_context.__exit__(None, None, None)
        _temp_dir.cleanup()

    def register(self, client: TestClient, prefix: str) -> dict:
        suffix = uuid.uuid4().hex[:8]
        response = client.post(
            "/api/auth/register",
            json={
                "username": f"{prefix}_{suffix}",
                "email": f"{prefix}_{suffix}@example.com",
                "password": "safe-password-123",
            },
        )
        self.assertEqual(201, response.status_code, response.text)
        return response.json()["user"]

    def test_authentication_conversation_and_file_round_trip(self) -> None:
        owner = TestClient(app)
        stranger = TestClient(app)
        self.register(owner, "owner")
        self.register(stranger, "stranger")

        # 用户只能看到自己的对话，但可以在自己的会话中恢复文件和 WebSocket。
        created = owner.post("/api/conversations", json={"title": "持久化测试"})
        self.assertEqual(201, created.status_code)
        conversation_id = created.json()["conversation"]["id"]

        listed = owner.get("/api/conversations")
        self.assertEqual(conversation_id, listed.json()["conversations"][0]["id"])
        self.assertEqual(404, stranger.get(f"/api/conversations/{conversation_id}").status_code)

        with owner.websocket_connect(f"/ws/conversations/{conversation_id}") as websocket:
            websocket.send_text("ping")
            self.assertEqual("pong", websocket.receive_json()["type"])
        with self.assertRaises(WebSocketDisconnect):
            with stranger.websocket_connect(f"/ws/conversations/{conversation_id}"):
                pass

        uploaded = owner.post(
            f"/api/conversations/{conversation_id}/files",
            files={"files": ("notes.txt", b"persistent attachment", "text/plain")},
        )
        self.assertEqual(200, uploaded.status_code, uploaded.text)
        file_list = owner.get(f"/api/conversations/{conversation_id}/files").json()["files"]
        self.assertEqual("notes.txt", file_list[0]["name"])
        downloaded = owner.get(
            f"/api/conversations/{conversation_id}/files/download",
            params={"kind": "upload", "path": "notes.txt"},
        )
        self.assertEqual(b"persistent attachment", downloaded.content)
        self.assertEqual(
            404,
            stranger.get(
                f"/api/conversations/{conversation_id}/files/download",
                params={"kind": "upload", "path": "notes.txt"},
            ).status_code,
        )

    def test_logout_revokes_server_side_session(self) -> None:
        client = TestClient(app)
        self.register(client, "logout")
        self.assertEqual(200, client.get("/api/auth/me").status_code)
        self.assertEqual(204, client.post("/api/auth/logout").status_code)
        self.assertEqual(401, client.get("/api/auth/me").status_code)

    def test_anonymous_access_is_rejected(self) -> None:
        anonymous = TestClient(app)
        self.assertEqual(401, anonymous.get("/api/conversations").status_code)
        self.assertEqual(401, anonymous.get("/api/knowledge-bases").status_code)

    def test_knowledge_base_upload_and_job_round_trip(self) -> None:
        owner = TestClient(app)
        stranger = TestClient(app)
        self.register(owner, "knowledge_owner")
        self.register(stranger, "knowledge_stranger")

        created = owner.post(
            "/api/knowledge-bases",
            json={"name": "中英文资料", "description": "Reports"},
        )
        self.assertEqual(201, created.status_code, created.text)
        knowledge_base = created.json()["knowledge_base"]
        knowledge_base_id = knowledge_base["id"]
        self.assertEqual(384, knowledge_base["embedding_dimension"])

        self.assertEqual(
            knowledge_base_id,
            owner.get("/api/knowledge-bases").json()["knowledge_bases"][0]["id"],
        )
        self.assertEqual(
            404,
            stranger.get(f"/api/knowledge-bases/{knowledge_base_id}").status_code,
        )

        # Keep this API test independent from Docker TEI and Milvus. The
        # ingestion coordinator itself has dedicated success/failure tests.
        with patch("app.api.knowledge._run_ingestion", return_value=None):
            uploaded = owner.post(
                f"/api/knowledge-bases/{knowledge_base_id}/documents",
                files={
                    "file": (
                        "bilingual.txt",
                        "供应链风险\n\nSupply chain risk".encode("utf-8"),
                        "text/plain",
                    )
                },
            )
        self.assertEqual(202, uploaded.status_code, uploaded.text)
        payload = uploaded.json()
        document_id = payload["document"]["id"]
        job_id = payload["job"]["id"]
        self.assertEqual("uploaded", payload["document"]["status"])
        self.assertEqual("queued", payload["job"]["status"])

        documents = owner.get(
            f"/api/knowledge-bases/{knowledge_base_id}/documents"
        )
        self.assertEqual(document_id, documents.json()["documents"][0]["id"])
        self.assertEqual(
            job_id,
            owner.get(f"/api/knowledge-ingestion-jobs/{job_id}").json()["job"]["id"],
        )
        self.assertEqual(
            404,
            stranger.get(f"/api/knowledge-ingestion-jobs/{job_id}").status_code,
        )

        duplicate = owner.post(
            f"/api/knowledge-bases/{knowledge_base_id}/documents",
            files={
                "file": (
                    "renamed.txt",
                    "供应链风险\n\nSupply chain risk".encode("utf-8"),
                    "text/plain",
                )
            },
        )
        self.assertEqual(409, duplicate.status_code, duplicate.text)


if __name__ == "__main__":
    unittest.main()
