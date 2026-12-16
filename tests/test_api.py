"""认证、对话恢复、文件权限和 WebSocket 鉴权的接口回归测试。"""

from __future__ import annotations

import os
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


_temp_dir = tempfile.TemporaryDirectory()
# 生产默认 PostgreSQL；API 单元测试显式使用 SQLAlchemy 的临时 SQLite 方言，
# 避免测试依赖外部服务，同时覆盖同一套 Repository 行为。
_api_database_path = (Path(_temp_dir.name) / "api.sqlite3").as_posix()
os.environ["APP_DATABASE_URL"] = f"sqlite+pysqlite:///{_api_database_path}"
os.environ["APP_STORAGE_ROOT"] = str(Path(_temp_dir.name) / "storage")
os.environ["FRONTEND_ORIGINS"] = "http://localhost:5173"

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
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

    def test_investment_report_exports_both_formats_for_its_run(self) -> None:
        self.register(self.client, "report")
        created = self.client.post("/api/conversations", json={})
        conversation_id = created.json()["conversation"]["id"]
        url = f"/api/conversations/{conversation_id}"
        markdown = "# 工业机器人行业投研报告\n\n## 执行摘要\n\n市场规模仍待核实。"
        task_messages = []

        async def stream(state, **_kwargs):
            task_messages.append(state["messages"][-1]["content"])
            reply = AIMessage(content=[{"type": "text", "text": markdown}])
            yield {"model": {"messages": [reply]}}

        def complete_task(payload):
            started = self.client.post(f"{url}/runs", json=payload)
            self.assertEqual(202, started.status_code, started.text)
            run_id = started.json()["run_id"]
            for _ in range(100):
                detail = self.client.get(url).json()
                turn = next(turn for turn in detail["turns"] if turn["id"] == run_id)
                if not turn["is_running"]:
                    self.assertEqual("completed", turn["status"], turn["result"])
                    return run_id, turn, detail["files"]
                time.sleep(0.05)
            self.fail("后台任务未在测试时限内完成")

        with patch("app.agent.main_agent.main_agent", SimpleNamespace(astream=stream)):
            run_id, turn, files = complete_task(
                {"query": "研究工业机器人市场", "mode": "investment_report"}
            )
            _, _, followup_files = complete_task({"query": "刚才还有哪些数据待核实？"})

        self.assertIn("【行业投研报告模式】", task_messages[0])
        self.assertNotIn("【行业投研报告模式】", task_messages[1])
        self.assertEqual("研究工业机器人市场", turn["content"])
        self.assertEqual(markdown, turn["result"])
        self.assertEqual(files, followup_files)
        self.assertEqual(2, len(files))
        downloaded = {}
        for file in files:
            self.assertEqual(run_id, file["run_id"])
            response = self.client.get(
                f"{url}/files/download", params={"kind": "output", "path": file["path"]}
            )
            self.assertEqual(200, response.status_code, response.text)
            downloaded[Path(file["name"]).suffix] = response.content
        self.assertEqual(markdown + "\n", downloaded[".md"].decode("utf-8"))
        self.assertTrue(downloaded[".pdf"].startswith(b"%PDF-"))

    def test_anonymous_access_is_rejected(self) -> None:
        anonymous = TestClient(app)
        self.assertEqual(401, anonymous.get("/api/conversations").status_code)
        self.assertEqual(401, anonymous.get("/api/knowledge-bases").status_code)

    def test_mineru_choice_reaches_upload_and_rebuild_jobs(self) -> None:
        owner = TestClient(app)
        self.register(owner, "mineru")
        base = owner.post("/api/knowledge-bases", json={"name": "解析测试"}).json()["knowledge_base"]
        url = f"/api/knowledge-bases/{base['id']}/documents"
        files = {"file": ("study.pdf", b"%PDF-test", "application/pdf")}
        with patch("app.api.knowledge._run_ingestion") as run:
            self.assertEqual(422, owner.post(url + "?parser=other", files=files).status_code)
            run.assert_not_called()
            uploaded = owner.post(url + "?parser=mineru", files=files)
            self.assertEqual(202, uploaded.status_code, uploaded.text)
            self.assertEqual("mineru", run.call_args.args[-1])
            doc = uploaded.json()["document"]
            from app.api.knowledge import knowledge_repository
            knowledge_repository.update_ingestion_job(
                uploaded.json()["job"]["id"], "failed", 10, "parsing"
            )
            retry = owner.post(f"{url}/{doc['id']}/ingest?parser=mineru")
            self.assertEqual(202, retry.status_code, retry.text)
            self.assertEqual(2, run.call_count)
            self.assertEqual("mineru", run.call_args.args[-1])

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
