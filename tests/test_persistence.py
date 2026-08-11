"""验证 SQLAlchemy 仓储能恢复用户、会话、消息和运行状态。"""

from __future__ import annotations

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from app.core.database import Database
from app.core.security import (
    create_session_token,
    hash_password,
    hash_session_token,
    verify_password,
)


class PersistenceTests(unittest.TestCase):
    """每个测试使用独立临时数据库，验证真实持久化而非内存缓存。"""
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "test.sqlite3"
        self.database_url = f"sqlite+pysqlite:///{self.database_path.as_posix()}"
        self.db = Database(self.database_url)
        self.db.initialize()

    def tearDown(self) -> None:
        self.db.dispose()
        self.temp_dir.cleanup()

    def create_user(self, suffix: str = "one") -> dict:
        return self.db.create_user(
            f"user_{suffix}",
            f"{suffix}@example.com",
            hash_password("correct-password"),
        )

    def test_password_and_login_session_are_persistent(self) -> None:
        user = self.create_user()
        self.assertTrue(verify_password("correct-password", user["password_hash"]))
        self.assertFalse(verify_password("wrong-password", user["password_hash"]))

        raw_token = create_session_token()
        token_hash = hash_session_token(raw_token)
        self.db.create_auth_session(
            user["id"], token_hash, timedelta(days=7), "127.0.0.1", "test"
        )
        reopened = Database(self.database_url)
        authenticated = reopened.authenticate_session(token_hash)
        self.assertEqual(user["id"], authenticated["id"])

        reopened.revoke_auth_session(token_hash)
        self.assertIsNone(reopened.authenticate_session(token_hash))
        reopened.dispose()

    def test_conversations_are_isolated_by_user(self) -> None:
        first = self.create_user("first")
        second = self.create_user("second")
        conversation = self.db.create_conversation(first["id"])

        self.assertIsNotNone(self.db.get_conversation(first["id"], conversation["id"]))
        self.assertIsNone(self.db.get_conversation(second["id"], conversation["id"]))
        self.assertEqual(1, len(self.db.list_conversations(first["id"])))
        self.assertEqual([], self.db.list_conversations(second["id"]))

    def test_turns_events_and_results_survive_reopen(self) -> None:
        user = self.create_user()
        conversation = self.db.create_conversation(user["id"])
        run = self.db.create_run(user["id"], conversation["id"], "分析市场趋势")
        self.db.append_event(
            conversation["id"], run["id"], "tool_start", "开始搜索", {"tool": "search"}
        )
        self.db.complete_run(run["id"], "这是持久化后的研究结论")

        # 重新创建 Database 实例，模拟服务重启后重新连接持久化数据库。
        reopened = Database(self.database_url)
        detail = reopened.get_conversation_detail(user["id"], conversation["id"])
        self.assertIsNotNone(detail)
        turn = detail["turns"][0]
        self.assertEqual("分析市场趋势", turn["content"])
        self.assertEqual("这是持久化后的研究结论", turn["result"])
        self.assertEqual("completed", turn["status"])
        self.assertEqual("tool_start", turn["events"][0]["event"])
        self.assertEqual("分析市场趋势", detail["conversation"]["title"])
        reopened.dispose()

    def test_running_jobs_are_marked_interrupted_after_restart(self) -> None:
        user = self.create_user()
        conversation = self.db.create_conversation(user["id"])
        self.db.create_run(user["id"], conversation["id"], "long running")
        # 启动恢复逻辑会把遗留 queued/running 任务改为 interrupted。
        self.assertEqual(1, self.db.recover_interrupted_runs())
        detail = self.db.get_conversation_detail(user["id"], conversation["id"])
        self.assertEqual("interrupted", detail["turns"][0]["status"])


if __name__ == "__main__":
    unittest.main()
