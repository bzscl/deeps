"""验证上下文超限时只压缩模型输入，完整历史和摘要都能持久化。"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.agent.context_manager import prepare_agent_messages
from app.core.database import Database
from app.core.security import hash_password


class FakeSummarizer:
    """不调用真实 DeepSeek 的假摘要模型，便于稳定测试上下文编排。"""
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, _messages):
        self.calls += 1
        return SimpleNamespace(content=f"压缩摘要第 {self.calls} 次")


class ContextManagerTests(unittest.IsolatedAsyncioTestCase):
    """使用临时数据库覆盖首次摘要、增量保存和短对话直传分支。"""
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        database_path = (Path(self.temp_dir.name) / "context.sqlite3").as_posix()
        self.database = Database(f"sqlite+pysqlite:///{database_path}")
        self.database.initialize()
        user = self.database.create_user(
            "context_user", "context@example.com", hash_password("password")
        )
        self.conversation = self.database.create_conversation(user["id"])

    def tearDown(self) -> None:
        self.database.dispose()
        self.temp_dir.cleanup()

    async def test_long_history_is_summarized_but_original_history_is_unchanged(self):
        # 通过较小阈值强制触发摘要，验证传模消息比原历史短。
        history = [
            {"role": role, "content": f"第 {index} 轮内容 " + "详细事实 " * 8}
            for index, role in enumerate(["user", "assistant"] * 3)
        ]
        original_history = [dict(item) for item in history]
        summarizer = FakeSummarizer()
        settings = {
            "APP_CONTEXT_MAX_TOKENS": "80",
            "APP_CONTEXT_RECENT_TOKENS": "40",
            "APP_CONTEXT_RECENT_MESSAGES": "2",
            "APP_CONTEXT_SUMMARY_CHUNK_TOKENS": "30",
        }

        with patch.dict(os.environ, settings, clear=False):
            messages = await prepare_agent_messages(
                "当前问题",
                "\n路径说明",
                self.conversation["id"],
                history,
                summarizer,
                self.database,
            )

        self.assertGreater(summarizer.calls, 0)
        self.assertEqual(original_history, history)
        self.assertEqual("system", messages[0]["role"])
        self.assertIn("压缩摘要", messages[0]["content"])
        self.assertEqual("当前问题\n路径说明", messages[-1]["content"])
        self.assertLess(len(messages), len(history) + 1)

        persisted = self.database.get_conversation_summary(self.conversation["id"])
        self.assertIsNotNone(persisted)
        self.assertEqual(len(history) - 2, persisted["summarized_message_count"])
        # 重开数据库后仍能读取摘要，说明摘要不是进程内缓存。
        reopened = Database(self.database.database_url)
        self.assertEqual(
            persisted["summary"],
            reopened.get_conversation_summary(self.conversation["id"])["summary"],
        )
        reopened.dispose()

    async def test_short_history_is_sent_without_summary(self):
        # 短对话无需额外模型调用，直接把全部历史和当前问题传给 Agent。
        history = [
            {"role": "user", "content": "短问题"},
            {"role": "assistant", "content": "短回答"},
        ]
        summarizer = FakeSummarizer()
        with patch.dict(os.environ, {"APP_CONTEXT_MAX_TOKENS": "1000"}, clear=False):
            messages = await prepare_agent_messages(
                "新问题",
                "",
                self.conversation["id"],
                history,
                summarizer,
                self.database,
            )

        self.assertEqual(history + [{"role": "user", "content": "新问题"}], messages)
        self.assertEqual(0, summarizer.calls)
        self.assertIsNone(self.database.get_conversation_summary(self.conversation["id"]))


if __name__ == "__main__":
    unittest.main()
