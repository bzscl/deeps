"""验证上传和 Agent 文件路径不会逃逸当前对话目录。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from app.utils.path_utils import resolve_path


class PathSecurityTests(unittest.TestCase):
    """路径解析测试只使用临时目录，不接触真实上传产物。"""
    def test_parent_traversal_stays_in_conversation_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            session = Path(temp_dir) / "conversation"
            session.mkdir()
            # ../ 不能把目标带出 conversation 目录。
            resolved = Path(resolve_path("../private.txt", str(session))).resolve()
            self.assertEqual(session / "private.txt", resolved)

    def test_external_absolute_path_is_rebased_to_conversation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            session = Path(temp_dir) / "conversation"
            session.mkdir()
            external = Path(temp_dir).parent / "outside.txt"
            # 外部绝对路径也会被重新锚定到当前会话，避免跨用户读写文件。
            resolved = Path(resolve_path(str(external), str(session))).resolve()
            self.assertEqual(session / "outside.txt", resolved)


if __name__ == "__main__":
    unittest.main()
