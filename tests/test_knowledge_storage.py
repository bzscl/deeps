"""Tests for content-addressed knowledge document storage."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

from app.knowledge.storage import (
    DocumentStorage,
    EmptyUploadError,
    FileTooLargeError,
    UnsupportedStorageFileError,
    sanitize_filename,
)


class KnowledgeStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "knowledge"
        self.storage = DocumentStorage(
            self.root,
            max_bytes=1024,
            chunk_size=4,
        )
        self.owner_id = "user-001"
        self.knowledge_base_id = "kb-001"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_stream_is_hashed_sanitized_and_stored_below_base(self) -> None:
        content = "中英文 knowledge document".encode("utf-8")
        stored = self.storage.save_stream(
            BytesIO(content),
            "../../财务 报告.PDF",
            self.owner_id,
            self.knowledge_base_id,
            mime_type="application/pdf",
        )

        expected_hash = hashlib.sha256(content).hexdigest()
        target = Path(stored.storage_path)
        self.assertEqual("财务 报告.PDF", stored.filename)
        self.assertEqual(".pdf", stored.extension)
        self.assertEqual(expected_hash, stored.file_hash)
        self.assertEqual(len(content), stored.file_size)
        self.assertEqual("application/pdf", stored.mime_type)
        self.assertEqual(content, target.read_bytes())
        self.assertTrue(target.is_relative_to(self.root.resolve()))
        self.assertEqual(
            f"{expected_hash}.pdf",
            target.name,
        )

        values = stored.repository_values()
        self.assertEqual(stored.filename, values["filename"])
        self.assertNotIn("extension", values)

    def test_same_content_reuses_file_and_leaves_no_partial_upload(self) -> None:
        first = self.storage.save_bytes(
            b"same content",
            "first.txt",
            self.owner_id,
            self.knowledge_base_id,
        )
        second = self.storage.save_bytes(
            b"same content",
            "second.txt",
            self.owner_id,
            self.knowledge_base_id,
        )

        self.assertEqual(first.storage_path, second.storage_path)
        base_dir = Path(first.storage_path).parent
        self.assertEqual([], list(base_dir.glob("*.partial")))
        self.assertEqual(1, len([path for path in base_dir.iterdir() if path.is_file()]))

    def test_invalid_size_and_extension_remove_partial_files(self) -> None:
        small_storage = DocumentStorage(
            self.root,
            max_bytes=4,
            chunk_size=2,
        )
        with self.assertRaises(FileTooLargeError):
            small_storage.save_bytes(
                b"12345",
                "too-large.txt",
                self.owner_id,
                self.knowledge_base_id,
            )
        with self.assertRaises(EmptyUploadError):
            self.storage.save_bytes(
                b"",
                "empty.txt",
                self.owner_id,
                self.knowledge_base_id,
            )
        with self.assertRaises(UnsupportedStorageFileError):
            self.storage.save_bytes(
                b"executable",
                "malware.exe",
                self.owner_id,
                self.knowledge_base_id,
            )

        partials = list(self.root.rglob("*.partial")) if self.root.exists() else []
        self.assertEqual([], partials)

    def test_delete_rejects_external_paths(self) -> None:
        stored = self.storage.save_bytes(
            b"delete me",
            "delete.txt",
            self.owner_id,
            self.knowledge_base_id,
        )
        outside = Path(self.temp_dir.name) / "outside.txt"
        outside.write_text("private", encoding="utf-8")

        with self.assertRaises(ValueError):
            self.storage.delete_document(outside)
        self.assertTrue(outside.exists())
        self.assertTrue(self.storage.delete_document(stored.storage_path))
        self.assertFalse(self.storage.delete_document(stored.storage_path))

    def test_filename_and_ids_are_validated(self) -> None:
        self.assertEqual("report.txt", sanitize_filename(r"..\folder\report.txt"))
        with self.assertRaises(ValueError):
            self.storage.save_bytes(
                b"content",
                "report.txt",
                "../outside",
                self.knowledge_base_id,
            )


if __name__ == "__main__":
    unittest.main()
