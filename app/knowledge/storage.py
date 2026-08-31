"""Safe, content-addressed storage for knowledge-base source documents."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import unicodedata
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

from dotenv import load_dotenv

from app.knowledge.parser import SUPPORTED_EXTENSIONS


load_dotenv()


_ONE_MEGABYTE = 1024 * 1024
_SAFE_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
_UNSAFE_FILENAME_PATTERN = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


class DocumentStorageError(RuntimeError):
    """Base exception for document persistence failures."""


class InvalidDocumentNameError(ValueError):
    """The client supplied an empty or unusable filename."""


class UnsupportedStorageFileError(ValueError):
    """The uploaded filename has no parser-supported extension."""


class FileTooLargeError(ValueError):
    """The streaming upload exceeded the configured byte limit."""


class EmptyUploadError(ValueError):
    """An empty source file cannot enter the ingestion pipeline."""


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """Metadata produced while streaming a source document to disk."""

    filename: str
    storage_path: str
    file_hash: str
    mime_type: str | None
    file_size: int
    extension: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def repository_values(self) -> dict[str, Any]:
        """Return arguments accepted by KnowledgeRepository.create_document."""

        return {
            "filename": self.filename,
            "storage_path": self.storage_path,
            "file_hash": self.file_hash,
            "mime_type": self.mime_type,
            "file_size": self.file_size,
        }


def _default_storage_root() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    configured_root = os.getenv("KNOWLEDGE_STORAGE_ROOT")
    if configured_root:
        return Path(configured_root).expanduser()
    application_storage = os.getenv("APP_STORAGE_ROOT")
    if application_storage:
        return Path(application_storage).expanduser() / "knowledge"
    return project_root / "data" / "knowledge"


def _default_max_bytes() -> int:
    megabytes = int(
        os.getenv(
            "KNOWLEDGE_MAX_UPLOAD_MB",
            os.getenv("MAX_UPLOAD_MB", "25"),
        )
    )
    if megabytes <= 0:
        raise ValueError("KNOWLEDGE_MAX_UPLOAD_MB 必须大于 0")
    return megabytes * _ONE_MEGABYTE


def sanitize_filename(filename: str) -> str:
    """Keep a display filename while removing paths and unsafe characters."""

    if not isinstance(filename, str):
        raise TypeError("filename 必须是字符串")

    # Replace backslashes first so path stripping behaves consistently on
    # Windows and POSIX, regardless of which path syntax the client sent.
    normalized = unicodedata.normalize("NFC", filename).replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1].strip()
    basename = _UNSAFE_FILENAME_PATTERN.sub("_", basename)
    basename = re.sub(r"\s+", " ", basename).strip(" .")

    if not basename or basename in {".", ".."}:
        raise InvalidDocumentNameError("文件名无效")

    # The database column is String(500). Preserve the extension while
    # truncating an unusually long display name.
    path = Path(basename)
    suffix = path.suffix
    if len(basename) > 500:
        stem_limit = max(1, 500 - len(suffix))
        basename = f"{path.stem[:stem_limit]}{suffix}"
    return basename


class DocumentStorage:
    """Store knowledge documents under user/base-isolated directories.

    Disk filenames are SHA-256 hashes instead of client-controlled names.  A
    partial upload is written to a temporary file in the target directory and
    becomes visible only after the stream is complete.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        max_bytes: int | None = None,
        chunk_size: int = _ONE_MEGABYTE,
    ) -> None:
        self.root = Path(root or _default_storage_root()).expanduser().resolve()
        self.max_bytes = max_bytes if max_bytes is not None else _default_max_bytes()
        self.chunk_size = chunk_size

        if self.max_bytes <= 0:
            raise ValueError("max_bytes 必须大于 0")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")

    @staticmethod
    def _safe_id(value: str, field_name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(f"{field_name} 必须是字符串")
        if not _SAFE_ID_PATTERN.fullmatch(value):
            raise ValueError(f"{field_name} 格式不正确")
        return value

    @staticmethod
    def _extension(filename: str) -> str:
        extension = Path(filename).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise UnsupportedStorageFileError(
                f"不支持的文档格式：{extension or '无扩展名'}；支持：{supported}"
            )
        return extension

    def _base_directory(
        self, owner_user_id: str, knowledge_base_id: str
    ) -> Path:
        safe_owner = self._safe_id(owner_user_id, "owner_user_id")
        safe_base = self._safe_id(knowledge_base_id, "knowledge_base_id")
        directory = (self.root / safe_owner / safe_base).resolve()
        if not directory.is_relative_to(self.root):
            raise ValueError("知识库目录越过了存储根目录")
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def resolve_stored_path(self, storage_path: str | Path) -> Path:
        """Resolve a stored path and guarantee it remains below root."""

        candidate = Path(storage_path).expanduser()
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self.root):
            raise ValueError("文档路径越过了知识库存储根目录")
        return resolved

    def save_stream(
        self,
        stream: BinaryIO,
        filename: str,
        owner_user_id: str,
        knowledge_base_id: str,
        *,
        mime_type: str | None = None,
    ) -> StoredDocument:
        """Stream one upload to disk while calculating SHA-256 and size."""

        if not hasattr(stream, "read"):
            raise TypeError("stream 必须提供 read() 方法")

        clean_filename = sanitize_filename(filename)
        extension = self._extension(clean_filename)
        directory = self._base_directory(owner_user_id, knowledge_base_id)
        temporary_path = directory / f".upload-{uuid.uuid4()}.partial"

        digest = hashlib.sha256()
        size = 0
        try:
            with temporary_path.open("xb") as destination:
                while True:
                    chunk = stream.read(self.chunk_size)
                    if not chunk:
                        break
                    if not isinstance(chunk, bytes):
                        raise TypeError("上传流的 read() 必须返回 bytes")
                    size += len(chunk)
                    if size > self.max_bytes:
                        raise FileTooLargeError(
                            "文件大小超过限制："
                            f"最大 {self.max_bytes} bytes"
                        )
                    digest.update(chunk)
                    destination.write(chunk)

            if size == 0:
                raise EmptyUploadError("不能上传空文件")

            file_hash = digest.hexdigest()
            target = directory / f"{file_hash}{extension}"
            if target.exists():
                # Identical content in one knowledge base reuses one physical
                # file. The repository's file_hash constraint handles the
                # corresponding business-level duplicate decision.
                resolved_target = target.resolve()
                if not resolved_target.is_relative_to(self.root):
                    raise DocumentStorageError(
                        "内容寻址目标越过了知识库存储根目录"
                    )
                existing_digest = hashlib.sha256()
                with target.open("rb") as existing:
                    while existing_chunk := existing.read(self.chunk_size):
                        existing_digest.update(existing_chunk)
                if existing_digest.hexdigest() == file_hash:
                    temporary_path.unlink(missing_ok=True)
                else:
                    temporary_path.replace(target)
            else:
                temporary_path.replace(target)

            guessed_mime, _encoding = mimetypes.guess_type(clean_filename)
            normalized_mime = (
                mime_type.strip()[:120] or None
                if mime_type
                else guessed_mime
            )
            return StoredDocument(
                filename=clean_filename,
                storage_path=str(target.resolve()),
                file_hash=file_hash,
                mime_type=normalized_mime,
                file_size=size,
                extension=extension,
            )

        except (OSError, TypeError) as exc:
            temporary_path.unlink(missing_ok=True)
            if isinstance(exc, TypeError):
                raise
            raise DocumentStorageError(f"保存文档失败：{exc}") from exc
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    def save_bytes(
        self,
        content: bytes,
        filename: str,
        owner_user_id: str,
        knowledge_base_id: str,
        *,
        mime_type: str | None = None,
    ) -> StoredDocument:
        """Convenience wrapper used by tests and small non-streaming callers."""

        if not isinstance(content, bytes):
            raise TypeError("content 必须是 bytes")

        from io import BytesIO

        return self.save_stream(
            BytesIO(content),
            filename,
            owner_user_id,
            knowledge_base_id,
            mime_type=mime_type,
        )

    def save_file(
        self,
        source_path: str | Path,
        owner_user_id: str,
        knowledge_base_id: str,
        *,
        filename: str | None = None,
        mime_type: str | None = None,
    ) -> StoredDocument:
        """Copy an existing local file into managed knowledge storage."""

        source = Path(source_path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"源文档不存在：{source}")
        with source.open("rb") as stream:
            return self.save_stream(
                stream,
                filename or source.name,
                owner_user_id,
                knowledge_base_id,
                mime_type=mime_type,
            )

    def delete_document(self, storage_path: str | Path) -> bool:
        """Delete one managed source file and reject paths outside root."""

        target = self.resolve_stored_path(storage_path)
        if not target.exists():
            return False
        if not target.is_file():
            raise ValueError("待删除路径不是文件")
        target.unlink()
        return True


# Lazy module-level instance: creating it only creates the managed root.
document_storage = DocumentStorage()


__all__ = [
    "DocumentStorage",
    "DocumentStorageError",
    "EmptyUploadError",
    "FileTooLargeError",
    "InvalidDocumentNameError",
    "StoredDocument",
    "UnsupportedStorageFileError",
    "document_storage",
    "sanitize_filename",
]
