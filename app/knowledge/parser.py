from __future__ import annotations

import json
import os
import re
import subprocess
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from typing import Literal

import docx
import pypdf
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.knowledge.schemas import (
    BlockType,
    ParsedBlock,
    ParsedDocument,
)


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".md",
    ".markdown",
    ".txt",
}


class DocumentParseError(RuntimeError):
    """文档解析失败。"""


class UnsupportedDocumentError(ValueError):
    """不支持当前文件格式。"""


class EmptyDocumentError(ValueError):
    """文档中没有可提取的有效文本。"""


def _normalize_text(text: str) -> str:
    """
    执行最基础的文本规范化。

    不在这里进行复杂清洗，以免破坏表格、公式和段落结构。
    """
    text = unicodedata.normalize(
        "NFC",
        text,
    )
    #换行统一
    text = text.replace(
        "\r\n",
        "\n",
    ).replace(
        "\r",
        "\n",
    )
    #删除行尾空格
    lines = [
        line.rstrip()
        for line in text.split("\n")
    ]

    text = "\n".join(lines)
    #压缩多余空行
    # 连续三个以上换行压缩成两个。
    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text,
    )

    return text.strip()


def _append_block(
    blocks: list[ParsedBlock],
    text: str,
    block_type: BlockType,
    page_number: int | None = None,
    heading_path: tuple[str, ...] = (),
) -> None:
    """
    清理文本并追加一个非空内容块。
    """
    clean_text = _normalize_text(text)

    if not clean_text:
        return

    blocks.append(
        ParsedBlock(
            index=len(blocks),
            text=clean_text,
            block_type=block_type,
            page_number=page_number,
            heading_path=heading_path,
        )
    )


def _read_text_file(path: Path) -> str:
    """
    尝试使用常见中文和英文文本编码读取文件。
    """
    encodings = [
        "utf-8-sig",
        "utf-8",
        "gb18030",
    ]

    errors: list[str] = []

    for encoding in encodings:
        try:
            return path.read_text(
                encoding=encoding
            )

        except UnicodeDecodeError as exc:
            errors.append(
                f"{encoding}: {exc}"
            )

    raise DocumentParseError(
        "无法识别文本文件编码："
        + "; ".join(errors)
    )


def _parse_pdf(
    path: Path,
) -> tuple[
    list[ParsedBlock],
    dict[str, object],
]:
    """
    按页解析 PDF。

    pypdf 只能提取具有文本层的 PDF。
    扫描图片型 PDF 需要后续接入 OCR。
    """
    reader = pypdf.PdfReader(
        str(path)
    )

    if reader.is_encrypted:
        try:
            result = reader.decrypt("")

            if result == 0:
                raise DocumentParseError(
                    "PDF 已加密，无法使用空密码解密"
                )

        except Exception as exc:
            raise DocumentParseError(
                "PDF 已加密，无法读取"
            ) from exc

    blocks: list[ParsedBlock] = []

    for page_index, page in enumerate(
        reader.pages
    ):
        page_number = page_index + 1

        try:
            text = page.extract_text() or ""

        except Exception as exc:
            raise DocumentParseError(
                f"PDF 第 {page_number} 页解析失败"
            ) from exc

        # Malformed PDF text layers can emit NULs and lone UTF-16 surrogates.
        # PostgreSQL rejects NULs, and the embedding API needs valid Unicode.
        text = re.sub(r"[\ud800-\udfff]", "\ufffd", text.replace("\x00", ""))
        _append_block(
            blocks=blocks,
            text=text,
            block_type="paragraph",
            page_number=page_number,
        )

    if not blocks:
        raise EmptyDocumentError(
            "PDF 没有提取到文本，"
            "它可能是扫描版或纯图片 PDF"
        )

    return blocks, {
        "page_count": len(reader.pages),
        "parser": "pypdf",
    }


def _heading_level(
    paragraph: Paragraph,
) -> int | None:
    """
    从 Word 段落样式中识别标题级别。
    """
    style = paragraph.style

    if style is None:
        return None

    style_name = (
        style.name or ""
    ).strip()

    if style_name.lower() == "title":
        return 1

    match = re.match(
        r"^(?:Heading|标题)\s*(\d+)$",
        style_name,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return max(
        1,
        min(
            int(match.group(1)),
            9,
        ),
    )


def _table_to_markdown(
    table: Table,
) -> str:
    """
    把 Word 表格转换成 Markdown 表格文本。
    """
    rows: list[list[str]] = []

    for row in table.rows:
        values: list[str] = []

        for cell in row.cells:
            value = _normalize_text(
                cell.text
            )

            value = value.replace(
                "|",
                r"\|",
            ).replace(
                "\n",
                "<br>",
            )

            values.append(value)

        if any(values):
            rows.append(values)

    if not rows:
        return ""

    column_count = max(
        len(row)
        for row in rows
    )

    normalized_rows = [
        row + [""] * (
            column_count - len(row)
        )
        for row in rows
    ]

    header = normalized_rows[0]

    lines = [
        "| "
        + " | ".join(header)
        + " |",
        "| "
        + " | ".join(
            ["---"] * column_count
        )
        + " |",
    ]

    for row in normalized_rows[1:]:
        lines.append(
            "| "
            + " | ".join(row)
            + " |"
        )

    return "\n".join(lines)


def _parse_docx(
    path: Path,
) -> tuple[
    list[ParsedBlock],
    dict[str, object],
]:
    """
    按原始顺序解析 Word 标题、段落和表格。

    Word 文件无法可靠获取实际页码，因此 page_number 为 None。
    """
    document = docx.Document(
        str(path)
    )

    blocks: list[ParsedBlock] = []
    heading_path: list[str] = []

    paragraph_count = 0
    table_count = 0

    for item in document.iter_inner_content(): #核心在这按照顺序读取内容
        if isinstance(item, Paragraph):
            text = _normalize_text(
                item.text
            )

            if not text:
                continue

            level = _heading_level(item)

            if level is not None:
                # 例如出现二级标题时，保留一级标题，
                # 然后替换当前及更深层级。
                heading_path = (
                    heading_path[:level - 1]
                    + [text]
                )

                _append_block(
                    blocks=blocks,
                    text=text,
                    block_type="heading",
                    heading_path=tuple(
                        heading_path
                    ),
                )

            else:
                paragraph_count += 1

                _append_block(
                    blocks=blocks,
                    text=text,
                    block_type="paragraph",
                    heading_path=tuple(
                        heading_path
                    ),
                )

        elif isinstance(item, Table):
            table_text = _table_to_markdown(
                item
            )

            if table_text:
                table_count += 1

                _append_block(
                    blocks=blocks,
                    text=table_text,
                    block_type="table",
                    heading_path=tuple(
                        heading_path
                    ),
                )

    if not blocks:
        raise EmptyDocumentError(
            "Word 文档没有提取到有效文本"
        )

    return blocks, {
        "paragraph_count": paragraph_count,
        "table_count": table_count,
        "parser": "python-docx",
    }


def _update_heading_path(
    current_path: list[str],
    level: int,
    title: str,
) -> list[str]:
    """
    根据 Markdown 标题级别更新标题路径。
    """
    return (
        current_path[:level - 1]
        + [title]
    )


def _looks_like_markdown_table(
    lines: list[str],
) -> bool:
    """
    粗略判断一组 Markdown 行是否是表格。
    """
    if len(lines) < 2:
        return False

    first = lines[0].strip()
    second = lines[1].strip()

    return (
        "|" in first
        and bool(
            re.match(
                r"^\s*\|?"
                r"\s*:?-{3,}:?"
                r"(?:\s*\|\s*:?-{3,}:?)+"
                r"\s*\|?\s*$",
                second,
            )
        )
    )


def _parse_markdown(
    path: Path,
) -> tuple[
    list[ParsedBlock],
    dict[str, object],
]:
    """
    解析 Markdown 标题和内容段落。
    """
    content = _read_text_file(path)

    blocks: list[ParsedBlock] = []
    heading_path: list[str] = []
    paragraph_lines: list[str] = []
    in_code_fence = False

    def flush_paragraph() -> None:
        nonlocal paragraph_lines

        if not paragraph_lines:
            return

        block_type: BlockType = (
            "table"
            if _looks_like_markdown_table(
                paragraph_lines
            )
            else "paragraph"
        )

        _append_block(
            blocks=blocks,
            text="\n".join(
                paragraph_lines
            ),
            block_type=block_type,
            heading_path=tuple(
                heading_path
            ),
        )

        paragraph_lines = []

    for line in content.splitlines():
        stripped = line.strip()

        if stripped.startswith(
            ("```", "~~~")
        ):
            in_code_fence = not in_code_fence
            paragraph_lines.append(line)
            continue

        if not in_code_fence:
            heading_match = re.match(
                r"^(#{1,6})\s+(.+?)\s*$",
                line,
            )

            if heading_match:
                flush_paragraph()

                level = len(
                    heading_match.group(1)
                )

                title = _normalize_text(
                    heading_match.group(2)
                )

                heading_path = (
                    _update_heading_path(
                        heading_path,
                        level,
                        title,
                    )
                )

                _append_block(
                    blocks=blocks,
                    text=title,
                    block_type="heading",
                    heading_path=tuple(
                        heading_path
                    ),
                )

                continue

            if not stripped:
                flush_paragraph()
                continue

        paragraph_lines.append(line)

    flush_paragraph()

    if not blocks:
        raise EmptyDocumentError(
            "Markdown 文档没有有效内容"
        )

    return blocks, {
        "parser": "markdown",
    }


def _parse_txt(
    path: Path,
) -> tuple[
    list[ParsedBlock],
    dict[str, object],
]:
    """
    按空行把 TXT 拆分成段落。
    """
    content = _normalize_text(
        _read_text_file(path)
    )

    if not content:
        raise EmptyDocumentError(
            "TXT 文档为空"
        )

    paragraphs = re.split(
        r"\n\s*\n",
        content,
    )

    blocks: list[ParsedBlock] = []

    for paragraph in paragraphs:
        _append_block(
            blocks=blocks,
            text=paragraph,
            block_type="paragraph",
        )

    if not blocks:
        raise EmptyDocumentError(
            "TXT 文档没有有效内容"
        )

    return blocks, {
        "parser": "plain-text",
    }


ParserMode = Literal["native", "mineru"]
_mineru_slot = BoundedSemaphore(1)


def _run_mineru(path: Path, tier: str) -> dict:
    root = Path(__file__).resolve().parents[2]
    executable = root / "runtime" / "mineru" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = Path(os.getenv("MINERU_PYTHON") or executable).expanduser()
    if not python.is_file():
        raise DocumentParseError("未安装本地 MinerU，请按 README 安装或选择默认解析。")
    timeout = int(os.getenv("MINERU_TIMEOUT_SECONDS", "600"))
    if timeout < 1:
        raise DocumentParseError("MINERU_TIMEOUT_SECONDS 必须为正整数")

    # Bound model memory per API process. Keep SDK logs and temporary files out of the index.
    with _mineru_slot, TemporaryDirectory(prefix="mineru-") as workdir:
        output = Path(workdir) / "result.json"
        try:
            subprocess.run(
                [str(python), "-I", "-X", "utf8", str(Path(__file__).with_name("mineru_worker.py")),
                 str(path), str(output), tier],
                check=True, timeout=timeout, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            )
            return json.loads(output.read_text(encoding="utf-8"))
        except subprocess.TimeoutExpired as exc:
            raise DocumentParseError("MinerU 解析超时，请检查模型下载或调整超时时间。") from exc
        except (subprocess.CalledProcessError, OSError, ValueError) as exc:
            raise DocumentParseError("MinerU 解析失败，请检查文档、模型及后端日志。") from exc


def _parse_mineru(path: Path) -> tuple[list[ParsedBlock], dict[str, object]]:
    pdf = path.suffix.lower() == ".pdf"
    tier = os.getenv("MINERU_PDF_TIER", "flash") if pdf else "flash"
    if tier not in {"flash", "basic", "standard", "advanced"}:
        raise DocumentParseError("不支持的 MINERU_PDF_TIER")
    result = _run_mineru(path, tier)
    blocks: list[ParsedBlock] = []
    headings: list[str] = []
    for item in result["items"]:
        kind = item["type"]
        # Sparse pages may consist entirely of text classified as a header.
        if kind == "page_number":
            continue
        page = item["page_idx"] + 1 if pdf else None
        block_type: BlockType = "paragraph"
        if kind in {"image", "chart", "table", "code"}:
            body = item.get(f"{kind}_body") or item.get("content", "")
            parts = [*item.get(f"{kind}_caption", []), body, *item.get(f"{kind}_footnote", [])]
            text = "\n".join(part for part in parts if part)
            if kind == "table":
                block_type = "table"
        elif kind in {"list", "index"}:
            text = "\n".join(item.get("list_items", []))
        else:
            text = item.get("text", "")
        text = _normalize_text(re.sub(r"[\ud800-\udfff]", "\ufffd", text.replace("\x00", "")))
        if not text:
            continue
        if kind == "text" and item.get("text_level"):
            headings = _update_heading_path(headings, item["text_level"], text)
            block_type = "heading"
        blocks.append(ParsedBlock(len(blocks), text, block_type, page, tuple(headings)))
    if not blocks:
        raise EmptyDocumentError("MinerU 未提取到可检索文本，请检查原文或更换 PDF 解析档位。")
    metadata: dict[str, object] = {"parser": "mineru", "mineru_tier": tier}
    if pdf:
        metadata["page_count"] = result["pages"]
    return blocks, metadata


def parse_document(
    file_path: str | Path,
    *,
    parser: ParserMode = "native",
) -> ParsedDocument:
    """
    文档解析统一入口。
    """
    path = Path(file_path).resolve()

    if not path.exists():
        raise FileNotFoundError(
            f"文件不存在：{path}"
        )

    if not path.is_file():
        raise ValueError(
            f"目标不是文件：{path}"
        )

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"不支持的文档格式：{extension}"
        )

    try:
        if parser == "mineru" and extension in {".pdf", ".docx"}:
            blocks, metadata = _parse_mineru(path)

        elif extension == ".pdf":
            blocks, metadata = _parse_pdf(path)

        elif extension == ".docx":
            blocks, metadata = _parse_docx(path)

        elif extension in {
            ".md",
            ".markdown",
        }:
            blocks, metadata = _parse_markdown(
                path
            )

        elif extension == ".txt":
            blocks, metadata = _parse_txt(path)

        else:
            raise UnsupportedDocumentError(
                f"不支持的文档格式：{extension}"
            )

    except (
        EmptyDocumentError,
        UnsupportedDocumentError,
        DocumentParseError,
    ):
        raise

    except Exception as exc:
        raise DocumentParseError(
            f"解析文档失败：{path.name}：{exc}"
        ) from exc

    return ParsedDocument(
        source_path=path,
        filename=path.name,
        extension=extension,
        blocks=blocks,
        metadata=metadata,
    )
