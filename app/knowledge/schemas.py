from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


BlockType = Literal[
    "heading",
    "paragraph",
    "table",
]


@dataclass(slots=True)
class ParsedBlock:
    """
    文档解析后的一个内容块。

    这还不是最终用于 Embedding 的 Chunk。
    Chunk 会在 chunker.py 中由一个或多个 ParsedBlock 组成。
    """

    index: int
    text: str
    block_type: BlockType
    page_number: int | None = None
    heading_path: tuple[str, ...] = ()


@dataclass(slots=True)
class ParsedDocument:
    """
    一个文档的统一解析结果。
    """

    source_path: Path
    filename: str
    extension: str
    blocks: list[ParsedBlock]
    metadata: dict[str, object] = field(
        default_factory=dict
    )

    @property
    def character_count(self) -> int:
        return sum(
            len(block.text)
            for block in self.blocks
        )

    @property
    def block_count(self) -> int:
        return len(self.blocks)

@dataclass(slots=True)
class ChunkCandidate:
    """
    准备写入 PostgreSQL 和 Milvus 的文本切片。
    """

    index: int
    content: str
    page_start: int | None
    page_end: int | None
    heading_path: tuple[str, ...]
    source_block_indices: tuple[int, ...]
    estimated_tokens: int
    parent: ChunkCandidate | None = None

    def build_embedding_text(
        self,
        filename: str,
    ) -> str:
        """
        生成交给 EmbeddingProvider 的正文。

        passage: 前缀由 EmbeddingProvider 自动添加，
        这里不重复添加。
        """
        parts = [
            f"文档：{filename}",
        ]

        if self.heading_path:
            parts.append(
                "章节："
                + " > ".join(
                    self.heading_path
                )
            )

        if (
            self.page_start is not None
            and self.page_end is not None
        ):
            if self.page_start == self.page_end:
                parts.append(
                    f"页码：{self.page_start}"
                )
            else:
                parts.append(
                    "页码："
                    f"{self.page_start}-"
                    f"{self.page_end}"
                )

        parts.append(
            f"正文：\n{self.content}"
        )

        return "\n".join(parts)


