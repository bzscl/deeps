"""把 parser 产生的 ParsedBlock 合并、切分为可向量化的 ChunkCandidate。"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import groupby

from app.knowledge.schemas import (
    ChunkCandidate,
    ParsedBlock,
    ParsedDocument,
)


# CJK 字符逐个处理，英文单词按一个单元处理，标点和空白也保留，
# 这样 ''.join(units) 可以尽量还原原始文本。
_TEXT_UNIT_PATTERN = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]"
    r"|[A-Za-z0-9]+(?:['’._-][A-Za-z0-9]+)*"
    r"|\s+"
    r"|[^\w\s]",
    flags=re.UNICODE,
)


@dataclass(frozen=True, slots=True)
class _TextUnit:
    text: str
    block_index: int
    token_cost: int


def estimate_tokens(text: str) -> int:
    """保守估算中英文混合文本的 Token 数，不依赖模型 Tokenizer。"""
    if not text:
        return 0

    total = 0
    for match in _TEXT_UNIT_PATTERN.finditer(text):
        unit = match.group(0)
        if unit.isspace():
            # 空白会影响文本还原，但通常不单独占一个模型 Token。
            continue
        if all("\u3400" <= char <= "\ufaff" for char in unit):
            total += len(unit)
        elif unit.isalnum() and unit.isascii():
            total += max(1, math.ceil(len(unit) / 4))
        else:
            total += len(unit)
    return max(1, total) if text.strip() else 0


def _tokenize_block(block: ParsedBlock) -> list[_TextUnit]:
    """将一个 ParsedBlock 拆成保留原文顺序的估算 Token 单元。"""
    units: list[_TextUnit] = []
    for match in _TEXT_UNIT_PATTERN.finditer(block.text):
        text = match.group(0)
        cost = estimate_tokens(text)
        units.append(
            _TextUnit(
                text=text,
                block_index=block.index,
                token_cost=cost,
            )
        )
    return units


class DocumentChunker:
    """将 ParsedDocument 切成适合 Embedding 的重叠文本窗口。"""

    def __init__(
        self,
        target_tokens: int = 300,
        max_tokens: int = 420,
        overlap_tokens: int = 50,
        *,
        prefer_boundaries: bool = False,
    ) -> None:
        if target_tokens <= 0:
            raise ValueError("target_tokens 必须是正整数")
        if max_tokens < target_tokens:
            raise ValueError("max_tokens 不能小于 target_tokens")
        if overlap_tokens < 0:
            raise ValueError("overlap_tokens 不能小于 0")
        if overlap_tokens >= max_tokens:
            raise ValueError("overlap_tokens 必须小于 max_tokens")

        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.prefer_boundaries = prefer_boundaries

    @staticmethod
    def _block_map(document: ParsedDocument) -> dict[int, ParsedBlock]:
        return {block.index: block for block in document.blocks}

    def _choose_end(
        self,
        units: list[_TextUnit],
        start: int,
    ) -> int:
        """先尽量达到 target，最多不超过 max。"""
        end = start
        total = 0
        target_end = start
        boundary = start

        while end < len(units):
            next_cost = units[end].token_cost
            if total + next_cost > self.max_tokens:
                break
            total += next_cost
            end += 1
            if total <= self.target_tokens:
                target_end = end
                text = units[end - 1].text
                if (
                    self.prefer_boundaries
                    and total >= self.target_tokens * 0.75
                    and ("\n\n" in text or text in "。！？.!?；;")
                ):
                    boundary = end

        if target_end == len(units):
            return target_end
        if boundary > start:
            return boundary
        if end == start:
            # 极端情况下单个单元超过 max，至少保证向前推进。
            return start + 1
        return target_end if target_end > start else end

    def _next_start(
        self,
        units: list[_TextUnit],
        start: int,
        end: int,
    ) -> int:
        """从当前窗口尾部向前保留 overlap_tokens。"""
        if end >= len(units):
            return end
        overlap_cost = 0
        overlap_start = end

        while overlap_start > start:
            previous_cost = units[overlap_start - 1].token_cost
            if overlap_cost + previous_cost > self.overlap_tokens:
                break
            overlap_cost += previous_cost
            overlap_start -= 1

        # 防止 overlap 过大导致 start 不前进。
        return max(start + 1, overlap_start)

    def _build_candidate(
        self,
        document: ParsedDocument,
        units: list[_TextUnit],
        start: int,
        end: int,
        index: int,
    ) -> ChunkCandidate:
        selected = units[start:end]
        content = "".join(unit.text for unit in selected).strip()

        block_map = self._block_map(document)
        source_indices = tuple(
            dict.fromkeys(
                unit.block_index for unit in selected
            )
        )
        source_blocks = [
            block_map[block_index]
            for block_index in source_indices
            if block_index in block_map
        ]

        pages = [
            block.page_number
            for block in source_blocks
            if block.page_number is not None
        ]
        page_start = min(pages) if pages else None
        page_end = max(pages) if pages else None

        heading_path: tuple[str, ...] = ()
        for block in source_blocks:
            if block.heading_path:
                heading_path = block.heading_path
                break

        return ChunkCandidate(
            index=index,
            content=content,
            page_start=page_start,
            page_end=page_end,
            heading_path=heading_path,
            source_block_indices=source_indices,
            estimated_tokens=estimate_tokens(content),
        )

    def chunk_document(
        self,
        document: ParsedDocument,
    ) -> list[ChunkCandidate]:
        """将一个 ParsedDocument 转换成按顺序排列的 ChunkCandidate。"""
        if not document.blocks:
            return []

        units: list[_TextUnit] = []
        for block in document.blocks:
            if block.text.strip():
                units.extend(_tokenize_block(block))

        if not units:
            return []

        chunks: list[ChunkCandidate] = []
        start = 0

        while start < len(units):
            end = self._choose_end(units, start)
            candidate = self._build_candidate(
                document=document,
                units=units,
                start=start,
                end=end,
                index=len(chunks),
            )

            if candidate.content:
                chunks.append(candidate)

            if end >= len(units):
                break

            start = self._next_start(
                units,
                start,
                end,
            )

        return chunks


class ParentChildDocumentChunker(DocumentChunker):
    """Index short children and retain page/section-bounded parents for context."""

    def __init__(self) -> None:
        super().__init__(target_tokens=180, max_tokens=240, overlap_tokens=36, prefer_boundaries=True)
        self.parent_chunker = DocumentChunker(
            target_tokens=720, max_tokens=850, overlap_tokens=72, prefer_boundaries=True
        )

    @staticmethod
    def _windows(chunker: DocumentChunker, units: list[_TextUnit]) -> Iterator[tuple[int, int]]:
        start = 0
        while start < len(units):
            end = chunker._choose_end(units, start)
            yield start, end
            start = chunker._next_start(units, start, end)

    def chunk_document(self, document: ParsedDocument) -> list[ChunkCandidate]:
        blocks = (block for block in document.blocks if block.text.strip())
        children: list[ChunkCandidate] = []
        parent_index = 0
        for _, group in groupby(blocks, key=lambda block: (block.page_number, block.heading_path)):
            units: list[_TextUnit] = []
            for block in group:
                if units:
                    units.append(_TextUnit("\n\n", block.index, 0))
                units.extend(_tokenize_block(block))
            for start, end in self._windows(self.parent_chunker, units):
                parent = self._build_candidate(document, units, start, end, parent_index)
                if not parent.content:
                    continue
                parent_index += 1
                parent_units = units[start:end]
                for first, last in self._windows(self, parent_units):
                    child = self._build_candidate(document, parent_units, first, last, len(children))
                    if child.content:
                        children.append(replace(child, parent=parent))
        return children


def chunk_document(
    document: ParsedDocument,
    target_tokens: int = 300,
    max_tokens: int = 420,
    overlap_tokens: int = 50,
) -> list[ChunkCandidate]:
    """函数式便捷入口。"""
    return DocumentChunker(
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    ).chunk_document(document)
