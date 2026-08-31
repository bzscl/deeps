from pathlib import Path

from app.knowledge.chunker import (
    DocumentChunker,
    estimate_tokens,
)
from app.knowledge.parser import parse_document
from app.knowledge.schemas import ParsedBlock, ParsedDocument


def main() -> None:
    source = Path("examples/test_docs/sub_dir/测试文件.md")

    if source.exists():
        document = parse_document(source)
    else:
        long_text = (
            "企业需要持续评估市场变化、供应链中断、原材料价格和内部控制风险。"
            "The company should continuously evaluate market changes, supply chain "
            "disruptions, raw material costs, and internal control risks. "
        ) * 80
        document = ParsedDocument(
            source_path=Path("demo.md"),
            filename="demo.md",
            extension=".md",
            blocks=[
                ParsedBlock(
                    index=0,
                    text="第三章 风险分析",
                    block_type="heading",
                    page_number=3,
                    heading_path=("第三章 风险分析",),
                ),
                ParsedBlock(
                    index=1,
                    text=long_text,
                    block_type="paragraph",
                    page_number=3,
                    heading_path=("第三章 风险分析",),
                ),
            ],
        )

    chunker = DocumentChunker(
        target_tokens=60,
        max_tokens=80,
        overlap_tokens=10,
    )
    chunks = chunker.chunk_document(document)

    if not chunks:
        raise RuntimeError("没有生成 Chunk")

    for chunk in chunks:
        print("-" * 60)
        print("index:", chunk.index)
        print("tokens:", chunk.estimated_tokens)
        print("pages:", chunk.page_start, chunk.page_end)
        print("heading:", chunk.heading_path)
        print("blocks:", chunk.source_block_indices)
        print("content:", chunk.content[:180])
        print("embedding text:", chunk.build_embedding_text(document.filename)[:240])

        if chunk.estimated_tokens > 80:
            raise RuntimeError("Chunk 超过 max_tokens")
        if not chunk.content.strip():
            raise RuntimeError("Chunk 内容为空")

    indices = [chunk.index for chunk in chunks]
    if indices != list(range(len(chunks))):
        raise RuntimeError(f"Chunk index 不连续：{indices}")

    print("estimated tokens:", estimate_tokens(document.blocks[0].text))
    print("Document chunker test passed")


if __name__ == "__main__":
    main()
