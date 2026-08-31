from pathlib import Path
from tempfile import TemporaryDirectory

from app.knowledge.parser import (
    parse_document,
)


TEST_FILES = [
    Path(
        "examples/test_docs/sub_dir/测试文件.pdf"
    ),
    Path(
        "examples/test_docs/sub_dir/测试文件.docx"
    ),
    Path(
        "examples/test_docs/sub_dir/测试文件.md"
    ),
]


def print_document(
    file_path: Path,
) -> None:
    document = parse_document(
        file_path
    )

    print()
    print("=" * 70)
    print("文件:", document.filename)
    print("格式:", document.extension)
    print("块数:", document.block_count)
    print("字符数:", document.character_count)
    print("元数据:", document.metadata)

    for block in document.blocks[:5]:
        print("-" * 40)
        print(
            "Block:",
            block.index,
            "类型:",
            block.block_type,
            "页码:",
            block.page_number,
            "标题:",
            block.heading_path,
        )

        print(
            block.text[:300]
        )

    if not document.blocks:
        raise RuntimeError(
            f"文档没有解析出内容：{file_path}"
        )


def main() -> None:
    for file_path in TEST_FILES:
        if not file_path.exists():
            print(
                "跳过不存在的文件:",
                file_path,
            )
            continue

        print_document(file_path)

    with TemporaryDirectory() as temp_dir:
        txt_path = (
            Path(temp_dir)
            / "中英文测试.txt"
        )

        txt_path.write_text(
            "第一段中文内容。\n\n"
            "The second paragraph is English.\n\n"
            "第三段包含中文和 English。",
            encoding="utf-8",
        )

        print_document(txt_path)

    print()
    print(
        "Document parser test passed"
    )


if __name__ == "__main__":
    main()