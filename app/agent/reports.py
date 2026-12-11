"""生成单次投研任务的可下载报告。"""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from app.utils.word_converter import write_markdown_pdf


REPORTS_DIRECTORY = "reports"
REPORT_FILENAME = "行业投研报告"


async def save_investment_report(session_dir: Path, run_id: str, content: str) -> None:
    """在两种格式均生成后，将产物一起移入会话目录。"""
    report_dir = session_dir / REPORTS_DIRECTORY / run_id
    report_dir.parent.mkdir(parents=True, exist_ok=True)

    # 转换中的文件放在会话目录外，避免文件接口提前列出半成品。
    with TemporaryDirectory(dir=session_dir.parent) as temp_dir:
        staged_dir = Path(temp_dir)
        markdown_path = staged_dir / f"{REPORT_FILENAME}.md"
        pdf_path = staged_dir / f"{REPORT_FILENAME}.pdf"
        markdown_path.write_text(content.rstrip() + "\n", encoding="utf-8", newline="\n")
        conversion = asyncio.create_task(
            asyncio.to_thread(write_markdown_pdf, markdown_path, pdf_path)
        )
        try:
            await asyncio.shield(conversion)
        except asyncio.CancelledError:
            # 线程中的转换无法中断，等它释放文件后再清理临时目录。
            await asyncio.gather(conversion, return_exceptions=True)
            raise
        staged_dir.rename(report_dir)
