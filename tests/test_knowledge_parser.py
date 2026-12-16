"""Regression tests for text extracted from knowledge-base documents."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document
from reportlab.pdfgen.canvas import Canvas

from app.knowledge.chunker import ParentChildDocumentChunker
from app.knowledge.parser import DocumentParseError, EmptyDocumentError, parse_document


class KnowledgeParserTests(unittest.TestCase):
    def test_mineru_keeps_source_locations_and_visual_text(self):
        items = [
            {"page_idx": 0, "type": "text", "text_level": 1, "text": "市场分析"},
            {"page_idx": 0, "type": "image", "image_caption": ["图 1"], "content": "销售额",
             "image_footnote": ["单位：万元"]},
            {"page_idx": 1, "type": "table", "table_caption": ["表 2"], "table_body": "| 华东 | 120 |"},
            {"page_idx": 1, "type": "chart", "chart_caption": ["图 3"], "content": "同比增长"},
            {"page_idx": 1, "type": "equation", "text": "x = 2"},
            {"page_idx": 1, "type": "image", "img_path": "images/empty.jpg"},
        ]
        with tempfile.TemporaryDirectory() as directory, patch(
            "app.knowledge.parser._run_mineru", return_value={"items": items, "pages": 2}
        ):
            path = Path(directory) / "research.pdf"
            path.touch()
            document = parse_document(path, parser="mineru")
        self.assertEqual("mineru", document.metadata["parser"])
        self.assertEqual("table", document.blocks[2].block_type)
        self.assertEqual(5, document.block_count)
        first, second = ParentChildDocumentChunker().chunk_document(document)
        self.assertEqual((1, 2), (first.page_start, second.page_start))
        self.assertEqual(("市场分析",), second.heading_path)
        self.assertIn("销售额", first.content)
        self.assertIn("单位：万元", first.content)
        for term in ("华东", "120", "同比增长", "x = 2"):
            self.assertIn(term, second.content)
        self.assertNotIn("empty.jpg", second.content)

    def test_mineru_errors_do_not_silently_replace_the_index_with_empty_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "study.pdf"
            path.touch()
            with patch.dict(os.environ, MINERU_PYTHON=str(path.with_suffix(".missing"))):
                with self.assertRaisesRegex(DocumentParseError, "未安装"):
                    parse_document(path, parser="mineru")
            with patch("app.knowledge.parser._run_mineru", return_value={"items": [], "pages": 1}):
                with self.assertRaises(EmptyDocumentError):
                    parse_document(path, parser="mineru")
            text = path.with_suffix(".txt")
            text.write_text("text", encoding="utf-8")
            self.assertEqual("plain-text", parse_document(text, parser="mineru").metadata["parser"])

    @unittest.skipUnless(os.getenv("TEST_MINERU") == "1", "Requires the local MinerU runtime")
    def test_real_mineru_docx_and_pdf(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, MINERU_PDF_TIER="flash"):
            word = Path(directory) / "测试.docx"
            doc = Document()
            doc.add_heading("行业分析", 1)
            table = doc.add_table(2, 2)
            for row, values in zip(table.rows, [("地区", "规模"), ("华东", "867亿元")]):
                for cell, value in zip(row.cells, values):
                    cell.text = value
            doc.save(word)
            parsed = parse_document(word, parser="mineru")
            table_block, = [block for block in parsed.blocks if block.block_type == "table"]
            self.assertIn("| 华东 | 867亿元 |", table_block.text)
            self.assertIsNone(table_block.page_number)
            pdf = word.with_suffix(".pdf")
            canvas = Canvas(str(pdf))
            for page in (1, 2):
                canvas.drawString(70, 750, f"Research report for 202{page}. Test volume {page} million.")
                canvas.drawString(70, 718, "The annual increase was strong in the first quarter.")
                canvas.showPage()
            canvas.save()
            parsed = parse_document(pdf, parser="mineru")
            self.assertEqual(2, parsed.metadata["page_count"])
            for page in (1, 2):
                self.assertTrue(any(b.page_number == page and f"202{page}" in b.text for b in parsed.blocks))

    @unittest.skipUnless(os.getenv("TEST_MINERU_OCR") == "1", "Requires cached MinerU OCR models")
    def test_real_mineru_scanned_pdf_offline(self):
        from PIL import Image, ImageDraw, ImageFont

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, MINERU_PDF_TIER="flash", MINERU_MODEL_SOURCE="local"
        ):
            path = Path(directory) / "scan.pdf"
            image = Image.new("RGB", (1150, 1500), "white")
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default(size=42)
            lines = ["Market share by region", "East 32 percent", "West 68 percent", "Research summary 2025"]
            for i, line in enumerate(lines):
                draw.text((110, 180 + i * 120), line, fill="black", font=font)
            image.save(path, "PDF", resolution=144)
            parsed = parse_document(path, parser="mineru")
            page = " ".join(block.text for block in parsed.blocks if block.page_number == 1)
            self.assertIn("32", page)
            self.assertIn("percent", page.lower())

    def test_pdf_cleans_invalid_text_layer_characters(self):
        page = SimpleNamespace(extract_text=lambda: "方法\x00实验\nForm\ud800ula, 😀")
        reader = SimpleNamespace(is_encrypted=False, pages=[page])

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "research.pdf"
            path.touch()
            with patch("app.knowledge.parser.pypdf.PdfReader", return_value=reader):
                document = parse_document(path)

        self.assertEqual("方法实验\nForm\ufffdula, 😀", document.blocks[0].text)
        self.assertEqual(1, document.blocks[0].page_number)
