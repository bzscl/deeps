"""Regression tests for text extracted from knowledge-base documents."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from app.knowledge.parser import parse_document


class KnowledgeParserTests(unittest.TestCase):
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
