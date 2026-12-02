"""Tests for Poppler page splitting and zip extraction hardening."""
from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from utils.pdf_pages import extract_pages_text
from utils.poppler import _safe_extract_zip


class ExtractPagesTextTests(unittest.TestCase):
    def test_preserves_blank_scanned_pages_without_per_page_fallback(self):
        raw_output = b"Pagina 1 nativa\f\fPagina 3 nativa\f"
        with (
            patch("utils.pdf_pages.poppler_available", return_value=True),
            patch("utils.pdf_pages.poppler_tool", return_value="pdftotext"),
            patch("utils.pdf_pages.get_page_count", return_value=3),
            patch("utils.pdf_pages.subprocess.check_output", return_value=raw_output),
            patch("utils.pdf_pages._extract_single_page_text") as single_call,
        ):
            pages = extract_pages_text("doc.pdf")

        self.assertEqual(pages, ["Pagina 1 nativa", "", "Pagina 3 nativa"])
        single_call.assert_not_called()

    def test_exact_formfeed_count_without_trailing_feed(self):
        raw_output = b"Pagina 1\f\fPagina 3"
        with (
            patch("utils.pdf_pages.poppler_available", return_value=True),
            patch("utils.pdf_pages.poppler_tool", return_value="pdftotext"),
            patch("utils.pdf_pages.get_page_count", return_value=3),
            patch("utils.pdf_pages.subprocess.check_output", return_value=raw_output),
            patch("utils.pdf_pages._extract_single_page_text") as single_call,
        ):
            pages = extract_pages_text("doc.pdf")

        self.assertEqual(pages, ["Pagina 1", "", "Pagina 3"])
        single_call.assert_not_called()

    def test_single_page_without_formfeed_skips_second_invocation(self):
        with (
            patch("utils.pdf_pages.poppler_available", return_value=True),
            patch("utils.pdf_pages.poppler_tool", return_value="pdftotext"),
            patch("utils.pdf_pages.get_page_count", return_value=1),
            patch("utils.pdf_pages.subprocess.check_output", return_value=b"Texto unico"),
            patch("utils.pdf_pages._extract_single_page_text") as single_call,
        ):
            pages = extract_pages_text("single.pdf")

        self.assertEqual(pages, ["Texto unico"])
        single_call.assert_not_called()


class SafeZipExtractTests(unittest.TestCase):
    def test_blocks_path_traversal(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../../evil.txt", "boom")
        buf.seek(0)
        with tempfile.TemporaryDirectory() as tmpdir:
            with zipfile.ZipFile(buf, "r") as zf:
                with self.assertRaises(zipfile.BadZipFile):
                    _safe_extract_zip(zf, Path(tmpdir))

    def test_allows_safe_nested_entries(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("poppler/bin/pdftotext.exe", "ok")
        buf.seek(0)
        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir)
            with zipfile.ZipFile(buf, "r") as zf:
                _safe_extract_zip(zf, dest)
            self.assertEqual(
                (dest / "poppler" / "bin" / "pdftotext.exe").read_text(encoding="utf-8"),
                "ok",
            )


if __name__ == "__main__":
    unittest.main()
