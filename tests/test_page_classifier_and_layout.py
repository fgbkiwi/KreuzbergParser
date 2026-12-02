"""Tests for page_layout, page_classifier, and pje_sumario."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core import page_layout
from core.page_classifier import (
    PageImageInfo,
    classify_page,
    extract_cnj_process_number,
    extract_page_images_to_dir,
)
from core.pje_sumario import detect_doc_kind_from_text, parse_sumario_text


class PageLayoutTests(unittest.TestCase):
    def tearDown(self):
        page_layout.clear_layout_cache()

    def test_decode_xml_text_handles_numeric_and_named_entities(self):
        raw = "<text>A&ccedil;&atilde;o&#160;n&#186; 1 &amp; 2</text>"
        self.assertEqual(page_layout._decode_xml_text(raw), "Ação nº 1 & 2")

    def test_layout_cache_evicts_lru_and_tracks_file_mtime(self):
        page_layout.clear_layout_cache()
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pdfs = []
            for i in range(10):
                p = root / f"doc_{i}.pdf"
                p.write_bytes(b"%PDF-1.4\n" + str(i).encode())
                pdfs.append(p)

            calls = 0

            def fake_check_call(cmd, **_kwargs):
                nonlocal calls
                calls += 1
                stem = Path(cmd[-1])
                stem.with_suffix(".xml").write_text(
                    '<page number="1" width="595" height="842"></page>',
                    encoding="utf-8",
                )

            with (
                patch("core.page_layout.poppler_tool", return_value="pdftohtml"),
                patch("core.page_layout.subprocess.check_call", side_effect=fake_check_call),
            ):
                for p in pdfs:
                    page_layout.load_pdf_layouts(p)
                self.assertEqual(
                    len(page_layout._layout_cache),
                    page_layout._MAX_LAYOUT_CACHE_ENTRIES,
                )
                # Cache hit on newest PDF does not invoke pdftohtml again
                before = calls
                page_layout.load_pdf_layouts(pdfs[-1])
                self.assertEqual(calls, before)
                # Mutating size invalidates cache key
                pdfs[-1].write_bytes(b"%PDF-1.4\nchanged-content-size")
                page_layout.load_pdf_layouts(pdfs[-1])
                self.assertEqual(calls, before + 1)


class PageClassifierTests(unittest.TestCase):
    def test_classify_native_hybrid_and_image_pages(self):
        native_text = (
            "Fls.: 10\n"
            + "O reclamante requer o pagamento das horas extras e adicional noturno "
            * 6
        )
        fig = PageImageInfo(
            page=1,
            num=0,
            img_type="image",
            width=800,
            height=600,
            encoding="jpeg",
        )
        scan = PageImageInfo(
            page=2,
            num=0,
            img_type="image",
            width=2480,
            height=3508,
            encoding="jpeg",
        )

        self.assertEqual(classify_page(1, native_text, []).page_class, "native")
        self.assertEqual(classify_page(1, native_text, [fig]).page_class, "hybrid")
        self.assertEqual(classify_page(2, "Fls.: 11\nPJe", [scan]).page_class, "image_page")

    def test_extract_cnj_avoids_pdfinfo_when_in_filename_and_queries_once(self):
        with patch("core.page_classifier.poppler_tool") as poppler_mock:
            cnj = extract_cnj_process_number(
                pdf_path=Path("Processo_0000123-45.2026.5.10.0009.pdf")
            )
        self.assertEqual(cnj, "0000123-45.2026.5.10.0009")
        poppler_mock.assert_not_called()

        with (
            patch("core.page_classifier.poppler_tool", return_value="pdfinfo"),
            patch(
                "core.page_classifier.subprocess.check_output",
                return_value="Title: Autos 0000999-11.2025.5.10.0001\nSubject: TRT10\n",
            ) as check_out,
        ):
            cnj2 = extract_cnj_process_number(pdf_path=Path("sem_numero.pdf"))
        self.assertEqual(cnj2, "0000999-11.2025.5.10.0001")
        check_out.assert_called_once()

    def test_extract_page_images_unlinks_skipped_logos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            logo = PageImageInfo(
                page=1, num=0, img_type="image", width=80, height=80, encoding="png"
            )
            photo = PageImageInfo(
                page=1, num=1, img_type="image", width=900, height=700, encoding="jpeg"
            )

            seen_cmds = []

            def fake_call(cmd, **_kwargs):
                seen_cmds.append(list(cmd))
                root = Path(cmd[-1])
                Path(f"{root}-000.png").write_bytes(b"x" * 3000)
                Path(f"{root}-001.jpg").write_bytes(b"y" * 5000)

            with (
                patch("core.page_classifier.poppler_tool", return_value="pdfimages"),
                patch("core.page_classifier.subprocess.check_call", side_effect=fake_call),
            ):
                kept = extract_page_images_to_dir(
                    "doc.pdf",
                    1,
                    out_dir,
                    skip_logos=True,
                    page_images=[logo, photo],
                )

            self.assertEqual([p.name for p in kept], ["page_0001-001.jpg"])
            self.assertFalse((out_dir / "page_0001-000.png").exists())
            self.assertIn("-png", seen_cmds[0])
            self.assertIn("-j", seen_cmds[0])
            self.assertNotIn("-all", seen_cmds[0])


class PjeSumarioTests(unittest.TestCase):
    def test_parses_wrapped_sumario_and_detects_kinds(self):
        sample = "\n".join(
            [
                "SUMÁRIO",
                "Id.     Data da Assinatura      Documento                       Tipo",
                "abc1234 10/02/2026 14:22        TRCT assinado                   Termo de Rescisão de Contrato de Trabalho",
                "def5678 10/02/2026 14:25        CCT 2025/2026                   Convenção Coletiva",
                "                                                                de Trabalho (CCT)",
            ]
        )
        entries = parse_sumario_text(sample)
        self.assertIn("abc1234", entries)
        self.assertIn("def5678", entries)
        self.assertTrue(entries["abc1234"].is_force_image_form())
        self.assertEqual(detect_doc_kind_from_text("EXTRATO ANALÍTICO DE FGTS"), "fgts")
        self.assertEqual(detect_doc_kind_from_text("CONVENÇÃO COLETIVA DE TRABALHO"), "cct")


if __name__ == "__main__":
    unittest.main()
