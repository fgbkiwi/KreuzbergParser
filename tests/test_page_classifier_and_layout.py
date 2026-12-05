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
    list_pdf_images,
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

    def test_blank_bitonal_scan_is_native_and_real_scan_is_not(self):
        stamp = "Fls.: 11\nPJe"
        blank = PageImageInfo(
            page=9,
            num=0,
            img_type="image",
            width=1654,
            height=2339,
            encoding="ccitt",
            bpc=1,
            compressed_bytes=296,
        )
        sparse = PageImageInfo(
            page=7,
            num=0,
            img_type="image",
            width=1654,
            height=2339,
            encoding="ccitt",
            bpc=1,
            compressed_bytes=3060,
        )
        self.assertTrue(blank.is_blank_page_image())
        self.assertFalse(sparse.is_blank_page_image())
        self.assertEqual(classify_page(9, stamp, [blank]).page_class, "native")
        self.assertEqual(classify_page(7, stamp, [sparse]).page_class, "image_page")
        self.assertEqual(classify_page(1, stamp, []).page_class, "image_page")
        native_text = (
            "O reclamante requer o pagamento das horas extras e adicional noturno "
            * 6
        )
        self.assertEqual(classify_page(1, native_text, [blank]).page_class, "native")

    def test_sparse_scan_with_matching_text_layer_skips_ocr(self):
        # Página 7 do 0021800: scan de ~3 KB com AIRR já no pdftotext.
        sparse = PageImageInfo(
            page=7,
            num=0,
            img_type="image",
            width=2497,
            height=3308,
            encoding="ccitt",
            bpc=1,
            compressed_bytes=3060,
        )
        stamp_and_airr = (
            "Fls.: 7\n"
            "1907684\n"
            "AIRR-218/2006-009-10-40.5\n\n"
            "Assinado eletronicamente por: PEDRO ALCANTARA - 10/01/2017 15:24:13\n"
            "Número do processo: 0021800-49.2006.5.10.0009\n"
        )
        result = classify_page(7, stamp_and_airr, [sparse])
        self.assertEqual(result.page_class, "native")
        self.assertTrue(sparse.is_sparse_full_page_scan())

        soup = (
            "Fls.: 8\n"
            "Fln-3^fe %%% ^^^ @@ ## ~~ <<>>\n"
            "Assinado eletronicamente por: FULANO - 10/01/2017 15:24:13\n"
        )
        self.assertEqual(classify_page(8, soup, [sparse]).page_class, "image_page")

        # Cabeçalho limpo curto não cobre um scan maior (corpo ainda na imagem).
        header_only = (
            "Fls.: 9\n"
            "PODER JUDICIÁRIO\nJUSTIÇA DO TRABALHO\n"
            "Assinado eletronicamente por: FULANO - 10/01/2017 15:24:13\n"
        )
        larger_sparse = PageImageInfo(
            page=9,
            num=0,
            img_type="image",
            width=2497,
            height=3308,
            encoding="ccitt",
            bpc=1,
            compressed_bytes=7000,
        )
        self.assertEqual(
            classify_page(9, header_only, [larger_sparse]).page_class, "image_page"
        )

        dense = PageImageInfo(
            page=10,
            num=0,
            img_type="image",
            width=2497,
            height=3308,
            encoding="ccitt",
            bpc=1,
            compressed_bytes=20_000,
        )
        self.assertEqual(
            classify_page(10, stamp_and_airr, [dense]).page_class, "image_page"
        )

    def test_text_line_slices_do_not_force_hybrid_ocr(self):
        native_text = (
            "O reclamante requer o pagamento das horas extras e adicional noturno "
            * 6
        )
        line = PageImageInfo(
            page=424,
            num=1,
            img_type="image",
            width=1653,
            height=20,
            encoding="jpeg",
        )
        photo = PageImageInfo(
            page=424,
            num=2,
            img_type="image",
            width=800,
            height=600,
            encoding="jpeg",
        )
        self.assertTrue(line.is_text_line_slice())
        self.assertEqual(classify_page(424, native_text, [line, line]).page_class, "native")
        hybrid = classify_page(424, native_text, [line, photo])
        self.assertEqual(hybrid.page_class, "hybrid")
        self.assertEqual(hybrid.content_images, [photo])
        self.assertEqual(
            classify_page(2, "Fls.: 11\nPJe", [line, line, line]).page_class,
            "image_page",
        )

    def test_list_pdf_images_records_stream_index_bpc_and_size(self):
        listing = "\n".join(
            [
                "page   num  type   width height color comp bpc  enc interp  object ID x-ppi y-ppi size ratio",
                "--------------------------------------------------------------------------------------------",
                "   2     2 image    1653  2339  rgb     3   8  jpeg   yes      123  0   205   205 94.0K 0.8%",
                "   2     3 smask    1653  2339  gray    1   8  image  no       123  0   205   205 32.7K 0.9%",
                "   2     4 image       2     2  index   1   1  image  no        85  0     2     9    2B   -",
                "   3     5 image    1654  2339  gray    1   1  ccitt  no     14369  0   205   205  296B 0.1%",
            ]
        )
        with (
            patch("core.page_classifier.poppler_tool", return_value="pdfimages"),
            patch("core.page_classifier.subprocess.check_output", return_value=listing),
        ):
            images = list_pdf_images("doc.pdf")

        self.assertEqual([img.num for img in images], [2, 4, 5])
        self.assertEqual([img.stream_index for img in images], [0, 2, 0])
        self.assertEqual(images[0].bpc, 8)
        self.assertEqual(images[0].compressed_bytes, int(94.0 * 1024))
        self.assertFalse(images[0].is_blank_page_image())
        self.assertEqual(images[2].compressed_bytes, 296)
        self.assertTrue(images[2].is_blank_page_image())
        self.assertEqual(images[2].page, 3)

    def test_extract_page_images_skips_mask_ordinals(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            watermark = PageImageInfo(
                page=3,
                num=150,
                img_type="image",
                width=1653,
                height=2339,
                encoding="jpeg",
                stream_index=0,
            )
            glyph = PageImageInfo(
                page=3,
                num=152,
                img_type="image",
                width=2,
                height=2,
                encoding="image",
                stream_index=2,
            )

            def fake_call(cmd, **_kwargs):
                root = Path(cmd[-1])
                Path(f"{root}-000.jpg").write_bytes(b"w" * 8000)
                Path(f"{root}-001.png").write_bytes(b"m" * 5000)
                Path(f"{root}-002.png").write_bytes(b"g" * 4000)

            with (
                patch("core.page_classifier.poppler_tool", return_value="pdfimages"),
                patch("core.page_classifier.subprocess.check_call", side_effect=fake_call),
            ):
                kept = extract_page_images_to_dir(
                    "doc.pdf",
                    3,
                    out_dir,
                    skip_logos=True,
                    page_images=[watermark, glyph],
                )

            self.assertEqual([p.name for p in kept], ["page_0003-000.jpg"])
            self.assertFalse((out_dir / "page_0003-001.png").exists())
            self.assertFalse((out_dir / "page_0003-002.png").exists())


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
