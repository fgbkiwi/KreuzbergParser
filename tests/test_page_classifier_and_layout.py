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
    embedded_ocr_is_corrupted,
    extract_cnj_process_number,
    extract_page_images_to_dir,
    list_pdf_images,
    mark_repeated_images,
)
from core.pje_sumario import (
    SumarioEntry,
    detect_doc_kind_from_text,
    extract_signature_ids,
    extract_stamp_document_ids,
    parse_outline_xml,
    parse_sumario_text,
    resolve_entry_for_page,
)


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

    def test_load_pdf_layouts_for_pages_fetches_only_requested_ranges(self):
        page_layout.clear_layout_cache()
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf = Path(tmpdir) / "multi.pdf"
            pdf.write_bytes(b"%PDF-1.4\nmulti")
            seen_cmds = []

            def fake_check_call(cmd, **_kwargs):
                seen_cmds.append(list(cmd))
                f_idx = int(cmd[cmd.index("-f") + 1])
                l_idx = int(cmd[cmd.index("-l") + 1])
                stem = Path(cmd[-1])
                xml_pages = "".join(
                    f'<page number="{p}" width="595" height="842"></page>'
                    for p in range(f_idx, l_idx + 1)
                )
                stem.with_suffix(".xml").write_text(xml_pages, encoding="utf-8")

            with (
                patch("core.page_layout.poppler_tool", return_value="pdftohtml"),
                patch("core.page_layout.subprocess.check_call", side_effect=fake_check_call),
            ):
                self.assertEqual(page_layout.load_pdf_layouts_for_pages(pdf, []), {})
                self.assertEqual(seen_cmds, [])

                res = page_layout.load_pdf_layouts_for_pages(pdf, [10, 12, 80])
                self.assertEqual(sorted(res.keys()), [10, 12, 80])
                self.assertEqual(len(seen_cmds), 2)
                self.assertIn("-f", seen_cmds[0])
                self.assertEqual(seen_cmds[0][seen_cmds[0].index("-f") + 1], "10")
                self.assertEqual(seen_cmds[0][seen_cmds[0].index("-l") + 1], "12")
                self.assertEqual(seen_cmds[1][seen_cmds[1].index("-f") + 1], "80")
                self.assertEqual(seen_cmds[1][seen_cmds[1].index("-l") + 1], "80")

                # Second request for cached subset does not invoke pdftohtml again
                res2 = page_layout.load_pdf_layouts_for_pages(pdf, [11, 80])
                self.assertEqual(sorted(res2.keys()), [11, 80])
                self.assertEqual(len(seen_cmds), 2)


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
        self.assertEqual(images[0].x_ppi, 205.0)
        self.assertEqual(images[0].y_ppi, 205.0)

        badge = PageImageInfo(
            page=4,
            num=6,
            img_type="image",
            width=317,
            height=234,
            encoding="image",
            x_ppi=300.0,
            y_ppi=300.0,
        )
        self.assertTrue(badge.is_logo_or_icon())
        self.assertFalse(badge.is_content_figure())

    def test_mark_repeated_images_filters_chrome_but_keeps_unique_and_scans(self):
        imgs = [
            PageImageInfo(
                page=p, num=1, img_type="image", width=317, height=234,
                encoding="image", object_id="99", compressed_bytes=4330,
            )
            for p in (1, 2, 3, 4)
        ] + [
            PageImageInfo(
                page=p, num=2, img_type="image", width=2480, height=3508,
                encoding="ccitt", bpc=1, object_id="200", compressed_bytes=45000,
            )
            for p in (1, 2, 3, 4)
        ] + [
            PageImageInfo(
                page=5, num=3, img_type="image", width=900, height=700,
                encoding="jpeg", object_id="500", compressed_bytes=85000,
            )
        ]
        marked = mark_repeated_images(imgs, min_pages=3)
        self.assertEqual(marked, 4)
        for img in imgs[:4]:
            self.assertTrue(img.is_repeated_chrome)
            self.assertFalse(img.is_content_figure())
        for img in imgs[4:8]:
            self.assertFalse(img.is_repeated_chrome)
            self.assertTrue(img.is_content_figure())
        self.assertFalse(imgs[8].is_repeated_chrome)
        self.assertTrue(imgs[8].is_content_figure())

    def test_single_office_banner_not_hijacked_by_govbr_while_stack_still_works(self):
        native_text = (
            "Fls.: 10\n"
            + "O reclamante requer o pagamento das horas extras e adicional noturno "
            * 6
        )
        banner = PageImageInfo(
            page=1,
            num=0,
            img_type="image",
            width=679,
            height=87,
            encoding="image",
            x=20.0,
            y=15.0,
            display_width=320.0,
            display_height=40.0,
            page_width=595.0,
            page_height=842.0,
        )
        res = classify_page(1, native_text, [banner])
        self.assertEqual(res.page_class, "native")
        self.assertFalse(banner.in_govbr_stack)
        self.assertTrue(banner.is_header_banner())

        strips = [
            PageImageInfo(
                page=2, num=i, img_type="image", width=700, height=120, encoding="image"
            )
            for i in range(3)
        ]
        res_gov = classify_page(2, "Fls.: 12\nPJe", strips)
        self.assertEqual(res_gov.page_class, "image_page")
        self.assertEqual(res_gov.subtype, "govbr_strip_id")

    def test_corrupted_embedded_ocr_routes_full_scan_to_image_page_and_clean_to_native(self):
        scan = PageImageInfo(
            page=81, num=0, img_type="image", width=2480, height=3508,
            encoding="ccitt", bpc=1, compressed_bytes=92467,
        )
        space_exploded = ("TRT   " + " " * 500 + "a b c 1 ") * 25
        self.assertTrue(embedded_ocr_is_corrupted(space_exploded, space_exploded))
        self.assertEqual(classify_page(81, space_exploded, [scan]).page_class, "image_page")

        soup = " ".join(["a", "b", "c", "1", "x", "ro", "c-", "G", "j", "3"] * 6) + " contrato"
        self.assertTrue(embedded_ocr_is_corrupted(soup, soup))
        self.assertEqual(classify_page(82, soup, [scan]).page_class, "image_page")

        clean_full = (
            "O reclamante trabalhou durante todo o contrato de trabalho na empresa reclamada "
            "exercendo atividades administrativas e financeiras conforme comprovam os recibos salariais "
            * 5
        )
        self.assertFalse(embedded_ocr_is_corrupted(clean_full, clean_full))
        self.assertEqual(classify_page(83, clean_full, [scan]).page_class, "native")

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

    def test_detect_doc_kind_rejects_legal_prose_mentioning_identidade(self):
        procuracao = (
            "PROCURAÇÃO bastante que faz BANCO DO BRASIL S.A. "
            "outorgando poderes ao Dr. Fulano, portador da Carteira de Identidade RG 123456."
        )
        ata = (
            "ATA DA ASSEMBLEIA GERAL EXTRAORDINÁRIA DO CONSELHO DE ADMINISTRAÇÃO. "
            "Eleito o Sr. Diretor, portador da Carteira de Identidade RG 5519215 SSP/SP."
        )
        estatuto = (
            "Artigo 59 - São documentos válidos para identificação do eleitor: "
            "a) Carteira Social; b) Carteira de Identidade ou CNH."
        )
        self.assertIsNone(detect_doc_kind_from_text(procuracao))
        self.assertIsNone(detect_doc_kind_from_text(ata))
        self.assertIsNone(detect_doc_kind_from_text(estatuto))

        real_rg = (
            "REPÚBLICA FEDERATIVA DO BRASIL\n"
            "SECRETARIA DE SEGURANÇA PÚBLICA\n"
            "CARTEIRA DE IDENTIDADE\n"
            "VÁLIDA EM TODO O TERRITÓRIO NACIONAL\n"
            "NOME: MARIA SILVA\nFILIAÇÃO: JOÃO SILVA\nNATURALIDADE: BRASÍLIA-DF\n"
            "CPF: 123.456.789-00"
        )
        self.assertEqual(detect_doc_kind_from_text(real_rg), "identidade")

    def test_extract_stamp_document_ids_all_formats_and_ocr_variants(self):
        # Carimbo atual com en-dash, prefixo ID e URL/Fls.: na mesma linha
        current = (
            "Documento assinado eletronicamente por RAFAEL DE SOUZA, "
            "em 07/03/2026, às 19:42:07 – ID. 03CF0C8. Fls.: 12 https://pje.trt10.jus.br/val"
        )
        self.assertEqual(extract_signature_ids(current), ["03cf0c8"])
        self.assertEqual(extract_stamp_document_ids(current), ["03cf0c8"])

        # Carimbos antigos (não devem entrar em extract_signature_ids)
        old_juntado = (
            "Assinado eletronicamente por: RENATA - Juntado em: 13/05/2022 12:35:48 — 4EEF425"
        )
        old_short = "Assinado eletronicamente por: MARIA - 19/07/2022 15:35:07 - a1b2c3d"
        only_juntado = "Juntado em: 19/07/2022 15:35:07 - f744e07"
        self.assertEqual(extract_signature_ids(old_juntado), [])
        self.assertEqual(extract_stamp_document_ids(old_juntado), ["4eef425"])
        self.assertEqual(extract_stamp_document_ids(old_short), ["a1b2c3d"])
        self.assertEqual(extract_stamp_document_ids(only_juntado), ["f744e07"])

        # OCR sem hífen após horário e em 2 linhas
        ocr_no_hyphen = (
            "PJe Assinado eletronicamente por: MARCO AURELIO -Juntado em: 29/05/2023 09.25,01 ddbd314"
        )
        ocr_wrapped = (
            "Documento assinado eletronicamente por GUSTAVO OLIVEIRA,\n"
            "em 14/04/2026, às 19:26:10 - 87136a1"
        )
        broken_font = (
            "Documen o ass nado e e on camen e po GUSTAVO OL VE RA GALVAO "
            "em 14 04 2026 às 19 26 10 87136a1"
        )
        footer_id = "ID. 9A8B7C6 - Pág. 2"
        self.assertEqual(extract_stamp_document_ids(ocr_no_hyphen), ["ddbd314"])
        self.assertEqual(extract_signature_ids(ocr_wrapped), ["87136a1"])
        self.assertEqual(extract_stamp_document_ids(ocr_wrapped), ["87136a1"])
        self.assertEqual(extract_stamp_document_ids(broken_font), ["87136a1"])
        self.assertEqual(extract_stamp_document_ids(footer_id), ["9a8b7c6"])

        # Proteção contra falsos positivos (CNJ, nº documento longo, 'Juntado')
        noise = (
            "Assinado eletronicamente por: NOME - Juntado em: 19/07/2022\n"
            "Número do processo: 0000271-70.2026.5.10.0009\n"
            "Número do documento: 26041419251089900000052646069"
        )
        self.assertEqual(extract_stamp_document_ids(noise), [])

    def test_sumario_nao_corta_palavras_nem_vaza_ctps_e_aceita_tabela_markdown(self):
        layout_sample = "\n".join(
            [
                "SUMÁRIO",
                "  Id.     Data da Assinatura      Documento                                                      Tipo",
                "",
                "                                                                                                 Declaração de",
                "d3750ea   07/03/2026 19:42   2. Declaração de hipossuficiência                                  Hipossuficiência",
                "",
                "                                                                                             Carteira de Trabalho e",
                "a30c61f   07/03/2026 19:42   3. CTPS aline                                                    Previdência Social",
                "                                                                                                     (CTPS)",
                "",
                "1a9f400   07/03/2026 19:42   3.1. vaga de emprego anunciada pela VERISURE - exigência         Documento Diverso",
                "                             de veículo próprio",
            ]
        )
        entries = parse_sumario_text(layout_sample)
        self.assertEqual(entries["d3750ea"].titulo, "2. Declaração de hipossuficiência")
        self.assertEqual(entries["d3750ea"].tipo, "Declaração de Hipossuficiência")
        self.assertEqual(
            entries["a30c61f"].tipo, "Carteira de Trabalho e Previdência Social (CTPS)"
        )
        self.assertEqual(entries["1a9f400"].tipo, "Documento Diverso")
        self.assertIn("de veículo próprio", entries["1a9f400"].titulo)

        md_sample = "\n".join(
            [
                "## SUMÁRIO",
                "| Id. | Data da Assinatura | Documento | Tipo |",
                "| --- | --- | --- | --- |",
                "| A1B2C3D | 10/01/2025 10:00 | Petição Inicial | Petição |",
                "| | | complementar | Inicial |",
                "| d4e5f6a | 11/01/2025 12:30:45 | CTPS Digital | CTPS |",
            ]
        )
        md_entries = parse_sumario_text(md_sample)
        self.assertEqual(md_entries["a1b2c3d"].titulo, "Petição Inicial complementar")
        self.assertEqual(md_entries["a1b2c3d"].tipo, "Petição Inicial")
        self.assertEqual(md_entries["d4e5f6a"].data_assinatura, "11/01/2025 12:30:45")

        # Lookup case-insensitive mesmo com chaves em maiúsculas
        upper_sumario = {"A1B2C3D": SumarioEntry("a1b2c3d", "Inicial", "Petição Inicial")}
        resolved = resolve_entry_for_page(["a1b2c3d"], upper_sumario)
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved.doc_id, "a1b2c3d")

    def test_parse_outline_xml(self):
        xml = (
            "<pdf2xml><outline>"
            '<item page="1">07/03/2026 - Capa</item>'
            '<item page="2">1. 07/03/2026 - Petição Inicial - 88155B4</item>'
            '<item page="38">4. 07/03/2026 - Carteira de Trabalho e Previdência Social (CTPS) (3. CTPS aline) - a30c61f</item>'
            '<item page="50">5. 30/07/2026 - Convenção Coletiva de Trabalho (CCT) (3. Fenaban (pg-1)) - 8f3c8cf</item>'
            '<item page="970">12/08/2026 - Sumário</item>'
            "</outline></pdf2xml>"
        )
        items = parse_outline_xml(xml)
        self.assertEqual(len(items), 5)
        self.assertTrue(items[0].is_capa)
        self.assertEqual((items[1].page, items[1].doc_id, items[1].tipo), (2, "88155b4", "Petição Inicial"))
        self.assertEqual(
            (items[2].tipo, items[2].titulo),
            ("Carteira de Trabalho e Previdência Social (CTPS)", "3. CTPS aline"),
        )
        self.assertEqual(items[3].titulo, "3. Fenaban (pg-1)")
        self.assertTrue(items[4].is_sumario)


if __name__ == "__main__":
    unittest.main()
