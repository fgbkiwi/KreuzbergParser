"""Manifesto dos autos (core/manifest.py) e gravação via CLI."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.manifest import (
    MIN_MANIFEST_COVERAGE,
    build_manifest,
    manifest_path_for,
    write_manifest,
)
from core.markdown_converter import MarkdownConverter
from core.page_classifier import PageClassification, PJeStampMeta
from core.pje_sumario import OutlineEntry, SumarioEntry

SUMARIO = {
    "a1b2c3d": SumarioEntry(
        "a1b2c3d", "Petição Inicial", "Petição Inicial", "10/01/2025 10:00"
    ),
    "c3d4e5f": SumarioEntry(
        "c3d4e5f",
        "Cartões de ponto",
        "Controle de Frequência",
        "20/02/2025 11:31",
    ),
}

RESULT = {
    "metadata": {
        "filename": "autos.pdf",
        "processo": "0000456-78.2025.5.10.0009",
    },
    "pages": [
        {
            "page": 1,
            "fls": 2,
            "type": "native",
            "signature_ids": ["A1B2C3D"],
            "text": "Inicial",
        },
        {
            "page": 2,
            "fls": 3,
            "type": "image_page",
            "signature_ids": ["c3d4e5f"],
            "ocr_failed": True,
            "text": "",
        },
        {
            "page": 3,
            "fls": 4,
            "type": "native",
            "signature_ids": ["fffffff"],
            "text": "Sem sumário",
            "sumario_tipo": "Documento Diverso",
            "sumario_titulo": "Anexo",
        },
        {
            "page": 4,
            "fls": 5,
            "type": "native",
            "signature_ids": [],
            "text": (
                "SUMÁRIO\n"
                "a1b2c3d  10/01/2025 10:00   Petição Inicial      Petição Inicial\n"
                "c3d4e5f  20/02/2025 11:31   Cartões de ponto     Controle de Frequência\n"
                "d4e5f6a  05/05/2025 14:00   Ata                  Ata da Audiência\n"
            ),
        },
    ],
}


class ManifestTests(unittest.TestCase):
    def test_manifesto_liga_cada_pagina_ao_documento_do_sumario(self):
        manifest = build_manifest(RESULT, SUMARIO)
        self.assertEqual(manifest["versao"], 1)
        self.assertEqual(manifest["total_paginas"], 4)
        self.assertEqual(manifest["documentos_no_sumario"], 2)

        p1, p2, p3, p4 = manifest["paginas"]
        self.assertEqual(
            (p1["doc_id"], p1["tipo"], p1["data"]),
            ("a1b2c3d", "Petição Inicial", "10/01/2025 10:00"),
        )
        self.assertEqual(p2["titulo"], "Cartões de ponto")
        self.assertTrue(p2["ocr_falhou"])
        self.assertEqual(p2["classe"], "image_page")
        # ID fora do sumário: mantém o ID da assinatura e o que a classificação já sabia
        self.assertEqual(
            (p3["doc_id"], p3["tipo"], p3["titulo"]),
            ("fffffff", "Documento Diverso", "Anexo"),
        )
        self.assertTrue(p4["sumario"])
        self.assertFalse(p1["sumario"])
        self.assertIsNone(p4["doc_id"])

    def test_manifesto_sem_sumario_e_ids_vazios(self):
        result = {
            "metadata": {"filename": "autos.pdf", "processo": "0000456-78.2025.5.10.0009"},
            "pages": [
                {
                    "page": 1,
                    "fls": 2,
                    "type": "native",
                    "signature_ids": ["", None, "A1B2C3D", ""],
                    "text": "Inicial",
                }
            ],
        }
        manifest = build_manifest(result, None)
        self.assertEqual(manifest["documentos_no_sumario"], 0)
        self.assertEqual(manifest["paginas"][0]["doc_id"], "a1b2c3d")
        self.assertIsNone(manifest["paginas"][0]["tipo"])

    def test_write_manifest_cria_pasta_pai_e_grava_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "subpasta" / "autos_ocr_cpu.md"
            caminho = write_manifest(RESULT, md_path, SUMARIO)
            expected = manifest_path_for(md_path)
            self.assertEqual(caminho, expected)
            self.assertEqual(caminho, Path(tmp) / "subpasta" / "autos_ocr_cpu.manifesto.json")
            raw_text = caminho.read_text(encoding="utf-8")
            self.assertIn("Petição Inicial", raw_text)
            payload = json.loads(raw_text)
            self.assertEqual(payload["processo"], "0000456-78.2025.5.10.0009")

    def test_propagacao_retroativa_documento_multipagina_com_capa_e_sumario(self):
        sumario = {
            "A1B2C3D": SumarioEntry(
                "a1b2c3d", "Petição Inicial", "Petição Inicial", "10/01/2025 10:00"
            ),
            "B2C3D4E": SumarioEntry(
                "b2c3d4e", "Contestação", "Contestação", "20/01/2025 14:30"
            ),
        }
        result = {
            "metadata": {"filename": "autos.pdf", "processo": "0000456-78.2025.5.10.0009"},
            "pages": [
                {
                    "page": 1,
                    "fls": 1,
                    "type": "native",
                    "signature_ids": [],
                    "text": "RECLAMANTE: MARIA\nPAGINA_CAPA_PROCESSO_PJE",
                },
                {
                    "page": 2,
                    "fls": 2,
                    "type": "native",
                    "signature_ids": [],
                    "text": "Petição Inicial página 1 sem carimbo.",
                },
                {
                    "page": 3,
                    "fls": 3,
                    "type": "native",
                    "signature_ids": [],
                    "text": "Petição Inicial página 2 sem carimbo.",
                },
                {
                    "page": 4,
                    "fls": 4,
                    "type": "native",
                    "signature_ids": ["A1B2C3D"],
                    "text": "Final.\nDocumento assinado eletronicamente por ADV, em 10/01/2025, às 10:00:00 - a1b2c3d",
                },
                {
                    "page": 5,
                    "fls": 5,
                    "type": "image_page",
                    "signature_ids": [],
                    "text": "Anexo digitalizado sem carimbo.",
                },
                {
                    "page": 6,
                    "fls": 6,
                    "type": "image_page",
                    "signature_ids": [],
                    "ocr_text": "Assinado eletronicamente por: ADV - Juntado em: 20/01/2025 14:30:00 – B2C3D4E",
                    "text": "Contestação digitalizada.",
                },
                {
                    "page": 7,
                    "fls": 7,
                    "type": "native",
                    "signature_ids": [],
                    "text": (
                        "SUMÁRIO\n"
                        "a1b2c3d  10/01/2025 10:00  Petição Inicial  Petição Inicial\n"
                        "b2c3d4e  20/01/2025 14:30  Contestação      Contestação\n"
                    ),
                },
                {
                    "page": 8,
                    "fls": 8,
                    "type": "native",
                    "signature_ids": [],
                    "text": "c3d4e5f  25/01/2025 09:00  Ata  Ata da Audiência\n",
                },
            ],
        }
        manifest = build_manifest(result, sumario)
        pages = manifest["paginas"]
        # Capa e sumário (inclusive última página do sumário com apenas 1 linha)
        self.assertIsNone(pages[0]["doc_id"])
        self.assertFalse(pages[0]["sumario"])
        self.assertTrue(pages[6]["sumario"])
        self.assertIsNone(pages[6]["doc_id"])
        self.assertTrue(pages[7]["sumario"])
        self.assertIsNone(pages[7]["doc_id"])
        # Páginas 2, 3, 4 pertencem à Petição Inicial (normalização lower() do sumário)
        for p in pages[1:4]:
            self.assertEqual(
                (p["doc_id"], p["tipo"], p["titulo"], p["data"]),
                ("a1b2c3d", "Petição Inicial", "Petição Inicial", "10/01/2025 10:00"),
            )
        # Páginas 5 e 6 pertencem à Contestação (ID extraído do ocr_text antigo)
        for p in pages[4:6]:
            self.assertEqual(
                (p["doc_id"], p["tipo"], p["titulo"], p["data"]),
                ("b2c3d4e", "Contestação", "Contestação", "20/01/2025 14:30"),
            )
        self.assertEqual(manifest["cobertura"]["paginas_uteis"], 5)
        self.assertEqual(manifest["cobertura"]["paginas_identificadas"], 5)
        self.assertEqual(manifest["cobertura"]["taxa_identificacao"], 1.0)

    def test_document_number_e_propagacao_para_frente_no_final_do_bloco(self):
        sumario = {
            "1111aaa": SumarioEntry("1111aaa", "Anexo A", "Documento Diverso", "01/02/2025 08:00"),
        }
        result = {
            "metadata": {"filename": "autos.pdf", "processo": "0000111-11.2025.5.10.0009"},
            "pages": [
                {
                    "page": 1,
                    "fls": 1,
                    "type": "native",
                    "document_number": "DOC-999",
                    "signature_ids": [],
                    "text": "Folha sem assinatura.",
                },
                {
                    "page": 2,
                    "fls": 2,
                    "type": "native",
                    "document_number": "DOC-999",
                    "signature_ids": ["1111aaa"],
                    "text": "Assinatura no meio do bloco.",
                },
                {
                    "page": 3,
                    "fls": 3,
                    "type": "image_page",
                    "signature_ids": [],
                    "text": "Última página digitalizada antes do sumário.",
                },
                {
                    "page": 4,
                    "fls": 4,
                    "type": "native",
                    "signature_ids": [],
                    "text": "SUMÁRIO\n1111aaa  01/02/2025 08:00  Anexo A  Documento Diverso\n",
                },
            ],
        }
        manifest = build_manifest(result, sumario)
        for p in manifest["paginas"][:3]:
            self.assertEqual(p["doc_id"], "1111aaa")
            self.assertEqual(p["titulo"], "Anexo A")
        self.assertTrue(manifest["paginas"][3]["sumario"])

    def test_tabela_com_assinatura_propria_nao_vira_sumario(self):
        sumario = {
            "d764508": SumarioEntry("d764508", "26. Checkin", "Documento Diverso", "14/04/2026 19:26"),
        }
        result = {
            "metadata": {"filename": "autos.pdf", "processo": "0000271-70.2026.5.10.0009"},
            "pages": [
                {
                    "page": 639,
                    "fls": 639,
                    "type": "native",
                    "signature_ids": ["d764508"],
                    "text": (
                        "1111111  10/01/2025 10:00  Coluna A  Coluna B\n"
                        "2222222  11/01/2025 10:00  Coluna C  Coluna D\n"
                        "3333333  12/01/2025 10:00  Coluna E  Coluna F\n"
                        "Documento assinado eletronicamente por ADV, em 14/04/2026, às 19:26:10 - d764508\n"
                    ),
                }
            ],
        }
        manifest = build_manifest(result, sumario)
        p = manifest["paginas"][0]
        self.assertFalse(p["sumario"])
        self.assertEqual(p["doc_id"], "d764508")
        self.assertEqual(p["titulo"], "26. Checkin")

    def test_outline_recupera_paginas_sem_carimbo_e_limites(self):
        outline = [
            OutlineEntry(page=1, is_capa=True, raw_title="07/03/2026 - Capa"),
            OutlineEntry(
                page=2,
                doc_id="aaa1111",
                tipo="Certidão",
                titulo="Autos antigos",
                data="07/03/2026",
                raw_title="1. 07/03/2026 - Certidão (Autos antigos) - aaa1111",
            ),
            OutlineEntry(page=4, is_sumario=True, raw_title="12/08/2026 - Sumário"),
        ]
        result = {
            "metadata": {"filename": "antigo.pdf", "processo": "0000100-00.2020.5.10.0001"},
            "outline": [e.to_dict() for e in outline],
            "pages": [
                {"page": 1, "type": "native", "signature_ids": [], "text": "Capa"},
                {"page": 2, "type": "image_page", "signature_ids": [], "text": "Anexo 1 ilegível"},
                {"page": 3, "type": "image_page", "signature_ids": [], "text": "Anexo 2 ilegível"},
                {"page": 4, "type": "native", "signature_ids": [], "text": "Índice"},
            ],
        }
        manifest = build_manifest(result, None)
        p1, p2, p3, p4 = manifest["paginas"]
        self.assertIsNone(p1["doc_id"])
        self.assertEqual((p2["doc_id"], p2["tipo"], p2["titulo"], p2["data"]), ("aaa1111", "Certidão", "Autos antigos", "07/03/2026"))
        self.assertEqual((p3["doc_id"], p3["tipo"], p3["titulo"], p3["data"]), ("aaa1111", "Certidão", "Autos antigos", "07/03/2026"))
        self.assertTrue(p4["sumario"])
        self.assertIsNone(p4["doc_id"])

    def test_remocao_de_assinaturas_repetidas_nao_apaga_doc_id_no_manifesto(self):
        sumario = {
            "a1b2c3d": SumarioEntry("a1b2c3d", "Petição Inicial", "Petição Inicial", "10/01/2025 10:00"),
        }
        sig = "Documento assinado eletronicamente por ADV, em 10/01/2025, às 10:00:00 - a1b2c3d"
        result = {
            "metadata": {"filename": "autos.pdf", "processo": "0000456-78.2025.5.10.0009"},
            "statistics": {"total_pages": 3, "total_time": 0.1},
            "pages": [
                {"page": 1, "fls": 1, "type": "native", "signature_ids": ["a1b2c3d"], "signature_lines": [sig], "text": f"Corpo 1\n{sig}"},
                {"page": 2, "fls": 2, "type": "native", "signature_ids": ["a1b2c3d"], "signature_lines": [sig], "text": f"Corpo 2\n{sig}"},
                {"page": 3, "fls": 3, "type": "native", "signature_ids": ["a1b2c3d"], "signature_lines": [sig], "text": f"Corpo 3\n{sig}"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "autos.md"
            converter = MarkdownConverter()
            converter.convert_to_markdown(result, str(md_path))
            md_text = md_path.read_text(encoding="utf-8")
            self.assertEqual(md_text.count("Documento assinado eletronicamente por ADV"), 1)
            manifest_path = write_manifest(result, md_path, sumario)
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual([p["doc_id"] for p in payload["paginas"]], ["a1b2c3d"] * 3)
            self.assertEqual([p["tipo"] for p in payload["paginas"]], ["Petição Inicial"] * 3)

    def test_aviso_de_baixa_cobertura_no_write_manifest(self):
        result = {
            "metadata": {"filename": "sem_ids.pdf", "processo": "0000001-00.2025.5.10.0001"},
            "pages": [
                {"page": 1, "type": "image_page", "signature_ids": [], "text": "sem carimbo"},
                {"page": 2, "type": "image_page", "signature_ids": [], "text": "sem carimbo"},
                {"page": 3, "type": "image_page", "signature_ids": [], "text": "sem carimbo"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "sem_ids.md"
            with self.assertLogs("core.manifest", level="WARNING") as cm:
                manifest_path = write_manifest(result, md_path, {})
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertLess(payload["cobertura"]["taxa_identificacao"], MIN_MANIFEST_COVERAGE)
            self.assertTrue(any("Baixa cobertura" in msg for msg in cm.output))

    def test_engine_process_classified_page_extrai_doc_id_do_ocr_text(self):
        from core.kreuzberg_engine import KreuzbergOCREngine

        engine = KreuzbergOCREngine.__new__(KreuzbergOCREngine)
        engine._device_library_for_class = lambda _cls: ("CPU", "mock")
        engine._ocr_device = lambda: "CPU"
        engine._ocr_library = lambda: "mock"
        engine._process_image_page = lambda *args, **kwargs: {
            "text": "Conteúdo digitalizado",
            "ocr_text": "Assinado eletronicamente por: FULANO - 19/07/2022 15:35:07 – ID. Ab12Cd3",
            "type": "image_page",
            "ocr_failed": False,
        }
        classification = PageClassification(
            page=5,
            page_class="image_page",
            subtype="a4_scan",
            residual_chars=0,
            raw_chars=0,
            max_image_coverage=1.0,
            image_count=1,
            strip_count=0,
            stamp=PJeStampMeta(fls=5),
        )
        page_data = engine._process_classified_page(
            pdf_path=Path("fake.pdf"),
            processo="0000100-00.2025.5.10.0001",
            classification=classification,
            raw_text="",
            images_dir=Path("."),
        )
        self.assertEqual(page_data["signature_ids"], ["ab12cd3"])


class CliManifestTests(unittest.TestCase):
    def test_cli_gera_manifesto_ao_lado_do_markdown(self):
        import cli

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "autos.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")
            out_dir = tmp_path / "saida"

            fake_engine = MagicMock()
            fake_engine._sumario = SUMARIO
            fake_engine.vlm_base_url = None
            fake_engine.vlm_model = None
            fake_engine.process_pdf.return_value = {
                **RESULT,
                "statistics": {"total_pages": 4, "total_time": 0.5},
                "metadata": {**RESULT["metadata"], "run_suffix": "cpu_nenhum"},
            }

            with (
                patch.object(cli, "setup_logger"),
                patch.object(cli, "ensure_tessdata"),
                patch.object(cli, "ensure_poppler"),
                patch.object(cli, "detach_process_log_file"),
                patch.object(cli, "KreuzbergOCREngine", return_value=fake_engine),
            ):
                rc = cli.main([str(pdf_path), "-o", str(out_dir)])

            self.assertEqual(rc, 0)
            md_files = list(out_dir.glob("*.md"))
            manifest_files = list(out_dir.glob("*.manifesto.json"))
            self.assertEqual(len(md_files), 1)
            self.assertEqual(len(manifest_files), 1)
            self.assertEqual(manifest_files[0], manifest_path_for(md_files[0]))
            payload = json.loads(manifest_files[0].read_text(encoding="utf-8"))
            self.assertEqual(payload["total_paginas"], 4)
            self.assertEqual(payload["paginas"][0]["doc_id"], "a1b2c3d")

    def test_cli_segue_com_sucesso_se_gravacao_do_manifesto_falhar(self):
        import cli

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdf_path = tmp_path / "autos.pdf"
            pdf_path.write_bytes(b"%PDF-1.4\n")
            out_dir = tmp_path / "saida"

            fake_engine = MagicMock()
            fake_engine._sumario = SUMARIO
            fake_engine.vlm_base_url = None
            fake_engine.vlm_model = None
            fake_engine.process_pdf.return_value = {
                **RESULT,
                "statistics": {"total_pages": 4, "total_time": 0.5},
                "metadata": {**RESULT["metadata"], "run_suffix": "cpu_nenhum"},
            }

            with (
                patch.object(cli, "setup_logger"),
                patch.object(cli, "ensure_tessdata"),
                patch.object(cli, "ensure_poppler"),
                patch.object(cli, "detach_process_log_file"),
                patch.object(cli, "KreuzbergOCREngine", return_value=fake_engine),
                patch.object(cli, "write_manifest", side_effect=OSError("disk full")),
            ):
                rc = cli.main([str(pdf_path), "-o", str(out_dir)])

            self.assertEqual(rc, 0)
            self.assertEqual(len(list(out_dir.glob("*.md"))), 1)
            self.assertEqual(len(list(out_dir.glob("*.manifesto.json"))), 0)


if __name__ == "__main__":
    unittest.main()
