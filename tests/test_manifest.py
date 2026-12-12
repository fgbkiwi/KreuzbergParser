"""Manifesto dos autos (core/manifest.py) e gravação via CLI."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.manifest import build_manifest, manifest_path_for, write_manifest
from core.pje_sumario import SumarioEntry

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
