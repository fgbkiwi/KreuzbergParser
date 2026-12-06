"""Tests for Config StrEnum, form template fast-exit, OCR fixes, cancellation, and Markdown."""
from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from config import Config, ProcessingMode
from core.form_layout import Word, normalize_ocr_text
from core.form_templates import (
    ExtractionResult,
    extract_with_template,
    try_structured_extraction,
)
from core.kreuzberg_engine import KreuzbergOCREngine, ProcessingCancelledError
from core.labor_forms import format_labor_document, refine_kind
from core.markdown_converter import MarkdownConverter

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


class ReciboFormatTests(unittest.TestCase):
    def test_recibo_rows_stay_correct_and_long_lines_stay_fast(self):
        one_amount = "010" + " VENCIMENTO PADRAO-VP" + " " * 80 + "2.599,51"
        two_amounts = "011" + " ADICIONAL POR MERITO" + " " * 40 + "10,00" + " " * 8 + "20,00"
        padded = "765" + " CASSI PLANO DE SAUDE" + " " * 4000
        text = "\n".join([one_amount, two_amounts, padded])
        started = time.perf_counter()
        out = format_labor_document(text, "recibo")
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 0.05)
        self.assertIn("| 010 | VENCIMENTO PADRAO-VP |  | 2.599,51 |", out)
        self.assertIn("| 011 | ADICIONAL POR MERITO | 10,00 | 20,00 |", out)
        self.assertNotIn("765", out)


class ConfigStrEnumTests(unittest.TestCase):
    def test_processing_mode_formats_as_value(self):
        self.assertEqual(str(ProcessingMode.GPU), "gpu")
        self.assertEqual(f"{ProcessingMode.PADDLE_GPU}", "paddle_gpu")


class FormExtractionTests(unittest.TestCase):
    def test_extract_with_template_skips_ocr_words_for_non_template_kind(self):
        with patch("core.form_templates.ocr_words") as ocr_words_mock:
            res = extract_with_template(
                PNG,
                kind="cct",
                ocr_text="CONVENÇÃO COLETIVA DE TRABALHO 2025/2026",
            )
        self.assertIsNotNone(res)
        self.assertFalse(res.ok)
        self.assertEqual(res.reason, "unknown_kind")
        ocr_words_mock.assert_not_called()

    def test_normalize_ocr_text_preserves_rgs_accounts_and_acronyms(self):
        sample = "RG 1.23456 Conta 1.23456 CER 123 CIC: 999 Valor R$ 4.70540"
        normalized = normalize_ocr_text(sample)
        self.assertIn("RG 1.23456", normalized)
        self.assertIn("CER 123", normalized)
        self.assertIn("CIC: 999", normalized)
        self.assertIn("R$ 4.705,40", normalized)

    def test_raw_ocr_details_off_by_default_and_opt_in(self):
        recibo = "\n".join(
            [
                "001 Salário Base 3.000,00 0,00",
                "002 INSS 0,00 300,00",
                "Valor Líquido 2.700,00",
            ]
        )
        default_md = format_labor_document(recibo, "recibo")
        self.assertNotIn("<details><summary>Texto OCR completo</summary>", default_md)

        opt_in_md = format_labor_document(
            recibo, "recibo", include_raw_ocr_details=True
        )
        self.assertIn("<details><summary>Texto OCR completo</summary>", opt_in_md)

    def test_try_structured_extraction_vlm_respects_details_flag(self):
        with (
            patch(
                "core.form_templates.extract_with_template",
                return_value=None,
            ),
            patch(
                "core.vlm_ocr.parse_page_image",
                return_value="# TRCT\n**01 CNPJ**: 00.000.000/0001-00",
            ),
        ):
            res_default = try_structured_extraction(
                PNG, kind="trct", ocr_text="raw", enable_vlm=True
            )
            res_with_details = try_structured_extraction(
                PNG,
                kind="trct",
                ocr_text="raw",
                enable_vlm=True,
                include_raw_ocr_details=True,
            )

        self.assertNotIn("<details>", res_default.markdown)
        self.assertIn("<details>", res_with_details.markdown)

    def test_extract_with_template_uses_psm6_first_and_skips_psm11_when_ok(self):
        calls = []
        recibo_text = "\n".join(
            [
                "Recibo de Pagamento de Salário",
                "Empregador: EMPRESA MODELO LTDA",
                "CNPJ: 12.345.678/0001-90",
                "Nome do Funcionário: FULANO DE TAL",
                "0001 Salário Base 30,00 3.000,00 0,00",
                "0002 Hora Extra 10,00 500,00 0,00",
                "0003 INSS 0,00 300,00",
                "Total Vencimentos 3.500,00",
                "Total Descontos 300,00",
                "Valor Líquido 3.200,00",
            ]
        )

        def fake_ocr_words(_png, *, psms=(6, 11), **_kwargs):
            calls.append(tuple(psms))
            return [
                Word(text=line, x=10, y=10 + i * 20, w=250, h=12, conf=90.0)
                for i, line in enumerate(recibo_text.splitlines())
            ]

        with patch("core.form_templates.ocr_words", side_effect=fake_ocr_words):
            res = extract_with_template(
                PNG,
                kind="recibo",
                ocr_text=recibo_text,
                min_fill_ratio=0.45,
            )

        self.assertIsNotNone(res)
        self.assertTrue(res.ok)
        self.assertEqual(calls, [(6,)])

    def test_extract_with_template_falls_back_to_psm11_when_psm6_insufficient(self):
        calls = []

        def fake_ocr_words(_png, *, psms=(6, 11), **_kwargs):
            calls.append(tuple(psms))
            if tuple(psms) == (6,):
                return [Word(text="Recibo", x=10, y=10, w=60, h=12, conf=80.0)]
            return [
                Word(text="Empregador:", x=10, y=30, w=80, h=12, conf=85.0),
                Word(text="EMPRESA LTDA", x=100, y=30, w=120, h=12, conf=85.0),
                Word(text="CNPJ: 12.345.678/0001-90", x=10, y=50, w=160, h=12, conf=85.0),
                Word(text="0001 Salário Base 30,00 3.000,00 0,00", x=10, y=70, w=250, h=12, conf=85.0),
                Word(text="0002 Adicional 10,00 500,00 0,00", x=10, y=90, w=250, h=12, conf=85.0),
                Word(text="0003 INSS 0,00 300,00", x=10, y=110, w=250, h=12, conf=85.0),
                Word(text="Valor Líquido 3.200,00", x=10, y=130, w=180, h=12, conf=85.0),
            ]

        with patch("core.form_templates.ocr_words", side_effect=fake_ocr_words):
            res = extract_with_template(
                PNG,
                kind="recibo",
                ocr_text="",
                min_fill_ratio=0.45,
            )

        self.assertEqual(calls, [(6,), (11,)])
        self.assertIsNotNone(res)
        self.assertTrue(res.ok)

    def test_try_structured_extraction_uses_precomputed_template(self):
        pre = ExtractionResult(
            kind="recibo",
            markdown="# Recibo\n**Valor Líquido**: 1.000,00",
            source="template",
            ok=True,
            fill_ratio=0.8,
        )
        with patch("core.form_templates.extract_with_template") as extract_mock:
            res = try_structured_extraction(
                PNG,
                kind="recibo",
                ocr_text="raw",
                precomputed_template=pre,
            )
        extract_mock.assert_not_called()
        self.assertIs(res, pre)

    def test_identidade_kv_validation_retention_guard_and_vlm_skip(self):
        from core.form_layout import group_lines

        prose = (
            "PROCURAÇÃO bastante que faz OUTORGANTE S.A., nomeando seu procurador "
            "FULANO NEVES, casado, portador da carteira de identidade nº 130425.\n"
            "CPF /MF sob o nº 624.201.519-68, residente e domiciliado nesta cidade.\n"
            "Nascimento NEVES, casado\n"
            "Nome da OUTORGANTE, em quaisquer processos contenciosos\n"
        ) + ("Cláusula de mandato judicial com amplos poderes ad judicia. " * 60)

        self.assertIsNone(refine_kind("identidade", prose))
        self.assertIsNone(
            refine_kind("identidade", "DEVOLUÇÃO ELETRÔNICA - CEDO PARA USO DOS CORREIOS")
        )

        words = [
            Word(text=ln, x=10, y=10 + i * 20, w=300, h=12, conf=90.0)
            for i, ln in enumerate(prose.splitlines())
            if ln.strip()
        ]
        with patch("core.form_templates.ocr_words", return_value=words):
            res = extract_with_template(
                PNG,
                kind="identidade",
                ocr_text=prose,
                min_fill_ratio=0.45,
            )
        self.assertIsNotNone(res)
        self.assertFalse(res.ok)

        # Explicitly verify retention_guard blocks long-page VLM fallback for identidade
        long_kv_text = (
            "Nome: MARIA DA SILVA\n"
            "CPF: 123.456.789-00\n"
            "RG: 1234567\n"
            "Nascimento: 01/02/1980\n"
        ) + ("Texto jurídico adicional da procuração ou ata societária. " * 40)
        long_words = [
            Word(text=ln, x=10, y=10 + i * 20, w=300, h=12, conf=90.0)
            for i, ln in enumerate(long_kv_text.splitlines())
        ]
        with (
            patch("core.form_templates.ocr_words", return_value=long_words),
            patch("core.vlm_ocr.parse_page_image") as vlm_mock,
        ):
            res2 = try_structured_extraction(
                PNG,
                kind="identidade",
                ocr_text=long_kv_text,
                min_fill_ratio=0.45,
                enable_vlm=True,
            )
        self.assertIsNotNone(res2)
        self.assertFalse(res2.ok)
        self.assertEqual(res2.reason, "retention_guard")
        vlm_mock.assert_not_called()


class VramAdaptiveBatchTests(unittest.TestCase):
    def _gpu_engine(self, *, enable_vlm: bool, url: str = "http://127.0.0.1:11434/v1"):
        engine = KreuzbergOCREngine.__new__(KreuzbergOCREngine)
        engine.config = Config()
        engine.mode = ProcessingMode.PADDLE_GPU
        engine.mode_config = Config.get_mode_config(ProcessingMode.PADDLE_GPU)
        engine.enable_vlm_fallback = enable_vlm
        engine.vlm_base_url = url
        return engine

    def test_steps_down_when_local_vlm_shares_gpu(self):
        engine = self._gpu_engine(enable_vlm=True)
        with patch(
            "core.kreuzberg_engine.gpu_detector.get_gpu_info",
            return_value={"available": True, "vram_gb": 15.9, "vram_free_gb": 13.7},
        ):
            self.assertEqual(engine._adaptive_ocr_batch_size(), 4)
            self.assertEqual(engine._adaptive_rec_batch_num(), 8)

    def test_steps_down_further_when_free_vram_is_low(self):
        engine = self._gpu_engine(enable_vlm=False, url="")
        with patch(
            "core.kreuzberg_engine.gpu_detector.get_gpu_info",
            return_value={"available": True, "vram_gb": 15.9, "vram_free_gb": 3.5},
        ):
            self.assertEqual(engine._adaptive_ocr_batch_size(), 2)
            self.assertEqual(engine._adaptive_rec_batch_num(), 4)

    def test_uses_full_batch_when_no_local_vlm_and_plenty_free_vram(self):
        engine = self._gpu_engine(enable_vlm=False, url="")
        with patch(
            "core.kreuzberg_engine.gpu_detector.get_gpu_info",
            return_value={"available": True, "vram_gb": 15.9, "vram_free_gb": 13.5},
        ):
            self.assertEqual(engine._adaptive_ocr_batch_size(), 8)
            self.assertEqual(engine._adaptive_rec_batch_num(), 16)


class MarkdownAndCancellationTests(unittest.TestCase):
    def test_markdown_converter_creates_parent_and_formats_mode(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "nested" / "dir" / "out.md"
            converter = MarkdownConverter(Config())
            converter.convert_to_markdown(
                {
                    "pages": [{"page": 1, "text": "Texto", "type": "native"}],
                    "statistics": {"total_pages": 1, "total_words": 1, "total_characters": 5},
                    "metadata": {
                        "filename": "doc.pdf",
                        "total_pages": 1,
                        "mode": ProcessingMode.GPU,
                        "backend": "rapidocr",
                        "processing_time": 0.1,
                    },
                },
                str(out),
            )
            text = out.read_text(encoding="utf-8")
            self.assertIn("- **Modo de processamento**: gpu", text)

    def test_markdown_converter_normalizes_layout_spaces_preserving_tables_and_code(self):
        converter = MarkdownConverter(Config())
        raw_body = "\n".join(
            [
                "        EXMO. SR. DR. JUIZ    DA   9ª VARA",
                "    Texto   com     muitos    espaços   de   layout.",
                "010 SALARIO BASE          1.500,00            200,00",
                "| Col A | Col B |",
                "| --- | --- |",
                "| valor   1 | valor   2 |",
                "```text",
                "    preservar   espacos   em   bloco",
                "```",
            ]
        )
        cleaned = converter._clean_page_body(
            raw_body, keep_signature=False, signature_lines=[]
        )
        lines = cleaned.splitlines()
        self.assertEqual(lines[0], "EXMO. SR. DR. JUIZ DA 9ª VARA")
        self.assertEqual(lines[1], "Texto com muitos espaços de layout.")
        self.assertEqual(lines[2], "010 SALARIO BASE  1.500,00  200,00")
        self.assertEqual(lines[5], "| valor   1 | valor   2 |")
        self.assertEqual(lines[7], "    preservar   espacos   em   bloco")

    def test_process_pdf_raises_when_cancel_event_is_set(self):
        engine = KreuzbergOCREngine.__new__(KreuzbergOCREngine)
        engine.config = Config()
        engine.mode = ProcessingMode.CPU
        engine.mode_config = Config.get_mode_config(ProcessingMode.CPU)
        engine.enable_template_extraction = True
        engine.enable_vlm_fallback = False
        engine.vlm_base_url = ""
        engine.vlm_model = ""
        engine._layouts = {}
        engine._gpu_oom_cpu_retries = 0

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf = Path(tmpdir) / "dummy.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            cancel = threading.Event()
            cancel.set()
            with self.assertRaises(ProcessingCancelledError):
                engine.process_pdf(pdf, cancel_event=cancel)


if __name__ == "__main__":
    unittest.main()
