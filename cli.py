"""Headless CLI for KreuzbergParser (Kiwi Down).

Usage:
    python cli.py processo.pdf -o ./output --mode cpu --vlm off
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.ort_runtime import prepare_paddle_gpu_runtime

prepare_paddle_gpu_runtime()

from config import Config, ProcessingMode
from core.kreuzberg_engine import KreuzbergOCREngine, ProcessingCancelledError
from core.manifest import MIN_MANIFEST_COVERAGE, write_manifest
from core.markdown_converter import MarkdownConverter
from utils.logger import detach_process_log_file, setup_logger
from utils.poppler import ensure_poppler
from utils.tessdata import ensure_tessdata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kreuzberg-parser",
        description="OCR inteligente para PDFs judiciais trabalhistas (PJe-JT) em linha de comando.",
    )
    parser.add_argument(
        "pdfs",
        nargs="+",
        type=Path,
        help="Um ou mais arquivos PDF para converter em Markdown.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help="Pasta de destino para os arquivos .md e .manifesto.json (padrão: mesma pasta de cada PDF).",
    )
    parser.add_argument(
        "--mode",
        choices=[m.value for m in ProcessingMode],
        default=ProcessingMode.CPU.value,
        help="Modo de OCR (padrão: cpu).",
    )
    parser.add_argument(
        "--vlm",
        choices=list(Config.VLM_PRESETS.keys()),
        default="off",
        help="Preset de VLM para formulários e descrição de imagens (padrão: off).",
    )
    parser.add_argument(
        "--no-templates",
        action="store_true",
        help="Desabilita extração estruturada determinística de formulários.",
    )
    parser.add_argument(
        "--raw-ocr-details",
        action="store_true",
        help="Inclui o bloco <details> com texto OCR bruto em formulários.",
    )
    parser.add_argument(
        "--keep-images",
        action="store_true",
        help="Mantém os rasters/figuras extraídos em pasta *_images.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = Config()
    config.ensure_directories()
    config.INCLUDE_RAW_OCR_DETAILS = bool(args.raw_ocr_details)
    if args.keep_images:
        config.EMBED_IMAGES_IN_MD = True

    setup_logger(config=config)
    logger = logging.getLogger(__name__)

    try:
        ensure_tessdata(config.TESSDATA_DIR, config.TESSERACT_LANGUAGES)
    except Exception as exc:
        logger.warning("Tessdata setup failed: %s", exc)
    try:
        ensure_poppler(config.POPPLER_DIR)
    except Exception as exc:
        logger.warning("Poppler setup failed: %s", exc)

    mode = ProcessingMode(args.mode)
    vlm_preset = config.vlm_preset(args.vlm)
    enable_vlm = bool(vlm_preset.get("enabled"))
    cancel_event = threading.Event()

    try:
        engine = KreuzbergOCREngine(mode, config)
    except Exception as exc:
        logger.error("Falha ao inicializar motor OCR (%s): %s", mode.value, exc)
        return 1

    converter = MarkdownConverter(config)
    failures = 0
    for idx, pdf_path in enumerate(args.pdfs):
        pdf_path = pdf_path.expanduser().resolve()
        if not pdf_path.is_file():
            logger.error("PDF não encontrado: %s", pdf_path)
            failures += 1
            continue

        out_dir = (
            args.output_dir.expanduser().resolve()
            if args.output_dir is not None
            else pdf_path.parent
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        images_dir = out_dir / f"{pdf_path.stem}_images" if args.keep_images else None

        try:
            result = engine.process_pdf(
                pdf_path,
                images_output_dir=images_dir,
                enable_vlm=enable_vlm,
                enable_templates=not args.no_templates,
                vlm_backend=args.vlm,
                retarget_session=(idx == 0),
                cancel_event=cancel_event,
            )
            run_suffix = result.get("metadata", {}).get("run_suffix") or config.run_file_suffix(
                mode, args.vlm, enable_vlm=enable_vlm
            )
            dt_suffix = time.strftime("%Y-%m-%d_%H-%M-%S")
            out_path = out_dir / f"{pdf_path.stem}_ocr_{run_suffix}_{dt_suffix}.md"
            md_path = converter.convert_to_markdown(result, str(out_path))
            manifest_path = None
            try:
                manifest_path = write_manifest(
                    result, md_path, getattr(engine, "_sumario", None)
                )
                if manifest_path and Path(manifest_path).is_file():
                    cobertura = json.loads(
                        Path(manifest_path).read_text(encoding="utf-8")
                    ).get("cobertura") or {}
                    uteis = int(cobertura.get("paginas_uteis") or 0)
                    taxa = float(cobertura.get("taxa_identificacao") or 0.0)
                    if uteis > 0 and taxa < MIN_MANIFEST_COVERAGE:
                        msg = (
                            f"AVISO: baixa cobertura no manifesto de {pdf_path.name}: "
                            f"{cobertura.get('paginas_identificadas', 0)}/{uteis} páginas úteis "
                            f"identificadas ({taxa * 100:.1f}%)."
                        )
                        logger.warning("%s", msg)
                        print(msg, file=sys.stderr)
            except Exception:
                logger.exception("Falha ao gravar o manifesto dos autos")
            stats = result.get("statistics", {})
            manifest_bit = f" | manifesto: {manifest_path}" if manifest_path else ""
            print(
                f"OK: {pdf_path.name} -> {md_path}{manifest_bit} "
                f"({stats.get('total_pages', 0)} páginas, {stats.get('total_time', 0)}s)"
            )
        except (KeyboardInterrupt, ProcessingCancelledError):
            cancel_event.set()
            logger.warning("Execução interrompida pelo usuário.")
            return 130
        except Exception as exc:
            logger.exception("Falha ao processar %s: %s", pdf_path, exc)
            failures += 1
        finally:
            detach_process_log_file()

    if enable_vlm:
        try:
            from core.vlm_ocr import unload_ollama_model

            unload_ollama_model(
                base_url=engine.vlm_base_url or vlm_preset.get("base_url") or None,
                model=engine.vlm_model or vlm_preset.get("model") or None,
            )
        except Exception:
            pass

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
