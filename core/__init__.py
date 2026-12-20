"""
Core modules initialization
"""
from .kreuzberg_engine import KreuzbergOCREngine, ProcessingCancelledError
from .manifest import build_manifest, manifest_path_for, write_manifest
from .markdown_converter import MarkdownConverter
from .form_templates import try_structured_extraction, ExtractionResult
from .vlm_ocr import parse_page_image, reset_vlm_health, vlm_available
from .page_classifier import (
    classify_page,
    classify_pdf_pages,
    extract_cnj_process_number,
    strip_pje_boilerplate,
)
from .pje_sumario import (
    OutlineEntry,
    extract_pdf_outline,
    load_sumario_for_pdf,
    parse_outline_xml,
    parse_sumario_from_pages,
    resolve_entry_for_page,
)

__all__ = [
    "KreuzbergOCREngine",
    "ProcessingCancelledError",
    "build_manifest",
    "manifest_path_for",
    "write_manifest",
    "MarkdownConverter",
    "try_structured_extraction",
    "ExtractionResult",
    "parse_page_image",
    "reset_vlm_health",
    "vlm_available",
    "classify_page",
    "classify_pdf_pages",
    "extract_cnj_process_number",
    "strip_pje_boilerplate",
    "OutlineEntry",
    "extract_pdf_outline",
    "load_sumario_for_pdf",
    "parse_outline_xml",
    "parse_sumario_from_pages",
    "resolve_entry_for_page",
]
