"""
Kreuzberg-powered OCR Engine — page-by-page pipeline for PJe PDFs.

Uses PJe SUMÁRIO Tipo (when available), classifies pages after stripping
PJe/Unico stamps, OCRs image-dominant pages and hybrid figures, and
formats known labor forms.
"""
from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

try:
    import kreuzberg as _kreuzberg_mod
    KREUZBERG_AVAILABLE = True
except ImportError:
    _kreuzberg_mod = None
    KREUZBERG_AVAILABLE = False
    logging.warning("Kreuzberg not installed. Install with: pip install kreuzberg")

# Any: ImportError leaves the module unbound; callers check KREUZBERG_AVAILABLE.
kreuzberg: Any = _kreuzberg_mod

from config import Config, ProcessingMode, is_gpu_mode
from core.form_layout import tesseract_available
from core.form_templates import (
    TEMPLATE_KINDS,
    extract_with_template,
    try_structured_extraction,
)
from core.labor_forms import format_labor_document, refine_kind
from core.letterhead import apply_letterhead_strip
from core.page_classifier import (
    classify_pdf_pages,
    collect_fls_numbers,
    extract_cnj_process_number,
    extract_page_images_to_dir,
    prefer_process_folio,
    strip_pje_boilerplate,
)
from core.page_layout import (
    LayoutRect,
    attach_image_positions,
    is_duplicate_figure_text,
    load_pdf_layouts_for_pages,
    native_text_covers_rect,
)
from core.pje_sumario import (
    detect_doc_kind_from_text,
    extract_pdf_outline,
    extract_signature_ids,
    extract_stamp_document_ids,
    load_sumario_for_pdf,
)
from utils.gpu_detector import gpu_detector
from utils.logger import attach_process_log_file, log_page_end, log_page_start
from utils.pdf_pages import extract_pages_text, get_page_count, poppler_available
from utils.poppler import ensure_poppler
from utils.tessdata import ensure_tessdata

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, Dict], None]

# The native CUDA probe costs a full PaddleOCR model load (~25s), so its verdict
# is reused for the lifetime of the process.
_NATIVE_PADDLE_CUDA_PROBE: Optional[Tuple[bool, Optional[BaseException], object]] = None

# ONNX Runtime / CUDA messages that mean "GPU ran out of memory".
# CUBLAS failure 3 == CUBLAS_STATUS_ALLOC_FAILED.
_GPU_OOM_RE = re.compile(
    r"CUBLAS failure 3\b|CUBLAS_STATUS_ALLOC_FAILED|CUDNN_STATUS_ALLOC_FAILED"
    r"|cudaErrorMemoryAllocation|CUDA_ERROR_OUT_OF_MEMORY|out of memory"
    r"|Failed to allocate memory",
    re.IGNORECASE,
)


class ProcessingCancelledError(RuntimeError):
    """Raised when a running OCR job is cancelled via cancel_event."""


def _is_gpu_oom(exc: BaseException) -> bool:
    return bool(_GPU_OOM_RE.search(str(exc)))


def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ProcessingCancelledError("Processamento cancelado pelo usuário.")

# Document kinds that benefit from high DPI + Tesseract tables
FORM_KINDS = {
    "trct",
    "cd_sd",
    "ficha_registro",
    "recibo",
    "fgts",
    "cnh",
    "identidade",
    "ctps",
}


class KreuzbergOCREngine:
    """Page-aware OCR engine using Kreuzberg + Poppler classification."""

    def __init__(self, mode: ProcessingMode, config: Optional[Config] = None):
        if not KREUZBERG_AVAILABLE or kreuzberg is None:
            raise ImportError(
                "Kreuzberg library not installed. Run: pip install kreuzberg"
            )

        self.mode = mode
        self.config = config or Config()
        self.mode_config = self.config.get_mode_config(mode)
        self._paddle_native_cuda_error: Optional[BaseException] = None
        # Imagens cujo OCR na GPU falhou por falta de VRAM e foi refeito na CPU.
        self._gpu_oom_cpu_retries = 0
        self._vlm_describe_cache: OrderedDict[str, str] = OrderedDict()
        self._figure_ocr_cache: OrderedDict[
            str, Tuple[str, bool, Optional[str], List[str]]
        ] = OrderedDict()
        self._sumario = {}
        self._outline = []
        self._layouts = {}
        self.enable_template_extraction = bool(
            getattr(self.config, "ENABLE_TEMPLATE_EXTRACTION", True)
        )
        self.enable_vlm_fallback = bool(
            getattr(self.config, "ENABLE_VLM_FALLBACK", True)
        )
        preset = self.config.vlm_preset()
        self.vlm_base_url = preset.get("base_url") or getattr(
            self.config, "VLM_BASE_URL", ""
        )
        self.vlm_model = preset.get("model") or getattr(self.config, "VLM_MODEL", "")

        if mode == ProcessingMode.PADDLE_GPU:
            is_suitable, message = gpu_detector.is_gpu_suitable(self.config.MIN_VRAM_GB)
            if not is_suitable:
                raise RuntimeError(
                    "PaddleOCR GPU recusado: %s. "
                    "Este modo não cai para CPU — escolha PaddleOCR CPU ou "
                    "corrija o driver NVIDIA."
                    % message
                )
            self._init_paddle_gpu()
        elif mode == ProcessingMode.GPU:
            is_suitable, message = gpu_detector.is_gpu_suitable(self.config.MIN_VRAM_GB)
            if not is_suitable:
                logger.warning(
                    "GPU inadequate: %s. Falling back to %s mode.",
                    message,
                    ProcessingMode.CPU.value,
                )
                self.mode = ProcessingMode.CPU
                self.mode_config = self.config.get_mode_config(ProcessingMode.CPU)
            else:
                self._init_rapid_ocr()

        logger.info("Kreuzberg OCR Engine initialized in %s mode", self.mode)
        logger.info("Backend: %s", self.mode_config.get("backend", "tesseract"))

        if self.mode_config.get("backend", "tesseract") == "tesseract":
            try:
                ensure_tessdata(
                    self.config.TESSDATA_DIR, self.config.TESSERACT_LANGUAGES
                )
            except Exception as exc:
                logger.warning("Tessdata setup failed: %s", exc)

    def process_pdf(
        self,
        pdf_path: str | Path,
        *,
        progress_callback: Optional[ProgressCallback] = None,
        images_output_dir: Optional[str | Path] = None,
        enable_vlm: Optional[bool] = None,
        enable_templates: Optional[bool] = None,
        vlm_backend: Optional[str] = None,
        vlm_base_url: Optional[str] = None,
        vlm_model: Optional[str] = None,
        retarget_session: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict:
        start_time = time.time()
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        _check_cancelled(cancel_event)

        orig_templates = self.enable_template_extraction
        orig_vlm = self.enable_vlm_fallback
        orig_vlm_url = self.vlm_base_url
        orig_vlm_model = self.vlm_model
        self._gpu_oom_cpu_retries = 0

        processo = (
            extract_cnj_process_number(pdf_path=pdf_path) or pdf_path.stem
        )

        temp_images_ctx: Optional[tempfile.TemporaryDirectory] = None
        try:
            if enable_templates is not None:
                self.enable_template_extraction = bool(enable_templates)
            if vlm_backend is not None:
                preset = self.config.vlm_preset(vlm_backend)
                self.enable_vlm_fallback = bool(preset.get("enabled"))
                self.vlm_base_url = preset.get("base_url") or ""
                self.vlm_model = preset.get("model") or ""
            if enable_vlm is not None:
                self.enable_vlm_fallback = bool(enable_vlm)
            if vlm_base_url:
                self.vlm_base_url = vlm_base_url
            if vlm_model:
                self.vlm_model = vlm_model

            # Before run_file_suffix, so the log/output names match what really ran.
            if self.enable_vlm_fallback:
                self._check_vlm_endpoint()

            run_suffix = self.config.run_file_suffix(
                self.mode,
                vlm_backend,
                enable_vlm=self.enable_vlm_fallback,
            )
            log_path = attach_process_log_file(
                processo,
                self.config,
                suffix=run_suffix,
                retarget_session=retarget_session,
            )
            logger.info("Processing PDF: %s (processo=%s)", pdf_path.name, processo)
            logger.info("Audit log: %s", log_path)

            if images_output_dir is not None:
                images_dir = Path(images_output_dir)
                images_dir.mkdir(parents=True, exist_ok=True)
                keep_images_dir: Optional[str] = str(images_dir)
            elif getattr(self.config, "EMBED_IMAGES_IN_MD", False):
                images_dir = pdf_path.parent / f"{pdf_path.stem}_images"
                images_dir.mkdir(parents=True, exist_ok=True)
                keep_images_dir = str(images_dir)
            else:
                temp_images_ctx = tempfile.TemporaryDirectory(prefix="kb_imgs_")
                images_dir = Path(temp_images_ctx.name)
                keep_images_dir = None

            logger.info(
                "Form templates=%s VLM fallback=%s model=%s url=%s suffix=%s",
                self.enable_template_extraction,
                self.enable_vlm_fallback,
                self.vlm_model or "-",
                self.vlm_base_url or "-",
                run_suffix,
            )

            try:
                ensure_poppler(self.config.POPPLER_DIR)
            except Exception as exc:
                logger.warning("Poppler setup failed: %s", exc)

            if not poppler_available():
                raise RuntimeError(
                    "Poppler (pdftotext/pdfinfo) é necessário para classificar páginas. "
                    "No Windows o app baixa automaticamente para a pasta poppler/. "
                    "No Linux: sudo apt install poppler-utils. "
                    "No macOS: brew install poppler."
                )

            _check_cancelled(cancel_event)
            page_texts = extract_pages_text(pdf_path)
            total_pages = len(page_texts) or get_page_count(pdf_path)
            if not page_texts:
                page_texts = [""] * total_pages

            self._sumario = load_sumario_for_pdf(pdf_path, page_texts)
            logger.info("SUMÁRIO entries: %s", len(self._sumario))
            self._outline = extract_pdf_outline(pdf_path)
            if self._outline:
                logger.info("PDF outline entries: %s", len(self._outline))

            self._layouts = {}
            classifications = classify_pdf_pages(
                pdf_path,
                page_texts,
                residual_native_chars=self.config.RESIDUAL_NATIVE_CHARS,
                residual_hybrid_chars=self.config.RESIDUAL_HYBRID_CHARS,
                sumario=self._sumario,
                full_page_coverage=self.config.FULL_PAGE_IMAGE_COVERAGE,
                medium_figure_coverage=self.config.MEDIUM_FIGURE_COVERAGE,
                layouts_out=self._layouts,
            )
            apply_letterhead_strip(
                classifications,
                min_repeat_pages=int(
                    getattr(self.config, "LETTERHEAD_REPEAT_MIN_PAGES", 3)
                ),
            )

            native_n = sum(1 for c in classifications if c.page_class == "native")
            hybrid_n = sum(1 for c in classifications if c.page_class == "hybrid")
            image_n = sum(1 for c in classifications if c.page_class == "image_page")
            forced_skipped = sum(
                1
                for c in classifications
                if c.force_image_ocr and c.page_class != "image_page"
            )
            logger.info(
                "Classificação: total=%s native=%s hybrid=%s image_page=%s "
                "(force_ocr ignorado por texto utilizável=%s)",
                len(classifications),
                native_n,
                hybrid_n,
                image_n,
                forced_skipped,
            )
            if progress_callback:
                try:
                    progress_callback(
                        0,
                        len(classifications),
                        {
                            "type": "classification",
                            "total_pages": len(classifications),
                            "native_pages": native_n,
                            "hybrid_pages": hybrid_n,
                            "image_pages": image_n,
                            "force_ocr_skipped": forced_skipped,
                        },
                    )
                except Exception as cb_exc:
                    logger.debug("Progress callback error: %s", cb_exc)

            pages_data: List[Dict] = []
            total = len(classifications)
            batch_size = self._adaptive_ocr_batch_size()
            prefetch = ThreadPoolExecutor(max_workers=1)
            try:
                idx = 0
                while idx < total:
                    _check_cancelled(cancel_event)
                    classification = classifications[idx]
                    if classification.page_class == "image_page":
                        run_end = idx + 1
                        while (
                            run_end < total
                            and classifications[run_end].page_class == "image_page"
                            and (run_end - idx) < batch_size
                        ):
                            run_end += 1
                        run = classifications[idx:run_end]
                        batch_pages = self._process_image_page_run(
                            pdf_path=pdf_path,
                            processo=processo,
                            classifications=run,
                            page_texts=page_texts,
                            images_dir=images_dir,
                            prefetch=prefetch,
                            progress_callback=progress_callback,
                            total_pages=total,
                            cancel_event=cancel_event,
                        )
                        pages_data.extend(batch_pages)
                        idx = run_end
                        continue

                    page_data = self._process_classified_page(
                        pdf_path=pdf_path,
                        processo=processo,
                        classification=classification,
                        raw_text=page_texts[classification.page - 1]
                        if classification.page - 1 < len(page_texts)
                        else "",
                        images_dir=images_dir,
                    )
                    pages_data.append(page_data)
                    if progress_callback:
                        try:
                            progress_callback(
                                classification.page, total, page_data
                            )
                        except Exception as cb_exc:
                            logger.debug("Progress callback error: %s", cb_exc)
                    idx += 1
            finally:
                prefetch.shutdown(wait=False)

            total_time = time.time() - start_time
            stats = self._calculate_statistics(pages_data, total_time)
            final_suffix = self.config.run_file_suffix(
                self.mode,
                vlm_backend,
                enable_vlm=self.enable_vlm_fallback,
            )

            return {
                "pages": pages_data,
                "outline": [e.to_dict() for e in (self._outline or [])],
                "statistics": stats,
                "metadata": {
                    "filename": pdf_path.name,
                    "processo": processo,
                    "total_pages": stats.get("total_pages", len(pages_data)),
                    "mode": str(self.mode),
                    "backend": self.mode_config.get("backend"),
                    "processing_time": total_time,
                    "images_dir": keep_images_dir,
                    "log_path": str(log_path),
                    "run_suffix": final_suffix,
                    "sumario_docs": len(self._sumario),
                    "outline_entries": len(self._outline or []),
                    "template_extraction": self.enable_template_extraction,
                    "vlm_fallback": self.enable_vlm_fallback,
                    "vlm_model": self.vlm_model,
                    "vlm_base_url": self.vlm_base_url,
                    "ocr_library": self._ocr_library(),
                    "paddle_native_cuda_error": (
                        f"{type(self._paddle_native_cuda_error).__name__}: "
                        f"{self._paddle_native_cuda_error}"
                        if self._paddle_native_cuda_error
                        else None
                    ),
                },
            }
        except ProcessingCancelledError:
            logger.info("Processing cancelled by user: %s", pdf_path.name)
            raise
        except Exception:
            logger.exception("Error processing PDF: %s", pdf_path.name)
            raise
        finally:
            self.enable_template_extraction = orig_templates
            self.enable_vlm_fallback = orig_vlm
            self.vlm_base_url = orig_vlm_url
            self.vlm_model = orig_vlm_model
            if temp_images_ctx is not None:
                try:
                    temp_images_ctx.cleanup()
                except OSError:
                    logger.debug("Temp image cleanup failed", exc_info=True)

    # ------------------------------------------------------------------
    # Per-page processing
    # ------------------------------------------------------------------

    def _process_classified_page(
        self,
        *,
        pdf_path: Path,
        processo: str,
        classification,
        raw_text: str,
        images_dir: Path,
        png_bytes: Optional[bytes] = None,
        raster_path: Optional[Path] = None,
        ocr_tuple=None,
        prior_elapsed: float = 0.0,
        precomputed_template=None,
    ) -> Dict:
        page_num = classification.page
        page_class = classification.page_class
        subtype = classification.subtype
        fls = classification.stamp.fls
        stamp = classification.stamp
        sig_ids: List[str] = []
        seen_sig_ids = set()
        for candidate in (
            list(getattr(stamp, "stamp_document_ids", None) or [])
            + list(stamp.signature_ids or [])
            + extract_stamp_document_ids(raw_text or "")
        ):
            norm_id = str(candidate).lower() if candidate else ""
            if norm_id and norm_id not in seen_sig_ids:
                seen_sig_ids.add(norm_id)
                sig_ids.append(norm_id)

        device, library = self._device_library_for_class(page_class)

        extra = max(0.0, float(prior_elapsed or 0.0))
        t0 = time.time() - extra
        inicio_iso = datetime.fromtimestamp(t0).isoformat(timespec="seconds")

        log_page_start(
            logger,
            processo=processo,
            pagina=page_num,
            fls=fls,
            device=device,
            library=library,
            tipo=page_class,
            subtype=subtype,
        )

        page_data: Dict = {
            "page": page_num,
            "marker_page_number": fls,
            "fls": fls,
            "type": page_class,
            "subtype": subtype,
            "device": device,
            "library": library,
            "pje_stamp": stamp.raw_stamp,
            "signature": stamp.signature,
            "signature_ids": sig_ids,
            "validation_url": stamp.validation_url,
            "document_number": stamp.document_number,
            "doc_kind": classification.doc_kind,
            "sumario_tipo": classification.sumario_tipo,
            "sumario_titulo": classification.sumario_titulo,
            "has_tables": False,
            "language": None,
            "images": [],
            "raster_path": None,
            "ocr_failed": False,
            "ocr_failure_reason": None,
        }

        try:
            if page_class == "native":
                page_data.update(self._process_native_page(classification, raw_text))
            elif page_class == "hybrid":
                page_data.update(
                    self._process_hybrid_page(
                        pdf_path, classification, images_dir, raw_text
                    )
                )
            else:
                page_data.update(
                    self._process_image_page(
                        pdf_path,
                        classification,
                        images_dir,
                        raw_text=raw_text,
                        png_bytes=png_bytes,
                        raster_path=raster_path,
                        ocr_tuple=ocr_tuple,
                        precomputed_template=precomputed_template,
                    )
                )
                page_data["device"] = self._ocr_device()
                page_data["library"] = self._ocr_library()
                page_data["fls"] = classification.stamp.fls
                page_data["marker_page_number"] = classification.stamp.fls
                device = page_data["device"]
                library = page_data["library"]
        except Exception as exc:
            logger.exception("Page %s processing failed: %s", page_num, exc)
            page_data["ocr_failed"] = True
            page_data["ocr_failure_reason"] = str(exc)
            page_data["text"] = (classification.residual_text or "").strip()
            page_data["signature_lines"] = self._signature_lines_from_raw(raw_text)

        # Ensure signature metadata for MD post-processing and manifest generation
        if "signature_lines" not in page_data:
            page_data["signature_lines"] = self._signature_lines_from_raw(raw_text)
        merged_ids: List[str] = []
        seen_merged = set()
        for source_ids in (
            page_data.get("signature_ids") or [],
            sig_ids,
            extract_stamp_document_ids(page_data.get("ocr_text") or ""),
            extract_stamp_document_ids(page_data.get("text") or ""),
        ):
            for candidate in source_ids:
                norm_id = str(candidate).lower() if candidate else ""
                if norm_id and norm_id not in seen_merged:
                    seen_merged.add(norm_id)
                    merged_ids.append(norm_id)
        page_data["signature_ids"] = merged_ids
        if not page_data.get("document_number"):
            for txt_src in (page_data.get("ocr_text") or "", page_data.get("text") or ""):
                doc_match = re.search(
                    r"(?mi)N[uú]mero do documento\s*:\s*(\S+)", txt_src
                )
                if doc_match:
                    page_data["document_number"] = doc_match.group(1).strip()
                    break

        text = page_data.get("text") or ""
        page_data["word_count"] = len(text.split()) if text.strip() else 0
        page_data["char_count"] = len(text) if text else 0

        fim_dt = datetime.now()
        fim_iso = fim_dt.isoformat(timespec="seconds")
        duration = time.time() - t0
        page_data["processing_time"] = round(duration, 3)
        page_data["started_at"] = inicio_iso
        page_data["finished_at"] = fim_iso

        log_page_end(
            logger,
            processo=processo,
            pagina=page_num,
            fls=fls,
            device=device,
            library=library,
            tipo=page_class,
            inicio=inicio_iso,
            fim=fim_iso,
            duracao_s=duration,
            chars=page_data["char_count"],
            subtype=subtype,
        )
        return page_data

    def _process_native_page(self, classification, raw_text: str) -> Dict:
        body = (classification.residual_text or "").strip()
        kind = classification.doc_kind or detect_doc_kind_from_text(body)
        if kind:
            body = format_labor_document(body, kind)
        return {
            "text": body,
            "residual_text": classification.residual_text,
            "type": "native",
            "device": "CPU",
            "library": "poppler.pdftotext",
            "doc_kind": kind,
            "signature_lines": self._signature_lines_from_raw(raw_text),
        }

    def _process_hybrid_page(
        self,
        pdf_path: Path,
        classification,
        images_dir: Path,
        raw_text: str,
    ) -> Dict:
        body = (classification.residual_text or "").strip()
        image_paths: List[str] = []
        figure_entries: List[Tuple[float, float, str, str]] = []
        images_described = 0

        layout = (self._layouts or {}).get(classification.page)
        if self._figures_already_in_native_text(classification, layout):
            # Todas as figuras já estão cobertas pelo texto nativo (ex.: marca
            # d'água atrás da petição). Extrair e OCR só repetiriam o texto.
            logger.debug(
                "Página %s: figuras cobertas pelo texto nativo; OCR ignorado",
                classification.page,
            )
            saved = []
        else:
            saved = extract_page_images_to_dir(
                pdf_path,
                classification.page,
                images_dir,
                prefix="hybrid",
                skip_logos=True,
                page_images=classification.images,
            )

        surviving: List[Tuple[Path, Optional[Any], bytes, str]] = []
        for path in saved:
            if path.stat().st_size < 3000:
                continue
            info = self._image_info_for_path(path, classification.images)
            if info is not None and (
                info.is_repeated_chrome
                or info.is_logo_or_icon()
                or info.is_banner_or_footer_image()
            ):
                continue
            if info is None:
                from core.page_classifier import _file_looks_like_logo

                if _file_looks_like_logo(path):
                    continue
            fig_rect = None
            if info is not None and info.y is not None:
                fig_rect = LayoutRect(
                    x=float(info.x or 0),
                    y=float(info.y),
                    width=float(info.display_width or info.width or 0),
                    height=float(info.display_height or info.height or 0),
                )
            if fig_rect is not None and native_text_covers_rect(layout, fig_rect):
                # O texto nativo já cobre a figura; o OCR só repetiria.
                continue
            if self._figure_is_native_text_line(info, body):
                # Faixa da altura de uma linha: o texto nativo já a contém.
                continue
            try:
                raw_bytes = path.read_bytes()
            except OSError as exc:
                logger.warning(
                    "Hybrid figure read failed page %s (%s): %s",
                    classification.page,
                    path.name,
                    exc,
                )
                continue
            digest = hashlib.sha256(raw_bytes).hexdigest()
            image_paths.append(str(path))
            surviving.append((path, info, raw_bytes, digest))

        fig_cache = getattr(self, "_figure_ocr_cache", None)
        ocr_by_idx: Dict[int, Tuple[str, bool, Optional[str], List[str]]] = {}
        uncached_indices: List[int] = []
        for idx, (_path, _info, _raw, digest) in enumerate(surviving):
            if fig_cache is not None and digest in fig_cache:
                if isinstance(fig_cache, OrderedDict):
                    fig_cache.move_to_end(digest)
                ocr_by_idx[idx] = fig_cache[digest]
            else:
                uncached_indices.append(idx)

        if len(uncached_indices) >= 2 and self._can_batch_ocr(uncached_indices):
            batch_items = [
                (surviving[idx][0], surviving[idx][2]) for idx in uncached_indices
            ]
            batch_tuples = self._ocr_image_bytes_batch(batch_items, prefer_tables=True)
            if batch_tuples is not None and len(batch_tuples) == len(uncached_indices):
                for idx, tup in zip(uncached_indices, batch_tuples):
                    ocr_by_idx[idx] = tup
                    if fig_cache is not None:
                        self._cache_put(fig_cache, surviving[idx][3], tup)
                uncached_indices = []

        for idx in uncached_indices:
            path, _info, _raw, digest = surviving[idx]
            try:
                tup = self._ocr_image_file(path, prefer_tables=True, dpi_hint=300)
                ocr_by_idx[idx] = tup
                if fig_cache is not None:
                    self._cache_put(fig_cache, digest, tup)
            except Exception as exc:
                logger.warning(
                    "Hybrid figure OCR failed page %s (%s): %s",
                    classification.page,
                    path.name,
                    exc,
                )
                ocr_by_idx[idx] = ("", False, None, [])

        for idx, (path, info, _raw, _digest) in enumerate(surviving):
            ocr_text, has_tables, _lang, table_mds = ocr_by_idx.get(
                idx, ("", False, None, [])
            )

            if self._ocr_text_is_usable(ocr_text):
                if is_duplicate_figure_text(ocr_text, body):
                    continue
                formatted = format_labor_document(
                    ocr_text,
                    detect_doc_kind_from_text(ocr_text),
                    tables_markdown=table_mds or None,
                )
            else:
                # Photograph / figure with no usable text → VLM caption.
                caption = self._maybe_describe_image(
                    path,
                    page=classification.page,
                    label=path.name,
                )
                if not caption:
                    continue
                from core.vlm_ocr import format_image_description_block

                formatted = format_image_description_block(caption)
                images_described += 1
                has_tables = False

            y = float(info.y) if info is not None and info.y is not None else 10_000.0
            x = float(info.x) if info is not None and info.x is not None else 0.0
            figure_entries.append((y, x, formatted, str(path)))

        if figure_entries and any(y < 9_000 for y, _x, _f, _p in figure_entries):
            text = self._merge_body_with_figures(body, layout, figure_entries)
        else:
            text = self._append_unique_figures(body, figure_entries)

        use_gpu = is_gpu_mode(self.mode)
        return {
            "text": (text or body).strip(),
            "residual_text": classification.residual_text,
            "type": "hybrid",
            "device": "GPU" if use_gpu else "CPU",
            "library": f"poppler.pdftotext+{self._ocr_library()}",
            "images": image_paths if self.config.EMBED_IMAGES_IN_MD else [],
            "figures_count": len(image_paths),
            "has_tables": any("|" in (fig or "") for _y, _x, fig, _p in figure_entries),
            "doc_kind": classification.doc_kind,
            "images_described": images_described,
            "signature_lines": self._signature_lines_from_raw(raw_text),
        }

    def _process_image_page(
        self,
        pdf_path: Path,
        classification,
        images_dir: Path,
        *,
        raw_text: str,
        png_bytes: Optional[bytes] = None,
        raster_path: Optional[Path] = None,
        ocr_tuple=None,
        precomputed_template=None,
    ) -> Dict:
        kind = classification.doc_kind
        dpi = self._dpi_for_kind(kind, classification.subtype)

        if png_bytes is None or raster_path is None:
            png_bytes, raster_path = self._render_classified_raster(
                pdf_path, classification, images_dir, dpi=dpi
            )
        else:
            raster_path = Path(raster_path)

        ocr_text = ""
        has_tables = False
        language = None
        table_mds: List[str] = []
        ocr_failed = False
        failure_reason = None

        prefer_tables = bool(kind in FORM_KINDS or classification.force_image_ocr)

        if ocr_tuple is not None:
            ocr_text, has_tables, language, table_mds = ocr_tuple
            if not (ocr_text or "").strip() and not table_mds:
                ocr_tuple = None
        if ocr_tuple is None:
            try:
                ocr_text, has_tables, language, table_mds = self._ocr_png_bytes(
                    png_bytes,
                    prefer_tables=prefer_tables,
                    form_kind=kind,
                )
            except Exception as exc:
                error_text = str(exc).lower()
                if self._try_downgrade_ocr_backend(error_text, classification.page):
                    try:
                        ocr_text, has_tables, language, table_mds = self._ocr_png_bytes(
                            png_bytes,
                            prefer_tables=True,
                            form_kind=kind,
                            force_tesseract=self.mode_config.get("backend") == "tesseract",
                        )
                    except Exception as cpu_exc:
                        ocr_failed = True
                        failure_reason = f"ocr_failed: {cpu_exc}"
                else:
                    ocr_failed = True
                    failure_reason = f"ocr_failed: {exc}"

        if not ocr_failed and not (ocr_text or "").strip() and not table_mds:
            if not (classification.residual_text or "").strip():
                ocr_failed = True
                failure_reason = failure_reason or "empty_after_ocr"

        body = (ocr_text or "").strip()
        if not body and classification.residual_text.strip():
            body = classification.residual_text.strip()

        # Resolve kind: sumario first, then OCR keywords
        kind = refine_kind(kind, body) or detect_doc_kind_from_text(body)
        if (
            not ocr_failed
            and self.mode == ProcessingMode.PADDLE_GPU
            and png_bytes
            and kind not in FORM_KINDS
        ):
            tiled = self._maybe_retile_dense_or_oversized(
                png_bytes=png_bytes,
                ocr_text=ocr_text,
                page_num=classification.page,
                prefer_tables=prefer_tables,
                form_kind=kind,
            )
            if tiled is not None:
                t_text, t_has, t_lang, t_tables = tiled
                if len(t_text) >= 0.7 * len(ocr_text or ""):
                    ocr_text = t_text
                    body = t_text.strip()
                    has_tables = has_tables or t_has
                    if t_lang and not language:
                        language = t_lang
                    if t_tables:
                        table_mds = t_tables
                    kind = refine_kind(kind, body) or detect_doc_kind_from_text(body)
        ocr_folio = prefer_process_folio(
            collect_fls_numbers(ocr_text) + collect_fls_numbers(body)
        )
        if ocr_folio and (
            classification.stamp.fls is None or ocr_folio >= classification.stamp.fls
        ):
            classification.stamp.fls = ocr_folio
        if (
            kind in FORM_KINDS
            and not table_mds
            and self.mode_config.get("backend") != "tesseract"
            and not self.enable_template_extraction
        ):
            # Second pass with Tesseract only for table layout (when templates are off)
            try:
                ensure_tessdata(
                    self.config.TESSDATA_DIR, self.config.TESSERACT_LANGUAGES
                )
            except Exception:
                pass
            try:
                t_text, t_has, _lang, t_tables = self._ocr_png_bytes(
                    png_bytes,
                    prefer_tables=True,
                    form_kind=kind,
                    force_tesseract=True,
                )
                if t_tables:
                    table_mds = t_tables
                    has_tables = True
                    if t_text.strip() and not body:
                        body = t_text.strip()
                elif not body and t_text.strip():
                    body = t_text.strip()
                has_tables = has_tables or t_has
            except Exception as tess_exc:
                logger.debug(
                    "Tesseract second pass skipped page %s: %s",
                    classification.page,
                    tess_exc,
                )

        extraction_source = None
        images_described = 0
        rejected_identidade = classification.doc_kind == "identidade" and kind is None
        use_structured = self.enable_template_extraction and (
            kind in FORM_KINDS
            or kind in TEMPLATE_KINDS
            or (classification.force_image_ocr and not rejected_identidade)
        )
        if use_structured and png_bytes:
            try:
                structured = try_structured_extraction(
                    png_bytes,
                    kind=kind,
                    ocr_text=body,
                    min_fill_ratio=float(
                        getattr(self.config, "TEMPLATE_MIN_FILL_RATIO", 0.45)
                    ),
                    enable_vlm=self.enable_vlm_fallback,
                    vlm_base_url=self.vlm_base_url or None,
                    vlm_model=self.vlm_model or None,
                    precomputed_template=precomputed_template,
                )
            except Exception as struct_exc:
                logger.warning(
                    "Structured extraction failed page %s: %s",
                    classification.page,
                    struct_exc,
                )
                structured = None
            if structured and structured.ok and structured.markdown.strip():
                body = structured.markdown.strip()
                extraction_source = structured.source
                has_tables = has_tables or structured.n_table_rows > 0
                ocr_failed = False
                failure_reason = None
                logger.info(
                    "Page %s structured via %s (fill=%.2f kind=%s)",
                    classification.page,
                    structured.source,
                    structured.fill_ratio,
                    structured.kind,
                )
            elif kind:
                body = format_labor_document(
                    body, kind, tables_markdown=table_mds or None
                )
                extraction_source = "labor_forms"
        elif kind:
            body = format_labor_document(
                body, kind, tables_markdown=table_mds or None
            )
            extraction_source = "labor_forms"

        # Photo pages: several embedded pictures get one block each.
        # Zero or one content figure (a full-page JPEG is the common case)
        # keeps a single caption of the page raster — never both.
        per_figure = None
        if (
            self._image_description_enabled()
            and not self._ocr_text_is_usable(body)
            and not self._structured_form_extracted(extraction_source, kind)
        ):
            per_figure = self._describe_image_page_figures(
                pdf_path, classification, images_dir
            )
        if per_figure is not None:
            if per_figure["text"]:
                body = per_figure["text"]
                if per_figure["images_described"]:
                    extraction_source = "image_describe"
                images_described = per_figure["images_described"]
                has_tables = has_tables or per_figure["has_tables"]
                ocr_failed = False
                failure_reason = None
        elif (
            not self._ocr_text_is_usable(body)
            and extraction_source != "vlm"
            and not self._structured_form_extracted(extraction_source, kind)
            and not self._is_blank_pje_stamp_page(classification, raw_text, ocr_text)
        ):
            # Full-page photo / scan with no usable OCR and not a filled form →
            # describe the scene with Qwen3-VL instead of leaving the page empty.
            caption = self._maybe_describe_image(
                png_bytes if png_bytes else raster_path,
                page=classification.page,
                label=f"page_{classification.page}",
            )
            if caption:
                from core.vlm_ocr import format_image_description_block

                body = format_image_description_block(caption)
                extraction_source = "image_describe"
                images_described = 1
                ocr_failed = False
                failure_reason = None

        images: List[str] = []
        if self.config.EMBED_IMAGES_IN_MD:
            images = [str(raster_path)]

        result = {
            "text": body,
            "residual_text": classification.residual_text,
            "ocr_text": ocr_text,
            "type": "image_page",
            "device": self._ocr_device(),
            "library": self._ocr_library(force_tesseract=False),
            "has_tables": has_tables or bool(table_mds),
            "language": language,
            "images": images,
            "raster_path": str(raster_path),
            "ocr_failed": ocr_failed,
            "ocr_failure_reason": failure_reason,
            "doc_kind": kind,
            "extraction_source": extraction_source,
            "images_described": images_described,
            "signature_lines": self._signature_lines_from_raw(raw_text),
        }

        return result

    def _dpi_for_kind(self, kind: Optional[str], subtype: str) -> int:
        if subtype == "print_chat":
            return int(self.mode_config.get("dpi_screenshot", 220))
        if kind in FORM_KINDS or kind == "cnh":
            return int(self.mode_config.get("dpi_form", self.config.DPI_FORM_DEFAULT))
        return int(self.mode_config.get("dpi", 300))

    @staticmethod
    def _mime_type_for_path(path: Path) -> str:
        suffix = path.suffix.lower()
        return {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".tif": "image/tiff",
            ".tiff": "image/tiff",
            ".webp": "image/webp",
        }.get(suffix, "image/png")

    def _ocr_image_file(
        self,
        path: Path,
        *,
        prefer_tables: bool,
        dpi_hint: int = 300,
    ):
        data = path.read_bytes()
        mime = self._mime_type_for_path(path)
        _ = dpi_hint
        force_tesseract = prefer_tables and self.mode_config.get("backend") == "tesseract"
        return self._ocr_png_bytes(
            data,
            prefer_tables=prefer_tables,
            mime_type=mime,
            force_tesseract=force_tesseract,
        )

    def _ocr_image_bytes_batch(
        self,
        items: Sequence[Tuple[Path, bytes]],
        *,
        prefer_tables: bool,
    ) -> Optional[List[Tuple[str, bool, Optional[str], List[str]]]]:
        if len(items) < 2:
            return None
        raw_list = [raw for _p, raw in items]
        if self.mode_config.get("backend") == "rapidocr":
            from core.rapid_ocr import ocr_png_batch as rapid_ocr_batch

            return rapid_ocr_batch(
                raw_list,
                rec_batch_num=self._adaptive_rec_batch_num(),
            )
        if not hasattr(kreuzberg, "batch_extract_bytes_sync"):
            return None
        extraction_config, _extra_kwargs = self._build_extraction_config(
            force_ocr=True,
            prefer_tables=prefer_tables,
        )
        mime_types = [self._mime_type_for_path(path) for path, _raw in items]
        try:
            results = kreuzberg.batch_extract_bytes_sync(
                raw_list, mime_types, config=extraction_config
            )
        except Exception as exc:
            logger.debug("Hybrid figure batch_extract_bytes_sync failed: %s", exc)
            return None
        if not results or len(results) != len(items):
            return None
        return [self._ocr_result_tuple(item) for item in results]

    @staticmethod
    def _split_raster_into_tiles(
        png_bytes: bytes,
        *,
        cols: int = 2,
        rows: int = 2,
        overlap_px: int = 40,
    ) -> Optional[List[bytes]]:
        """Split a large raster into overlapping PNG tiles in column-major reading order."""
        if not png_bytes or (cols <= 1 and rows <= 1):
            return None
        try:
            from io import BytesIO
            from PIL import Image

            with Image.open(BytesIO(png_bytes)) as img:
                w, h = img.size
                if w < 200 or h < 200:
                    return None
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                tiles: List[bytes] = []
                col_w = w / float(cols)
                row_h = h / float(rows)
                for c in range(cols):
                    x0 = max(0, int(round(c * col_w)) - (overlap_px if c > 0 else 0))
                    x1 = min(w, int(round((c + 1) * col_w)) + (overlap_px if c + 1 < cols else 0))
                    for r in range(rows):
                        y0 = max(0, int(round(r * row_h)) - (overlap_px if r > 0 else 0))
                        y1 = min(h, int(round((r + 1) * row_h)) + (overlap_px if r + 1 < rows else 0))
                        crop = img.crop((x0, y0, x1, y1))
                        buf = BytesIO()
                        crop.save(buf, format="PNG")
                        tiles.append(buf.getvalue())
                return tiles
        except Exception:
            return None

    @staticmethod
    def _tile_grid_for_size(w: int, h: int) -> Tuple[int, int]:
        if w >= 2200 and h < 2200:
            return 2, 1
        if h >= 2200 and w < 2200:
            return 1, 2
        return 2, 2

    def _ocr_raster_tiled(
        self,
        png_bytes: bytes,
        *,
        cols: int,
        rows: int,
        prefer_tables: bool,
        form_kind: Optional[str],
    ) -> Optional[Tuple[str, bool, Optional[str], List[str]]]:
        tiles = self._split_raster_into_tiles(png_bytes, cols=cols, rows=rows)
        if not tiles:
            return None
        from types import SimpleNamespace

        pseudo = [
            SimpleNamespace(doc_kind=form_kind, force_image_ocr=prefer_tables)
        ] * len(tiles)
        results = self._ocr_png_batch(tiles, pseudo)
        if not results or len(results) != len(tiles):
            results = []
            for tile in tiles:
                try:
                    results.append(
                        self._ocr_png_bytes(
                            tile,
                            prefer_tables=prefer_tables,
                            form_kind=form_kind,
                        )
                    )
                except Exception:
                    return None

        merged_lines: List[str] = []
        has_tables = False
        language: Optional[str] = None
        table_mds: List[str] = []
        for t_text, t_has, t_lang, t_tables in results:
            has_tables = has_tables or t_has
            if t_lang and not language:
                language = t_lang
            if t_tables:
                table_mds.extend(t_tables)
            lines = [ln.rstrip() for ln in (t_text or "").splitlines() if ln.strip()]
            if not lines:
                continue
            if merged_lines:
                tail = set(merged_lines[-4:])
                while lines and lines[0] in tail:
                    lines.pop(0)
            merged_lines.extend(lines)
        return "\n".join(merged_lines).strip(), has_tables, language, table_mds

    def _maybe_retile_dense_or_oversized(
        self,
        *,
        png_bytes: bytes,
        ocr_text: str,
        page_num: int,
        prefer_tables: bool,
        form_kind: Optional[str],
    ) -> Optional[Tuple[str, bool, Optional[str], List[str]]]:
        try:
            from io import BytesIO
            from PIL import Image

            with Image.open(BytesIO(png_bytes)) as img:
                w, h = img.size
        except Exception:
            return None

        min_side = int(getattr(self.config, "OVERSIZED_TILE_MIN_SIDE", 4200))
        min_pixels = int(getattr(self.config, "OVERSIZED_TILE_MIN_PIXELS", 13_000_000))
        min_dense_chars = int(getattr(self.config, "DENSE_PAGE_RETILE_MIN_CHARS", 15_000))
        is_oversized = max(w, h) >= min_side or (w * h) >= min_pixels
        is_dense = len(ocr_text or "") >= min_dense_chars
        if not (is_oversized or is_dense):
            return None

        cols, rows = self._tile_grid_for_size(w, h)
        tiled = self._ocr_raster_tiled(
            png_bytes,
            cols=cols,
            rows=rows,
            prefer_tables=prefer_tables,
            form_kind=form_kind,
        )
        if tiled is not None:
            logger.info(
                "Página %s re-OCR em grade (%s×%s) para texto denso/amplo",
                page_num,
                cols,
                rows,
            )
        return tiled

    def _ocr_png_bytes(
        self,
        png_bytes: bytes,
        *,
        prefer_tables: bool = False,
        form_kind: Optional[str] = None,
        force_tesseract: bool = False,
        mime_type: str = "image/png",
    ):
        """Run OCR on image bytes."""
        if (
            not force_tesseract
            and self.mode_config.get("backend") == "rapidocr"
        ):
            from core.rapid_ocr import ocr_png_bytes as rapid_ocr_png

            return rapid_ocr_png(
                png_bytes,
                rec_batch_num=self._adaptive_rec_batch_num(),
            )

        extraction_config, _extra_kwargs = self._build_extraction_config(
            force_ocr=True,
            prefer_tables=prefer_tables or bool(form_kind in FORM_KINDS),
            force_tesseract=force_tesseract,
        )
        kwargs: dict[str, Any] = {"config": extraction_config}

        try:
            result = kreuzberg.extract_bytes_sync(png_bytes, mime_type, **kwargs)
        except Exception as exc:
            acc = getattr(extraction_config, "acceleration", None)
            if getattr(acc, "provider", None) != "cuda" or not _is_gpu_oom(exc):
                raise
            # VRAM cheia (ex.: VLM no Ollama ocupando a GPU): refaz esta
            # imagem na CPU em vez de perder o texto.
            retries = getattr(self, "_gpu_oom_cpu_retries", 0) + 1
            self._gpu_oom_cpu_retries = retries
            if retries == 1 or retries % 50 == 0:
                logger.warning(
                    "GPU sem memória no PaddleOCR — OCR refeito na CPU "
                    "(%s imagem(ns) até agora). Erro: %s",
                    retries,
                    str(exc).splitlines()[0][-200:],
                )
            cpu_config, _ = self._build_extraction_config(
                force_ocr=True,
                prefer_tables=prefer_tables or bool(form_kind in FORM_KINDS),
                force_tesseract=force_tesseract,
                force_cpu=True,
            )
            result = kreuzberg.extract_bytes_sync(
                png_bytes, mime_type, config=cpu_config
            )
        return self._ocr_result_tuple(result)

    # ------------------------------------------------------------------
    # Config / helpers
    # ------------------------------------------------------------------

    def _build_extraction_config(
        self,
        *,
        force_ocr: bool = False,
        prefer_tables: bool = False,
        force_tesseract: bool = False,
        force_cpu: bool = False,
    ):
        language = self.mode_config.get("language", "por")
        backend = self.mode_config.get("backend", "tesseract")
        if force_tesseract:
            backend = "tesseract"

        language = self.config.BACKEND_LANGUAGE_MAP.get(backend, {}).get(
            language, language
        )

        use_gpu = bool(self.mode_config.get("use_gpu", False)) and not force_tesseract

        ocr_config = None
        if backend == "tesseract":
            tesseract_kwargs: dict[str, Any] = {
                "language": language,
                "enable_table_detection": prefer_tables
                or self.mode_config.get("detect_tables", True),
            }
            # PSM 6 = assume uniform block of text (forms)
            if prefer_tables:
                tesseract_kwargs["psm"] = 6
            tesseract_config = kreuzberg.TesseractConfig(**tesseract_kwargs)
            ocr_config = kreuzberg.OcrConfig(
                backend="tesseract",
                language=language,
                tesseract_config=tesseract_config,
            )
        elif backend == "paddleocr":
            paddle_kwargs = {
                "language": language,
                "enable_table_detection": prefer_tables
                or self.mode_config.get("detect_tables", True),
            }
            model_tier = self.mode_config.get("model_tier")
            if model_tier:
                paddle_kwargs["model_tier"] = model_tier
            padding = self.mode_config.get("padding")
            if padding is not None:
                paddle_kwargs["padding"] = int(padding)
            rec_batch = self._adaptive_rec_batch_num()
            if rec_batch:
                paddle_kwargs["rec_batch_num"] = rec_batch
            det_limit = self.mode_config.get("det_limit_side_len")
            if det_limit:
                # PaddleOcrConfig has no det_limit_type; native Kreuzberg path
                # only gets det_limit_side_len (see GPU_SETUP.md).
                paddle_kwargs["det_limit_side_len"] = int(det_limit)
            try:
                paddle_cfg = kreuzberg.PaddleOcrConfig(**paddle_kwargs)
            except TypeError:
                paddle_cfg = kreuzberg.PaddleOcrConfig(
                    language=language,
                    enable_table_detection=paddle_kwargs["enable_table_detection"],
                    model_tier=model_tier,
                    padding=int(padding) if padding is not None else 10,
                )
            ocr_config = kreuzberg.OcrConfig(
                backend="paddleocr",
                language=language,
                paddle_ocr_config=paddle_cfg,
            )
        elif backend == "rapidocr":
            # RapidOCR runs outside Kreuzberg (core.rapid_ocr); keep a
            # tesseract stub only for callers that still need ExtractionConfig.
            ocr_config = kreuzberg.OcrConfig(backend="tesseract", language=language)

        language_detection = kreuzberg.LanguageDetectionConfig(
            enabled=self.config.KREUZBERG_LANGUAGE_DETECTION
        )
        images = kreuzberg.ImageExtractionConfig(
            extract_images=False,
            target_dpi=self.mode_config.get("dpi", 300),
        )
        pdf_options = kreuzberg.PdfConfig(extract_images=False)
        pages = kreuzberg.PageConfig(extract_pages=False, insert_page_markers=False)

        acceleration = None
        if backend == "paddleocr":
            if use_gpu and not force_cpu and self.mode == ProcessingMode.PADDLE_GPU:
                acceleration = kreuzberg.AccelerationConfig(
                    provider="cuda",
                    device_id=self._cuda_device_id(),
                )
            else:
                acceleration = kreuzberg.AccelerationConfig(provider="cpu")
        # LayoutDetectionConfig / EmbeddingConfig exist in Kreuzberg and accept
        # `acceleration`, but this pipeline does not enable layout detection or
        # embeddings — only ExtractionConfig.acceleration is set (PaddleOCR).

        config = kreuzberg.ExtractionConfig(
            ocr=ocr_config,
            language_detection=language_detection,
            images=images,
            pdf_options=pdf_options,
            pages=pages,
            force_ocr=force_ocr or self.mode_config.get("force_ocr", False),
            acceleration=acceleration,
        )
        return config, None

    def _device_library_for_class(self, page_class: str) -> tuple[str, str]:
        if page_class == "native":
            return "CPU", "poppler.pdftotext"
        if page_class == "hybrid":
            device = "GPU" if is_gpu_mode(self.mode) else "CPU"
            return device, f"poppler.pdftotext+{self._ocr_library()}"
        return self._ocr_device(), self._ocr_library()

    def _ocr_device(self) -> str:
        if is_gpu_mode(self.mode) and self.mode_config.get("use_gpu"):
            return "GPU"
        return "CPU"

    def _ocr_library(self, force_tesseract: bool = False) -> str:
        if force_tesseract:
            return "kreuzberg+tesseract"
        backend = self.mode_config.get("backend", "tesseract")
        if backend == "rapidocr":
            return "rapidocr+onnxruntime-gpu"
        if backend == "paddleocr":
            if self.mode == ProcessingMode.PADDLE_GPU:
                return "kreuzberg+paddleocr+cuda"
            return "kreuzberg+paddleocr"
        return "kreuzberg+tesseract"

    def _init_rapid_ocr(self) -> None:
        """Warm up RapidOCR + onnxruntime-gpu CUDA (ProcessingMode.GPU)."""
        from core.rapid_ocr import get_rapid_ocr_engine
        from utils.ort_runtime import prepare_paddle_gpu_runtime

        if not prepare_paddle_gpu_runtime():
            raise RuntimeError(
                "RapidOCR GPU falhou: onnxruntime-gpu não expõe CUDAExecutionProvider. "
                "Instale com: uv pip install onnxruntime-gpu>=1.27. "
                "No Windows use o modo GPU (RapidOCR); veja GPU_SETUP.md."
            )
        rec_batch = self._adaptive_rec_batch_num()
        logger.info(
            "Carregando RapidOCR (primeiro uso pode baixar os modelos ONNX)..."
        )
        get_rapid_ocr_engine(rec_batch_num=rec_batch)
        logger.info(
            "RapidOCR GPU pronto (PP-OCRv5 latin + onnxruntime-gpu CUDA, "
            "rec_batch_num=%s)",
            rec_batch,
        )

    def _init_paddle_gpu(self) -> None:
        """Ensure Kreuzberg native PaddleOCR runs on CUDA; GPU is mandatory."""
        from utils.ort_runtime import prepare_paddle_gpu_runtime

        if not prepare_paddle_gpu_runtime():
            raise RuntimeError(
                "PaddleOCR GPU falhou: onnxruntime-gpu não expõe CUDAExecutionProvider. "
                "Instale com: uv pip install onnxruntime-gpu>=1.27. "
                "Este modo não cai para CPU."
            )
        ok, probe_exc, probe_cfg = self._probe_kreuzberg_paddle_cuda()
        if ok:
            logger.info(
                "Kreuzberg nativo aceitou PaddleOCR CUDA "
                "(AccelerationConfig provider=cuda device_id=%s)",
                self._cuda_device_id(),
            )
            self._paddle_native_cuda_error = None
            return

        # Require the ort-dynamic wheel (scripts/build_kreuzberg_gpu.sh on Linux).
        self._paddle_native_cuda_error = probe_exc
        raise RuntimeError(
            self._paddle_native_cuda_error_text(probe_exc, probe_cfg)
        ) from probe_exc

    def _probe_kreuzberg_paddle_cuda(
        self,
    ) -> tuple[bool, Optional[BaseException], Optional[object]]:
        """True when Kreuzberg's bundled PaddleOCR accepts AccelerationConfig cuda."""
        global _NATIVE_PADDLE_CUDA_PROBE
        if _NATIVE_PADDLE_CUDA_PROBE is not None:
            return _NATIVE_PADDLE_CUDA_PROBE
        result = self._run_kreuzberg_paddle_cuda_probe()
        _NATIVE_PADDLE_CUDA_PROBE = result
        return result

    def _run_kreuzberg_paddle_cuda_probe(
        self,
    ) -> tuple[bool, Optional[BaseException], Optional[object]]:
        cfg = None
        try:
            from io import BytesIO

            from PIL import Image, ImageDraw

            img = Image.new("RGB", (320, 64), "white")
            ImageDraw.Draw(img).text((8, 20), "PaddleOCR", fill="black")
            buf = BytesIO()
            img.save(buf, format="PNG")
            cfg, _kwargs = self._build_extraction_config(force_ocr=True)
            kreuzberg.extract_bytes_sync(buf.getvalue(), "image/png", config=cfg)
            return True, None, cfg
        except Exception as exc:
            return False, exc, cfg

    def _paddle_native_cuda_error_text(
        self,
        exc: Optional[BaseException],
        probe_cfg=None,
    ) -> str:
        from utils.ort_runtime import ort_runtime_snapshot

        snap = ort_runtime_snapshot()
        acc = getattr(probe_cfg, "acceleration", None) if probe_cfg is not None else None
        ocr = getattr(probe_cfg, "ocr", None) if probe_cfg is not None else None
        paddle = getattr(ocr, "paddle_ocr_config", None) if ocr is not None else None
        kreuzberg_ver = getattr(kreuzberg, "__version__", "desconhecida")
        err_text = str(exc or "")
        bundled_hint = (
            "sim (mensagem típica do wheel com feature ort-bundled)"
            if "not available in the loaded ONNX Runtime" in err_text
            or "ORT_DYLIB_PATH" in err_text
            else "indeterminado — ver traceback"
        )
        lines = [
            "PaddleOCR GPU recusado: o Kreuzberg nativo não aceitou CUDA.",
            "Este modo não usa fallback — corrija o ambiente ou use PaddleOCR CPU / RapidOCR GPU.",
            "",
            f"Exceção: {type(exc).__name__ if exc else 'desconhecida'}: {exc}",
            f"Kreuzberg: {kreuzberg_ver}",
            f"AccelerationConfig.provider: {getattr(acc, 'provider', '-')}",
            f"AccelerationConfig.device_id: {getattr(acc, 'device_id', '-')}",
            f"PaddleOcrConfig.model_tier: {getattr(paddle, 'model_tier', '-')}",
            f"PaddleOcrConfig.padding: {getattr(paddle, 'padding', '-')}",
            f"Python onnxruntime-gpu: {snap.get('onnxruntime_version') or '-'}",
            f"ORT providers: {snap.get('onnxruntime_providers') or '-'}",
            f"ORT_DYLIB_PATH: {snap.get('ORT_DYLIB_PATH') or '-'}",
            f"ORT capi: {snap.get('capi_dir') or '-'}",
            f"ORT CUDA library: {snap.get('cuda_provider_library') or '-'}",
            f"Plataforma: {snap.get('platform') or '-'}",
            f"ORT empacotado no Kreuzberg (ort-bundled): {bundled_hint}",
            "",
            "Requisitos: wheel do Kreuzberg compilado com ort-dynamic "
            "(scripts/build_kreuzberg_gpu.sh no Linux), onnxruntime-gpu instalado "
            "e ORT_DYLIB_PATH configurado antes de importar kreuzberg "
            "(https://docs.kreuzberg.dev/reference/environment-variables/#ort_dylib_path).",
            "No Windows o wheel ort-dynamic ainda não está disponível — use RapidOCR GPU.",
        ]
        return "\n".join(lines)

    def _check_vlm_endpoint(self) -> None:
        """
        Probe the VLM once per run and disable the fallback if it is down.

        Otherwise every page that misses a template pays a failed connection and
        logs the same outage.
        """
        from core.vlm_ocr import reset_vlm_health, vlm_available

        reset_vlm_health()
        if vlm_available(
            base_url=self.vlm_base_url or None,
            model=self.vlm_model or None,
            timeout_s=8.0,
        ):
            return
        self.enable_vlm_fallback = False

    def _cuda_device_id(self) -> int:
        try:
            return int(gpu_detector.device_id)
        except Exception:
            try:
                return int(getattr(self.config, "CUDA_DEVICE_ID", 0) or 0)
            except (TypeError, ValueError):
                return 0

    def _vram_gb(self) -> float:
        try:
            return float(gpu_detector.get_gpu_info().get("vram_gb") or 0)
        except Exception:
            return 0.0

    def _local_vlm_shares_gpu(self) -> bool:
        if not getattr(self, "enable_vlm_fallback", False):
            return False
        url = (getattr(self, "vlm_base_url", "") or "").strip()
        if not url:
            return False
        host = (urlparse(url).hostname or "").lower()
        return host in {"127.0.0.1", "localhost", "::1"}

    def _effective_vram_gb(self) -> float:
        try:
            info = gpu_detector.get_gpu_info()
            total = float(info.get("vram_gb") or 0)
            free = float(info.get("vram_free_gb") or 0)
        except Exception:
            return 0.0
        if total > 0 and free > 0:
            if self._local_vlm_shares_gpu():
                floor = float(getattr(self.config, "VLM_COEXIST_USED_FLOOR_GB", 9.0))
                projected_used = max(total - free, floor)
                return max(0.0, total - projected_used)
            return free
        return total

    def _adaptive_ocr_batch_size(self) -> int:
        configured = int(self.mode_config.get("batch_size") or 1)
        if not is_gpu_mode(self.mode):
            return 1
        budget = self._effective_vram_gb()
        if budget < 5.0:
            return min(configured, 2)
        if budget < 10.0:
            return min(configured, 4)
        return max(1, configured)

    def _adaptive_rec_batch_num(self) -> int:
        configured = int(self.mode_config.get("rec_batch_num") or 6)
        if not self.mode_config.get("use_gpu"):
            return configured
        budget = self._effective_vram_gb()
        if budget < 5.0:
            return min(configured, 4)
        if budget < 10.0:
            return min(configured, 8)
        return configured

    def _try_downgrade_ocr_backend(self, error_text: str, page: int) -> bool:
        err = (error_text or "").lower()
        if self.mode == ProcessingMode.GPU and (
            "rapidocr" in err or "onnxruntime" in err
        ):
            logger.warning(
                "GPU OCR failed on page %s (%s). Falling back to CPU.",
                page,
                error_text,
            )
            self.mode = ProcessingMode.CPU
            self.mode_config = self.config.get_mode_config(ProcessingMode.CPU)
            try:
                ensure_tessdata(
                    self.config.TESSDATA_DIR, self.config.TESSERACT_LANGUAGES
                )
            except Exception:
                pass
            return True
        return False

    @staticmethod
    def _figure_is_native_text_line(img, body: str) -> bool:
        """Imagem desenhada com a altura de uma linha sobre texto nativo."""
        height = getattr(img, "display_height", None) if img is not None else None
        return height is not None and 0 < height <= 28 and len(body) >= 200

    def _figures_already_in_native_text(self, classification, layout) -> bool:
        """True when every content figure sits under text the native layer has."""
        if layout is None:
            return False
        figures = [
            img
            for img in (classification.content_images or [])
            if img.is_content_figure()
        ]
        if not figures:
            return False
        body = (classification.residual_text or "").strip()
        for img in figures:
            if self._figure_is_native_text_line(img, body):
                continue
            if img.y is None:
                return False
            rect = LayoutRect(
                x=float(img.x or 0),
                y=float(img.y),
                width=float(img.display_width or img.width or 0),
                height=float(img.display_height or img.height or 0),
            )
            if rect.width <= 0 or rect.height <= 0:
                return False
            if not native_text_covers_rect(layout, rect):
                return False
        return True

    def _image_info_for_path(self, path: Path, images):
        from core.page_classifier import _image_index_from_name

        idx = _image_index_from_name(path)
        if idx is None:
            return None
        imgs = list(images or [])
        positioned = {
            img.stream_index: img for img in imgs if img.stream_index >= 0
        }
        if positioned:
            return positioned.get(idx)
        by_num = {img.num: img for img in imgs}
        return by_num.get(idx) or by_num.get(idx + 1)

    def _ocr_text_is_usable(self, text: Optional[str]) -> bool:
        """True when OCR has real content beyond PJe stamps / watermarks.

        Photo pages often OCR only ``Fls.``, ``PJe`` and the electronic
        signature line. Counting those as "usable" skipped VLM description
        and left empty MD after stamp cleanup (e.g. fls. 89 and 95).
        """
        residual, _stamp = strip_pje_boilerplate(text or "")
        # Watermark fragments that survive line-oriented strip (e.g. "3i-PJe").
        residual = re.sub(r"(?i)\bPJe\b", " ", residual)
        residual = re.sub(r"(?i)\bFls\.?\s*:?\s*\d+\b", " ", residual)
        residual = re.sub(r"(?i)\bDocumento\s+assinado\b[\s\S]*", " ", residual)
        residual = re.sub(r"\s+", " ", residual).strip()
        min_chars = int(getattr(self.config, "IMAGE_OCR_MIN_CHARS", 40) or 40)
        alnum = sum(1 for c in residual if c.isalnum())
        return alnum >= min_chars

    def _image_description_enabled(self) -> bool:
        if not getattr(self.config, "ENABLE_IMAGE_DESCRIPTION", True):
            return False
        if not self.enable_vlm_fallback:
            return False
        from core.vlm_ocr import supports_image_description

        return supports_image_description(
            base_url=self.vlm_base_url or None,
            model=self.vlm_model or None,
        )

    @staticmethod
    def _has_image_magic(raw: bytes) -> bool:
        return (
            raw.startswith(b"\x89PNG\r\n\x1a\n")
            or raw.startswith(b"\xff\xd8")
            or raw.startswith((b"GIF87a", b"GIF89a"))
            or (len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")
            or raw.startswith((b"II*\x00", b"MM\x00*", b"BM"))
        )

    @staticmethod
    def _bytes_as_png(raw: bytes) -> Optional[bytes]:
        """Ensure PNG bytes for the VLM (drop undecodable binary streams)."""
        if not raw:
            return None
        if raw[:8] == b"\x89PNG\r\n\x1a\n":
            return raw
        try:
            from io import BytesIO

            from PIL import Image

            with Image.open(BytesIO(raw)) as img:
                if img.mode not in ("RGB", "L"):
                    img = img.convert("RGB")
                buf = BytesIO()
                img.save(buf, format="PNG")
                return buf.getvalue()
        except Exception:
            return raw if KreuzbergOCREngine._has_image_magic(raw) else None

    def _structured_form_extracted(
        self, extraction_source: Optional[str], kind: Optional[str]
    ) -> bool:
        """True when a form template or the form VLM already filled the page."""
        if extraction_source == "vlm":
            return True
        if extraction_source == "template" and (
            kind in FORM_KINDS or kind in TEMPLATE_KINDS
        ):
            return True
        return False

    def _describe_image_page_figures(
        self,
        pdf_path: Path,
        classification,
        images_dir: Path,
    ) -> Optional[Dict]:
        """One block per embedded photo when the page has two or more.

        Returns None when extraction fails or fewer than two content figures
        remain, so the caller keeps the single page-raster caption.
        ``images_described`` counts only figures that received a VLM caption.
        """
        try:
            saved = extract_page_images_to_dir(
                pdf_path,
                classification.page,
                images_dir,
                prefix="imgpage",
                skip_logos=True,
                page_images=classification.images,
            )
        except Exception as exc:
            logger.warning(
                "Falha ao extrair imagens da página %s: %s",
                classification.page,
                exc,
            )
            return None

        raw_figures: List[Tuple[int, Path, Any]] = []
        for order, path in enumerate(saved):
            try:
                if path.stat().st_size < 3000:
                    continue
            except OSError:
                continue
            info = self._image_info_for_path(path, classification.images)
            if info is not None and (
                info.is_logo_or_icon() or info.is_banner_or_footer_image()
            ):
                continue
            if info is None or not info.is_content_figure():
                continue
            raw_figures.append((order, path, info))

        if len(raw_figures) < 2:
            return None

        if any(info.y is None for _order, _path, info in raw_figures):
            try:
                page_layouts = load_pdf_layouts_for_pages(
                    pdf_path, [classification.page]
                )
                attach_image_positions(classification.images, page_layouts)
            except Exception:
                logger.debug(
                    "Lazy layout attach skipped page %s", classification.page, exc_info=True
                )

        figures: List[Tuple[float, float, int, Path]] = []
        for order, path, info in raw_figures:
            y = float(info.y) if info.y is not None else 10_000.0
            x = float(info.x) if info.x is not None else 0.0
            figures.append((y, x, order, path))

        figures.sort(key=lambda item: (item[0], item[1], item[2]))
        prepared: List[Dict] = []
        has_tables = False
        for figure_no, (_y, _x, _order, path) in enumerate(figures, start=1):
            ocr_text = ""
            table_mds: List[str] = []
            try:
                ocr_text, _has, _lang, table_mds = self._ocr_image_file(
                    path, prefer_tables=True, dpi_hint=300
                )
            except Exception as exc:
                logger.warning(
                    "OCR da figura falhou na página %s (%s): %s",
                    classification.page,
                    path.name,
                    exc,
                )
                ocr_text = ""
                table_mds = []
            if self._ocr_text_is_usable(ocr_text):
                formatted = format_labor_document(
                    ocr_text,
                    detect_doc_kind_from_text(ocr_text),
                    tables_markdown=table_mds or None,
                )
                if formatted.strip():
                    if table_mds or "|" in formatted:
                        has_tables = True
                    prepared.append(
                        {"kind": "ocr", "text": formatted.strip(), "n": figure_no}
                    )
                    continue
            prepared.append(
                {"kind": "vlm", "path": path, "caption": "", "n": figure_no}
            )

        from core.vlm_ocr import format_image_description_block

        figure_total = len(figures)
        images_described = 0
        for item in prepared:
            if item["kind"] != "vlm":
                continue
            path = item["path"]
            caption = self._maybe_describe_image(
                path,
                page=classification.page,
                label=path.name,
                # k/K is the figure's place in visual order, not only among captions.
                index=item["n"],
                total=figure_total,
            )
            if not caption:
                continue
            item["caption"] = caption
            images_described += 1

        blocks: List[str] = []
        seen = 0
        for item in prepared:
            if item["kind"] == "ocr":
                blocks.append(item["text"])
                continue
            caption = item.get("caption") or ""
            if not caption:
                continue
            seen += 1
            index = seen if images_described >= 2 else None
            formatted = format_image_description_block(caption, index=index)
            if formatted:
                blocks.append(formatted)

        return {
            "text": "\n\n".join(blocks).strip(),
            "images_described": images_described,
            "has_tables": has_tables,
        }

    @staticmethod
    def _cache_put(cache: dict, key: str, value: Any, max_size: int = 512) -> None:
        cache[key] = value
        if isinstance(cache, OrderedDict):
            cache.move_to_end(key)
        while len(cache) > max_size:
            if isinstance(cache, OrderedDict):
                cache.popitem(last=False)
            else:
                cache.pop(next(iter(cache)))

    @staticmethod
    def _looks_like_non_evidentiary_graphic(raw: bytes) -> bool:
        """Skip tiny icons, 1-bit stamps/QR codes/brasões, and wide banners before VLM."""
        if not raw:
            return True
        try:
            from io import BytesIO
            from PIL import Image

            with Image.open(BytesIO(raw)) as img:
                w, h = img.size
                mode = img.mode
        except Exception:
            return False
        if w <= 0 or h <= 0:
            return True
        if max(w, h) <= 150:
            return True
        if mode == "1" and max(w, h) <= 600:
            return True
        if (w / float(h)) >= 4.0 and h <= 250:
            return True
        return False

    def _is_blank_pje_stamp_page(
        self,
        classification,
        raw_text: str,
        ocr_text: str,
    ) -> bool:
        """True for empty PJe cover/separator sheets with only electronic stamp overlay."""
        if getattr(classification, "subtype", "") != "vector_outline":
            return False
        if getattr(classification, "content_images", None):
            return False
        stamp = getattr(classification, "stamp", None)
        has_pje_stamp = bool(
            stamp
            and (
                stamp.signature
                or stamp.document_number
                or (stamp.fls is not None and bool((raw_text or "").strip()))
            )
        )
        return has_pje_stamp and not self._ocr_text_is_usable(ocr_text)

    def _maybe_describe_image(
        self,
        png_or_path: bytes | Path | str,
        *,
        page: int,
        label: str = "",
        index: Optional[int] = None,
        total: Optional[int] = None,
    ) -> Optional[str]:
        """Call Qwen3-VL caption when enabled; return plain description or None."""
        if not self._image_description_enabled():
            return None

        is_file_figure = not isinstance(png_or_path, (bytes, bytearray))
        if not is_file_figure:
            raw = bytes(png_or_path)
        else:
            path = Path(png_or_path)
            try:
                raw = path.read_bytes()
            except OSError as exc:
                logger.warning(
                    "Não foi possível ler figura para descrição (pág. %s, %s): %s",
                    page,
                    label or path.name,
                    exc,
                )
                return None

        if is_file_figure and self._looks_like_non_evidentiary_graphic(raw):
            logger.debug(
                "Página %s: figura ignorada pelo filtro visual pré-VLM (%s)",
                page,
                label or "-",
            )
            return None

        cache = getattr(self, "_vlm_describe_cache", None)
        digest = hashlib.sha256(raw).hexdigest()
        if cache is not None and digest in cache:
            if isinstance(cache, OrderedDict):
                cache.move_to_end(digest)
            logger.debug(
                "Página %s: descrição reutilizada do cache VLM (%s)",
                page,
                label or digest[:8],
            )
            return cache[digest] or None

        png_bytes = self._bytes_as_png(raw)
        if not png_bytes:
            return None

        which = "imagem"
        if index is not None and total:
            which = f"imagem {int(index)}/{int(total)}"
        logger.info(
            "Página %s: descrevendo %s via VLM (%s)%s",
            page,
            which,
            self.vlm_model or "qwen",
            f" — {label}" if label else "",
        )
        try:
            from core.vlm_ocr import describe_image, was_last_describe_ignored

            caption = describe_image(
                png_bytes,
                base_url=self.vlm_base_url or None,
                model=self.vlm_model or None,
            )
            if caption and cache is not None:
                self._cache_put(cache, digest, caption)
            elif caption is None and cache is not None and was_last_describe_ignored():
                self._cache_put(cache, digest, "")
            return caption
        except Exception as exc:
            logger.warning(
                "Descrição de imagem falhou (pág. %s, %s): %s",
                page,
                label or "-",
                exc,
            )
            return None

    def _append_unique_figures(
        self,
        body: str,
        figure_entries: Sequence[Tuple[float, float, str, str]],
    ) -> str:
        parts = [body] if body else []
        for _y, _x, fig, _path in figure_entries:
            if fig and not is_duplicate_figure_text(fig, body):
                parts.append(fig)
        return "\n\n".join(p for p in parts if p).strip()

    def _merge_body_with_figures(
        self,
        body: str,
        layout,
        figure_entries: Sequence[Tuple[float, float, str, str]],
    ) -> str:
        figures = sorted(
            [(y, x, fig) for y, x, fig, _p in figure_entries if fig.strip()],
            key=lambda t: (t[0], t[1]),
        )
        if not figures:
            return body
        if not body:
            return "\n\n".join(fig for _y, _x, fig in figures)

        page_h = float(getattr(layout, "height", 0) or 842)
        lines = body.splitlines()
        n = max(len(lines), 1)

        def line_y(index: int) -> float:
            return page_h * (0.08 + 0.84 * ((index + 0.5) / n))

        parts: List[str] = []
        buf: List[str] = []
        fig_i = 0
        for i, line in enumerate(lines):
            y = line_y(i)
            while fig_i < len(figures) and figures[fig_i][0] <= y:
                if buf:
                    parts.append("\n".join(buf).rstrip())
                    buf = []
                if not is_duplicate_figure_text(figures[fig_i][2], body):
                    parts.append(figures[fig_i][2])
                fig_i += 1
            buf.append(line)
        if buf:
            parts.append("\n".join(buf).rstrip())
        while fig_i < len(figures):
            if not is_duplicate_figure_text(figures[fig_i][2], body):
                parts.append(figures[fig_i][2])
            fig_i += 1
        merged = "\n\n".join(p for p in parts if p and p.strip())
        return re.sub(r"\n{3,}", "\n\n", merged).strip()

    def _render_classified_raster(
        self,
        pdf_path: Path,
        classification,
        images_dir: Path,
        *,
        dpi: Optional[int] = None,
    ) -> Tuple[bytes, Path]:
        dpi = dpi or self._dpi_for_kind(classification.doc_kind, classification.subtype)
        page_index = classification.page - 1
        try:
            png_bytes = kreuzberg.render_pdf_page(str(pdf_path), page_index, dpi=dpi)
        except Exception as exc:
            raise RuntimeError(f"render_pdf_page failed: {exc}") from exc
        raster_path = images_dir / f"raster_page_{classification.page:04d}.png"
        raster_path.write_bytes(png_bytes)
        return png_bytes, raster_path

    def _ocr_result_tuple(self, result) -> Tuple[str, bool, Optional[str], List[str]]:
        text = ""
        if hasattr(result, "content") and result.content:
            text = str(result.content)
        elif hasattr(result, "text"):
            text = str(result.text or "")
        tables = getattr(result, "tables", None) or []
        language = getattr(result, "language", None)
        if language is None and hasattr(result, "metadata"):
            meta = result.metadata
            if isinstance(meta, dict):
                language = meta.get("language")
        table_mds: List[str] = []
        for table in tables:
            md = getattr(table, "markdown", None) or getattr(table, "text", None)
            if md:
                table_mds.append(str(md))
        return text.strip(), bool(tables), language, table_mds

    def _ocr_png_batch(
        self,
        png_list: Sequence[bytes],
        classifications: Sequence,
    ) -> Optional[List[Tuple[str, bool, Optional[str], List[str]]]]:
        if len(png_list) < 2:
            return None
        if self.mode_config.get("backend") == "rapidocr":
            from core.rapid_ocr import ocr_png_batch as rapid_ocr_batch

            return rapid_ocr_batch(
                png_list,
                rec_batch_num=self._adaptive_rec_batch_num(),
            )
        if not hasattr(kreuzberg, "batch_extract_bytes_sync"):
            return None
        prefer_tables = any(
            (c.doc_kind in FORM_KINDS) or c.force_image_ocr for c in classifications
        )
        extraction_config, _extra_kwargs = self._build_extraction_config(
            force_ocr=True,
            prefer_tables=prefer_tables,
        )
        kwargs: dict[str, Any] = {"config": extraction_config}
        mime_types = ["image/png"] * len(png_list)
        try:
            results = kreuzberg.batch_extract_bytes_sync(
                list(png_list), mime_types, **kwargs
            )
        except TypeError:
            try:
                results = kreuzberg.batch_extract_bytes_sync(
                    list(png_list), mime_types, config=extraction_config
                )
            except Exception as exc:
                logger.debug("batch_extract_bytes_sync failed: %s", exc)
                return None
        except Exception as exc:
            logger.debug("batch_extract_bytes_sync failed: %s", exc)
            return None
        if not results or len(results) != len(png_list):
            return None
        return [self._ocr_result_tuple(item) for item in results]

    def _page_raw_text(self, page_texts: Sequence[str], page_num: int) -> str:
        idx = page_num - 1
        if 0 <= idx < len(page_texts):
            return page_texts[idx]
        return ""

    def _can_batch_ocr(self, classifications: Sequence) -> bool:
        """True when several rasters can be OCR'd in one batch call."""
        if len(classifications) < 2:
            return False
        if self.mode_config.get("backend") == "rapidocr":
            return True
        return hasattr(kreuzberg, "batch_extract_bytes_sync")

    def _process_image_page_run(
        self,
        *,
        pdf_path: Path,
        processo: str,
        classifications: Sequence,
        page_texts: Sequence[str],
        images_dir: Path,
        prefetch: ThreadPoolExecutor,
        progress_callback: Optional[ProgressCallback] = None,
        total_pages: int = 0,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[Dict]:
        if self._can_batch_ocr(classifications):
            return self._process_image_page_run_batched(
                pdf_path=pdf_path,
                processo=processo,
                classifications=classifications,
                page_texts=page_texts,
                images_dir=images_dir,
                progress_callback=progress_callback,
                total_pages=total_pages,
                cancel_event=cancel_event,
            )
        return self._process_image_page_run_pipelined(
            pdf_path=pdf_path,
            processo=processo,
            classifications=classifications,
            page_texts=page_texts,
            images_dir=images_dir,
            prefetch=prefetch,
            progress_callback=progress_callback,
            total_pages=total_pages,
            cancel_event=cancel_event,
        )

    def _emit_page_progress(
        self,
        progress_callback: Optional[ProgressCallback],
        page_num: int,
        total_pages: int,
        page_data: Dict,
    ) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(page_num, total_pages, page_data)
        except Exception as cb_exc:
            logger.debug("Progress callback error: %s", cb_exc)

    def _precompute_batch_templates(
        self,
        *,
        classifications: Sequence,
        rendered: Sequence[Tuple[bytes, Path]],
        ocr_results: Optional[Sequence[Tuple[str, bool, Optional[str], List[str]]]],
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[Dict[int, Any], float]:
        """Run CPU Tesseract template extraction concurrently across batched pages."""
        if not self.enable_template_extraction or not ocr_results or len(classifications) < 2:
            return {}, 0.0

        jobs: List[Tuple[int, bytes, Optional[str], str]] = []
        for i, classification in enumerate(classifications):
            png_bytes, _raster_path = rendered[i]
            if not png_bytes:
                continue
            ocr_text, _has, _lang, table_mds = ocr_results[i]
            if not (ocr_text or "").strip() and not table_mds:
                continue
            body = (ocr_text or "").strip() or (classification.residual_text or "").strip()
            kind = refine_kind(classification.doc_kind, body) or detect_doc_kind_from_text(body)
            rejected_identidade = classification.doc_kind == "identidade" and kind is None
            if (
                kind in FORM_KINDS
                or kind in TEMPLATE_KINDS
                or (classification.force_image_ocr and not rejected_identidade)
            ):
                jobs.append((i, png_bytes, kind, body))

        if len(jobs) < 2:
            return {}, 0.0

        tesseract_available()
        configured_workers = int(getattr(self.config, "TEMPLATE_WORKERS", 0) or 0)
        tpl_workers = (
            configured_workers
            if configured_workers > 0
            else max(1, min(len(jobs), (os.cpu_count() or 4) // 4, 6))
        )
        min_fill = float(getattr(self.config, "TEMPLATE_MIN_FILL_RATIO", 0.45))
        include_details = bool(getattr(self.config, "INCLUDE_RAW_OCR_DETAILS", False))

        def _run_one(item: Tuple[int, bytes, Optional[str], str]):
            _idx, pbytes, fkind, ocr_body = item
            return extract_with_template(
                pbytes,
                kind=fkind,
                ocr_text=ocr_body,
                min_fill_ratio=min_fill,
                include_raw_ocr_details=include_details,
            )

        precomputed: Dict[int, Any] = {}
        t_tpl = time.time()
        with ThreadPoolExecutor(max_workers=tpl_workers) as pool:
            futures = [pool.submit(_run_one, item) for item in jobs]
            for (i, _pbytes, _fkind, _body), fut in zip(jobs, futures):
                _check_cancelled(cancel_event)
                try:
                    precomputed[i] = fut.result()
                except Exception:
                    precomputed[i] = None
        return precomputed, time.time() - t_tpl

    def _process_image_page_run_batched(
        self,
        *,
        pdf_path: Path,
        processo: str,
        classifications: Sequence,
        page_texts: Sequence[str],
        images_dir: Path,
        progress_callback: Optional[ProgressCallback] = None,
        total_pages: int = 0,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[Dict]:
        rendered: List[Tuple[bytes, Path]] = []
        render_elapsed: List[float] = []
        render_workers = min(4, max(1, len(classifications)))
        with ThreadPoolExecutor(max_workers=render_workers) as render_pool:
            t_start = time.time()
            futures = [
                render_pool.submit(
                    self._render_classified_raster,
                    pdf_path,
                    classification,
                    images_dir,
                )
                for classification in classifications
            ]
            for fut in futures:
                _check_cancelled(cancel_event)
                t0 = time.time()
                rendered.append(fut.result())
                render_elapsed.append(max(0.0, time.time() - max(t0, t_start)))

        _check_cancelled(cancel_event)
        t_ocr = time.time()
        ocr_results = self._ocr_png_batch(
            [png for png, _path in rendered], classifications
        )
        ocr_elapsed = time.time() - t_ocr
        ocr_share = (
            ocr_elapsed / len(classifications)
            if ocr_results and classifications
            else 0.0
        )

        precomputed, tpl_elapsed = self._precompute_batch_templates(
            classifications=classifications,
            rendered=rendered,
            ocr_results=ocr_results,
            cancel_event=cancel_event,
        )
        tpl_share = (tpl_elapsed / len(precomputed)) if precomputed else 0.0

        pages: List[Dict] = []
        total = total_pages or len(classifications)
        for i, classification in enumerate(classifications):
            _check_cancelled(cancel_event)
            png_bytes, raster_path = rendered[i]
            ocr_tuple = ocr_results[i] if ocr_results else None
            prior = (
                render_elapsed[i]
                + (ocr_share if ocr_tuple is not None else 0.0)
                + (tpl_share if i in precomputed else 0.0)
            )
            page_data = self._process_classified_page(
                pdf_path=pdf_path,
                processo=processo,
                classification=classification,
                raw_text=self._page_raw_text(page_texts, classification.page),
                images_dir=images_dir,
                png_bytes=png_bytes,
                raster_path=raster_path,
                ocr_tuple=ocr_tuple,
                prior_elapsed=prior,
                precomputed_template=precomputed.get(i),
            )
            pages.append(page_data)
            self._emit_page_progress(
                progress_callback, classification.page, total, page_data
            )
        return pages

    def _process_image_page_run_pipelined(
        self,
        *,
        pdf_path: Path,
        processo: str,
        classifications: Sequence,
        page_texts: Sequence[str],
        images_dir: Path,
        prefetch: ThreadPoolExecutor,
        progress_callback: Optional[ProgressCallback] = None,
        total_pages: int = 0,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[Dict]:
        """Rasterize the next page while OCR runs on the current one."""
        pages: List[Dict] = []
        total = total_pages or len(classifications)
        next_future = None
        for i, classification in enumerate(classifications):
            _check_cancelled(cancel_event)
            t_render = time.time()
            if next_future is not None:
                png_bytes, raster_path = next_future.result()
            else:
                png_bytes, raster_path = self._render_classified_raster(
                    pdf_path, classification, images_dir
                )
            render_elapsed = time.time() - t_render

            if i + 1 < len(classifications):
                nxt = classifications[i + 1]
                next_future = prefetch.submit(
                    self._render_classified_raster, pdf_path, nxt, images_dir
                )
            else:
                next_future = None

            page_data = self._process_classified_page(
                pdf_path=pdf_path,
                processo=processo,
                classification=classification,
                raw_text=self._page_raw_text(page_texts, classification.page),
                images_dir=images_dir,
                png_bytes=png_bytes,
                raster_path=raster_path,
                ocr_tuple=None,
                prior_elapsed=render_elapsed,
            )
            pages.append(page_data)
            self._emit_page_progress(
                progress_callback, classification.page, total, page_data
            )
        return pages

    def _signature_lines_from_raw(self, raw_text: str) -> List[str]:
        lines: List[str] = []
        seen = set()
        for match in re.finditer(
            r"(?mi)^\s*(?:PJe['’]?\s+)?(?:Documento\s+)?Assinado eletronicamente por\b.+?$",
            raw_text or "",
        ):
            line = match.group(0).strip()
            if line and line not in seen:
                seen.add(line)
                lines.append(line)
        return lines

    def _calculate_statistics(self, pages: List[Dict], total_time: float) -> Dict:
        total_pages = len(pages)
        native_count = sum(1 for p in pages if p.get("type") == "native")
        hybrid_count = sum(1 for p in pages if p.get("type") == "hybrid")
        image_count = sum(1 for p in pages if p.get("type") == "image_page")
        scanned_count = image_count
        pages_with_tables = sum(1 for p in pages if p.get("has_tables", False))
        ocr_failed = sum(1 for p in pages if p.get("ocr_failed"))
        total_chars = sum(p.get("char_count", 0) for p in pages)
        total_words = sum(p.get("word_count", 0) for p in pages)

        return {
            "total_pages": total_pages,
            "native_pages": native_count,
            "hybrid_pages": hybrid_count,
            "image_pages": image_count,
            "scanned_pages": scanned_count,
            "pages_with_tables": pages_with_tables,
            "ocr_failed_pages": ocr_failed,
            "total_characters": total_chars,
            "total_words": total_words,
            "total_time": round(total_time, 2),
            "avg_time_per_page": round(total_time / total_pages, 2)
            if total_pages
            else 0,
            "processing_speed": (
                f"{total_pages / total_time:.2f} pages/sec"
                if total_time > 0
                else "N/A"
            ),
        }
