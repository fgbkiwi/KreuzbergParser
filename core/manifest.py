"""Manifesto dos autos: índice JSON, página a página, do documento do PJe a que
cada página pertence (ID, tipo e título do SUMÁRIO).

Gravado ao lado do Markdown (`<nome>.manifesto.json`) para que outros programas
saibam onde começam e terminam a petição inicial, a contestação, as atas, os
laudos e os demais documentos, sem reprocessar o PDF.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.pje_sumario import (
    OutlineEntry,
    SumarioEntry,
    _MD_ROW_RE,
    _ROW_RE,
    _SUMARIO_HEADER_RE,
    _SUMARIO_HEADING_RE,
    extract_stamp_document_ids,
    resolve_entry_for_page,
)

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
MIN_MANIFEST_COVERAGE = 0.5
# Uma página com pelo menos este número de linhas de sumário é o próprio SUMÁRIO.
_MIN_SUMARIO_ROWS = 3


def _sumario_row_ids(text: str) -> List[str]:
    """Return 7-hex IDs from plain-text or Markdown SUMÁRIO table rows."""
    raw = text or ""
    ids = [m.group(1).lower() for m in _ROW_RE.finditer(raw)]
    for line in raw.splitlines():
        md = _MD_ROW_RE.match(line)
        if md:
            ids.append(md.group(1).lower())
    return ids


def _is_sumario_page(text: str) -> bool:
    """Return True when the page text looks like a PJe SUMÁRIO index page."""
    return len(_sumario_row_ids(text)) >= _MIN_SUMARIO_ROWS


def _normalize_sumario(
    sumario: Optional[Dict[str, SumarioEntry]],
) -> Dict[str, SumarioEntry]:
    if not sumario:
        return {}
    return {str(k).lower(): v for k, v in sumario.items() if k}


def _normalize_outline(
    outline: Optional[Sequence[Any]],
    max_page: int,
) -> Tuple[
    Dict[int, OutlineEntry],
    Set[int],
    Set[int],
    Dict[str, OutlineEntry],
]:
    """Convert outline entries into page-range lookups and boundary sets."""
    if not outline:
        return {}, set(), set(), {}
    parsed: List[OutlineEntry] = []
    for item in outline:
        if isinstance(item, OutlineEntry):
            parsed.append(item)
        elif isinstance(item, dict):
            parsed.append(OutlineEntry.from_dict(item))
    parsed = [e for e in parsed if e.page >= 1]
    parsed.sort(key=lambda e: e.page)

    by_page: Dict[int, OutlineEntry] = {}
    sumario_pages: Set[int] = set()
    capa_pages: Set[int] = set()
    by_doc_id: Dict[str, OutlineEntry] = {}

    for idx, entry in enumerate(parsed):
        start = entry.page
        if idx + 1 < len(parsed):
            end = max(start, parsed[idx + 1].page - 1)
        else:
            end = max(start, max_page) if max_page >= start else start
        if entry.doc_id and entry.doc_id not in by_doc_id:
            by_doc_id[entry.doc_id.lower()] = entry
        for pnum in range(start, end + 1):
            if entry.is_sumario:
                sumario_pages.add(pnum)
            elif entry.is_capa:
                capa_pages.add(pnum)
            elif entry.doc_id:
                by_page[pnum] = entry
    return by_page, sumario_pages, capa_pages, by_doc_id


def _collect_page_candidate_ids(
    page: Dict[str, Any],
    sumario_norm: Dict[str, SumarioEntry],
) -> List[str]:
    """Collect deduplicated lowercase 7-hex IDs from explicit metadata and text."""
    explicit: List[str] = []
    seen = set()
    for s in page.get("signature_ids") or []:
        if not s:
            continue
        norm = str(s).lower()
        if norm not in seen:
            seen.add(norm)
            explicit.append(norm)

    if explicit and (not sumario_norm or any(cid in sumario_norm for cid in explicit)):
        return explicit

    blob_sources = (
        page.get("signature") or "",
        page.get("pje_stamp") or "",
        "\n".join(page.get("signature_lines") or []),
        page.get("ocr_text") or "",
        page.get("text") or "",
    )
    for src in blob_sources:
        if not src:
            continue
        for doc_id in extract_stamp_document_ids(src):
            norm = doc_id.lower()
            if norm not in seen:
                seen.add(norm)
                explicit.append(norm)
    return explicit


def _is_capa_page(
    idx: int,
    page: Dict[str, Any],
    page_num: Optional[int],
    candidate_ids: Sequence[str],
    outline_capa_pages: Set[int],
) -> bool:
    if page_num is not None and page_num in outline_capa_pages:
        return True
    if idx == 0 and not candidate_ids:
        blob = "\n".join(
            (
                page.get("text") or "",
                page.get("residual_text") or "",
                page.get("pje_stamp") or "",
            )
        )
        if "PAGINA_CAPA_PROCESSO_PJE" in blob.upper():
            return True
    return False


def _detect_sumario_pages(
    pages: Sequence[Dict[str, Any]],
    candidate_ids_list: Sequence[Sequence[str]],
    sumario_norm: Dict[str, SumarioEntry],
    outline_sumario_pages: Set[int],
) -> List[bool]:
    """Identify SUMÁRIO pages accurately, avoiding false positives on data tables."""
    n = len(pages)
    is_sumario = [False] * n
    row_counts = [0] * n
    has_own_sig = [False] * n

    for i, page in enumerate(pages):
        page_num = page.get("page")
        text = page.get("text") or ""
        row_ids = _sumario_row_ids(text)
        row_counts[i] = len(row_ids)
        has_own_sig[i] = bool(
            sumario_norm and any(cid in sumario_norm for cid in candidate_ids_list[i])
        )
        if page_num is not None and page_num in outline_sumario_pages:
            is_sumario[i] = True
            continue
        if has_own_sig[i]:
            continue
        has_heading = bool(_SUMARIO_HEADING_RE.search(text))
        has_header = bool(_SUMARIO_HEADER_RE.search(text))
        if has_heading and len(row_ids) >= 1:
            is_sumario[i] = True
        elif len(row_ids) >= _MIN_SUMARIO_ROWS and (
            not sumario_norm
            or has_header
            or any(rid in sumario_norm for rid in row_ids)
        ):
            is_sumario[i] = True

    # Extend contiguously to trailing SUMÁRIO pages with 1-2 rows.
    for i in range(1, n):
        if not is_sumario[i] and is_sumario[i - 1] and not has_own_sig[i] and row_counts[i] >= 1:
            is_sumario[i] = True

    return is_sumario


def build_manifest(
    result: Dict,
    sumario: Optional[Dict[str, SumarioEntry]] = None,
    outline: Optional[Sequence[Any]] = None,
) -> Dict:
    """Monta o manifesto a partir do resultado de `KreuzbergOCREngine.process_pdf`."""
    sumario_norm = _normalize_sumario(sumario)
    metadata = result.get("metadata", {})
    pages = list(result.get("pages", []))
    n = len(pages)

    max_page = max((int(p.get("page") or 0) for p in pages), default=n)
    raw_outline = outline if outline is not None else result.get("outline")
    (
        outline_by_page,
        outline_sumario_pages,
        outline_capa_pages,
        outline_by_doc_id,
    ) = _normalize_outline(raw_outline, max_page)

    candidate_ids_list: List[List[str]] = [
        _collect_page_candidate_ids(page, sumario_norm) for page in pages
    ]
    is_sumario = _detect_sumario_pages(
        pages, candidate_ids_list, sumario_norm, outline_sumario_pages
    )
    is_capa: List[bool] = [
        (not is_sumario[i])
        and _is_capa_page(
            i, pages[i], pages[i].get("page"), candidate_ids_list[i], outline_capa_pages
        )
        for i in range(n)
    ]

    # Step 1: Direct ID resolution per page.
    resolved_id: List[Optional[str]] = [None] * n
    backward_id: List[Optional[str]] = [None] * n
    forward_id: List[Optional[str]] = [None] * n
    doc_num_to_id: Dict[str, str] = {}

    for i, page in enumerate(pages):
        if is_sumario[i] or is_capa[i]:
            continue
        cids = candidate_ids_list[i]
        if not cids:
            continue
        entry = resolve_entry_for_page(cids, sumario_norm) if sumario_norm else None
        direct = entry.doc_id.lower() if entry else cids[-1].lower()
        resolved_id[i] = direct
        if sumario_norm:
            in_sum = [cid for cid in cids if cid in sumario_norm]
            backward_id[i] = in_sum[0] if in_sum else direct
            forward_id[i] = in_sum[-1] if in_sum else direct
        else:
            backward_id[i] = cids[0].lower()
            forward_id[i] = cids[-1].lower()
        doc_num = (page.get("document_number") or "").strip()
        if doc_num and doc_num not in doc_num_to_id:
            doc_num_to_id[doc_num] = direct

    # Layer 1: Same PJe document_number across pages.
    for i, page in enumerate(pages):
        if is_sumario[i] or is_capa[i] or resolved_id[i] is not None:
            continue
        doc_num = (page.get("document_number") or "").strip()
        if doc_num and doc_num in doc_num_to_id:
            inferred = doc_num_to_id[doc_num]
            resolved_id[i] = inferred
            backward_id[i] = inferred
            forward_id[i] = inferred

    # Layer 2: PDF outline / bookmark ranges (handles unreadable scanned blocks).
    for i, page in enumerate(pages):
        if is_sumario[i] or is_capa[i] or resolved_id[i] is not None:
            continue
        page_num = page.get("page")
        if page_num is not None and page_num in outline_by_page:
            o_doc_id = outline_by_page[page_num].doc_id
            if o_doc_id:
                resolved_id[i] = o_doc_id
                backward_id[i] = o_doc_id
                forward_id[i] = o_doc_id

    # Layer 3: Backward propagation (PJe stamps appear on the last page of each doc).
    next_doc_id: Optional[str] = None
    for i in range(n - 1, -1, -1):
        if is_sumario[i] or is_capa[i]:
            next_doc_id = None
            continue
        if resolved_id[i] is not None:
            next_doc_id = backward_id[i] or resolved_id[i]
        elif next_doc_id is not None:
            resolved_id[i] = next_doc_id

    # Layer 4: Trailing forward propagation for pages left after the last anchor.
    prev_doc_id: Optional[str] = None
    for i in range(n):
        if is_sumario[i] or is_capa[i]:
            prev_doc_id = None
            continue
        if resolved_id[i] is not None:
            prev_doc_id = forward_id[i] or resolved_id[i]
        elif prev_doc_id is not None:
            resolved_id[i] = prev_doc_id

    paginas: List[Dict] = []
    paginas_uteis = 0
    paginas_identificadas = 0
    paginas_com_metadados = 0

    for i, page in enumerate(pages):
        page_num = page.get("page")
        sumario_flag = is_sumario[i]
        doc_id = None if sumario_flag else resolved_id[i]
        entry = sumario_norm.get(doc_id) if (doc_id and sumario_norm) else None
        o_entry = None
        if not sumario_flag:
            if doc_id and doc_id in outline_by_doc_id:
                o_entry = outline_by_doc_id[doc_id]
            elif page_num is not None and page_num in outline_by_page:
                o_entry = outline_by_page[page_num]

        if sumario_flag:
            tipo = None
            titulo = None
            data = None
        else:
            tipo = (
                (entry.tipo if entry else None)
                or (o_entry.tipo if o_entry else None)
                or page.get("sumario_tipo")
                or None
            )
            titulo = (
                (entry.titulo if entry else None)
                or (o_entry.titulo if o_entry else None)
                or page.get("sumario_titulo")
                or None
            )
            data = (
                (entry.data_assinatura if entry else None)
                or (o_entry.data if o_entry else None)
                or None
            )

        if not sumario_flag and not is_capa[i]:
            paginas_uteis += 1
            if doc_id:
                paginas_identificadas += 1
                if tipo or titulo or data:
                    paginas_com_metadados += 1

        paginas.append(
            {
                "pagina": page_num,
                "fls": page.get("fls"),
                "doc_id": doc_id.lower() if doc_id else None,
                "tipo": tipo,
                "titulo": titulo,
                "data": data,
                "classe": page.get("type"),
                "ocr_falhou": bool(page.get("ocr_failed")),
                "sumario": sumario_flag,
            }
        )

    taxa_identificacao = (
        round(paginas_identificadas / paginas_uteis, 4) if paginas_uteis > 0 else 1.0
    )

    return {
        "versao": MANIFEST_VERSION,
        "arquivo": metadata.get("filename"),
        "processo": metadata.get("processo"),
        "total_paginas": len(paginas),
        "documentos_no_sumario": len(sumario_norm),
        "cobertura": {
            "paginas_uteis": paginas_uteis,
            "paginas_identificadas": paginas_identificadas,
            "paginas_com_metadados": paginas_com_metadados,
            "taxa_identificacao": taxa_identificacao,
        },
        "paginas": paginas,
    }


def manifest_path_for(markdown_path: str | Path) -> Path:
    """Return the companion `.manifesto.json` path for a Markdown output file."""
    return Path(markdown_path).with_suffix(".manifesto.json")


def write_manifest(
    result: Dict,
    markdown_path: str | Path,
    sumario: Optional[Dict[str, SumarioEntry]] = None,
    outline: Optional[Sequence[Any]] = None,
) -> Path:
    """Build and write the companion `.manifesto.json` file next to `markdown_path`."""
    manifest = build_manifest(result, sumario, outline=outline)
    path = manifest_path_for(markdown_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    cobertura = manifest.get("cobertura") or {}
    uteis = int(cobertura.get("paginas_uteis") or 0)
    taxa = float(cobertura.get("taxa_identificacao") or 0.0)
    if uteis > 0 and taxa < MIN_MANIFEST_COVERAGE:
        logger.warning(
            "Baixa cobertura no manifesto (%s): %s/%s páginas úteis identificadas (%.1f%%).",
            path.name,
            cobertura.get("paginas_identificadas", 0),
            uteis,
            taxa * 100.0,
        )
    return path
