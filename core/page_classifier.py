"""
Page classifier for PJe PDFs.

Strips electronic stamps (Fls., assinatura, Unico overlay, validation URLs)
so residual native text can be measured, then combines that with pdfimages
geometry to label pages as native / hybrid / image_page.
"""
from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from utils.poppler import poppler_tool, subprocess_kwargs

logger = logging.getLogger(__name__)

# CNJ process number: NNNNNNN-DD.AAAA.J.TR.OOOO
CNJ_PROCESS_RE = re.compile(r"\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}")

# A4 at 72 DPI (PDF user space points ≈ pixels at 72dpi)
A4_WIDTH_PX = 595.0
A4_HEIGHT_PX = 842.0
A4_AREA = A4_WIDTH_PX * A4_HEIGHT_PX

# Heuristic image sizes (pixels of embedded image, not coverage/A4_72)
PRINT_MIN_ASPECT = 1.6  # height/width for tall screenshots
PRINT_MIN_HEIGHT = 900
GOVBR_STRIP_MAX_HEIGHT = 220
GOVBR_STRIP_MIN_WIDTH = 600
GOVBR_MIN_STRIPS = 3

# Full-page scan: large width AND height (real raster), not letterhead strips
A4_SCAN_MIN_WIDTH = 1500
A4_SCAN_MIN_HEIGHT = 2000
# Letterhead / office banner: wide but short (intrinsic pixels)
LETTERHEAD_MIN_WIDTH = 600
LETTERHEAD_MAX_HEIGHT = 400
LETTERHEAD_TOP_RATIO = 0.18
FOOTER_BOTTOM_RATIO = 0.15
BANNER_MAX_HEIGHT_RATIO = 0.22
# Tiny PJe icon / QR-ish logos
LOGO_MAX_SIDE = 120
LOGO_MAX_AREA = 25_000
# Meaningful content figure (screenshots, petition frames)
MEDIUM_FIGURE_MIN_AREA = 40_000
MEDIUM_FIGURE_MIN_HEIGHT = 200
# Scan bitonal de página inteira com fluxo comprimido minúsculo: página em
# branco (o PJe grava um CCITT vazio atrás do carimbo). Página com texto
# esparso já passa de ~1,5 KB; o corte fica no aglomerado das páginas vazias.
BLANK_PAGE_MAX_BYTES = 1024
# Scan bitonal esparso (poucas linhas): se o pdftotext já trouxe o mesmo
# conteúdo, o OCR só repetiria. Acima disso a página pode ter corpo real
# mesmo com um residual limpo só de cabeçalho.
SPARSE_SCAN_MAX_BYTES = 8192


@dataclass
class PageImageInfo:
    page: int
    num: int
    img_type: str
    width: int
    height: int
    encoding: str
    object_id: str = ""
    bpc: int = 8
    compressed_bytes: Optional[int] = None
    # Posição do arquivo extraído pelo pdfimages (inclui máscaras). -1 = desconhecida.
    stream_index: int = -1
    x_ppi: Optional[float] = None
    y_ppi: Optional[float] = None
    is_repeated_chrome: bool = False
    in_govbr_stack: bool = False
    x: Optional[float] = None
    y: Optional[float] = None
    display_width: Optional[float] = None
    display_height: Optional[float] = None
    page_width: Optional[float] = None
    page_height: Optional[float] = None

    @property
    def est_display_width_pt(self) -> Optional[float]:
        if self.display_width and self.display_width > 0:
            return float(self.display_width)
        if self.x_ppi and self.x_ppi > 0 and self.width > 0:
            return (float(self.width) * 72.0) / float(self.x_ppi)
        return None

    @property
    def est_display_height_pt(self) -> Optional[float]:
        if self.display_height and self.display_height > 0:
            return float(self.display_height)
        if self.y_ppi and self.y_ppi > 0 and self.height > 0:
            return (float(self.height) * 72.0) / float(self.y_ppi)
        return None

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def coverage(self) -> float:
        if A4_AREA <= 0:
            return 0.0
        return self.area / A4_AREA

    @property
    def aspect_hw(self) -> float:
        if self.width <= 0:
            return 0.0
        return self.height / float(self.width)

    def is_logo_or_icon(self) -> bool:
        if max(self.width, self.height) <= LOGO_MAX_SIDE and self.area <= LOGO_MAX_AREA:
            return True
        # Soft square stamps ~87x87
        if self.width <= 150 and self.height <= 150:
            return True
        dw = self.est_display_width_pt
        dh = self.est_display_height_pt
        if dw is not None and dh is not None:
            if max(dw, dh) <= 105.0 and (dw * dh) <= 8500.0:
                return True
        return False

    def is_letterhead_strip(self) -> bool:
        # Conservative intrinsic check (pdfimages pixels, no page position).
        return (
            self.width >= 1200
            and self.height <= LETTERHEAD_MAX_HEIGHT
            and self.width > self.height * 2.5
        )

    def _height_ratio(self) -> float:
        h = self.display_height if self.display_height else float(self.height)
        page_h = self.page_height or A4_HEIGHT_PX
        if page_h <= 0:
            return 0.0
        return h / page_h

    def _width_ratio(self) -> float:
        w = self.display_width if self.display_width else float(self.width)
        page_w = self.page_width or A4_WIDTH_PX
        if page_w <= 0:
            return 0.0
        return w / page_w

    def is_govbr_strip(self) -> bool:
        return (
            self.width >= GOVBR_STRIP_MIN_WIDTH
            and self.height <= GOVBR_STRIP_MAX_HEIGHT
            and self.width > self.height * 2
        )

    def is_header_banner(self) -> bool:
        if self.in_govbr_stack:
            return False
        if self.y is not None and self.page_height:
            top = self.y / self.page_height
            wide = self._width_ratio() >= 0.45 or (
                (self.display_width or self.width)
                > (self.display_height or self.height or 1) * 2.0
            )
            return (
                top <= LETTERHEAD_TOP_RATIO
                and self._height_ratio() <= BANNER_MAX_HEIGHT_RATIO
                and wide
            )
        return self.is_letterhead_strip()

    def is_footer_banner(self) -> bool:
        if self.in_govbr_stack:
            return False
        if self.y is None or not self.page_height:
            return False
        h = self.display_height if self.display_height else float(self.height)
        bottom = (self.y + h) / self.page_height
        return bottom >= (1.0 - FOOTER_BOTTOM_RATIO) and self._height_ratio() <= 0.18

    def is_banner_or_footer_image(self) -> bool:
        return self.is_header_banner() or self.is_footer_banner()

    def is_full_page_scan(self) -> bool:
        return self.width >= A4_SCAN_MIN_WIDTH and self.height >= A4_SCAN_MIN_HEIGHT

    def is_blank_page_image(self) -> bool:
        """Scan bitonal de página inteira com fluxo minúsculo: página vazia."""
        if self.bpc != 1 or not self.is_full_page_scan():
            return False
        size = self.compressed_bytes
        return size is not None and 0 <= size <= BLANK_PAGE_MAX_BYTES

    def is_sparse_full_page_scan(self) -> bool:
        """Scan bitonal de página inteira com pouco conteúdo (algumas linhas)."""
        if self.bpc != 1 or not self.is_full_page_scan():
            return False
        size = self.compressed_bytes
        return (
            size is not None
            and BLANK_PAGE_MAX_BYTES < size <= SPARSE_SCAN_MAX_BYTES
        )

    def is_text_line_slice(self) -> bool:
        """Uma linha de texto gravada como JPEG (marca d'água / exportação).

        Não é cartão nem foto: a faixa do gov.br passa de ~50 px de altura.
        """
        return (
            self.width >= 600
            and 0 < self.height <= 48
            and self.width > self.height * 8
        )

    def is_content_figure(self) -> bool:
        if self.is_repeated_chrome:
            return False
        if self.is_logo_or_icon():
            return False
        if self.in_govbr_stack:
            return True
        if self.is_banner_or_footer_image():
            return False
        if self.is_full_page_scan():
            return True
        if self.area >= MEDIUM_FIGURE_MIN_AREA and self.height >= MEDIUM_FIGURE_MIN_HEIGHT:
            return True
        # Tall phone screenshots
        if self.height >= PRINT_MIN_HEIGHT and self.aspect_hw >= PRINT_MIN_ASPECT:
            return True
        return False


@dataclass
class PJeStampMeta:
    fls: Optional[int] = None
    signature: Optional[str] = None
    signature_ids: List[str] = field(default_factory=list)
    stamp_document_ids: List[str] = field(default_factory=list)
    validation_url: Optional[str] = None
    document_number: Optional[str] = None
    process_number: Optional[str] = None
    raw_stamp: str = ""


@dataclass
class PageClassification:
    page: int
    page_class: str  # native | hybrid | image_page
    subtype: str
    residual_chars: int
    raw_chars: int
    max_image_coverage: float
    image_count: int
    strip_count: int
    stamp: PJeStampMeta = field(default_factory=PJeStampMeta)
    residual_text: str = ""
    images: List[PageImageInfo] = field(default_factory=list)
    content_images: List[PageImageInfo] = field(default_factory=list)
    force_image_ocr: bool = False
    doc_kind: Optional[str] = None
    sumario_tipo: Optional[str] = None
    sumario_titulo: Optional[str] = None
    # Intimação, despacho, decisão e sentença: não entram no corte de timbre.
    letterhead_exempt: bool = False


# ---------------------------------------------------------------------------
# PJe / Unico boilerplate stripping
# ---------------------------------------------------------------------------

# One or more folio numbers: "Fls.: 107", "Fls.: 2 107", "Fls.: 10Fls.: 115"
_FLS_RE = re.compile(r"(?mi)^\s*Fls\.?\s*:\s*(\d+)(?:\s+(\d+))?\s*$")
_FLS_ANY_RE = re.compile(r"(?i)F[il1]s\.?\s*:\s*(\d+)")


def expand_stacked_fls(numbers: Sequence[int]) -> List[int]:
    """
    Split PJe dual overlays concatenated by pdftotext (2 + 107 → 2107).

    Document folio is 1–2 digits; process folio is the remainder (3+ digits).
    """
    expanded: List[int] = []
    for raw in numbers:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value <= 0:
            continue
        text = str(value)
        split = False
        if 4 <= len(text) <= 6:
            for left_len in (1, 2):
                if len(text) - left_len < 3:
                    continue
                left = int(text[:left_len])
                right = int(text[left_len:])
                if 1 <= left <= 40 and 50 <= right <= 9999 and right > left:
                    expanded.extend([left, right])
                    split = True
                    break
        if not split:
            expanded.append(value)
    return expanded


def collect_fls_numbers(text: str) -> List[int]:
    """All Fls. numbers on a page, including stacked dual overlays."""
    sanitized = (text or "").replace("\u00a0", " ")
    found: List[int] = []
    for match in _FLS_ANY_RE.finditer(sanitized):
        try:
            found.append(int(match.group(1)))
        except ValueError:
            continue
    for match in _FLS_RE.finditer(sanitized):
        if match.group(2):
            try:
                found.append(int(match.group(2)))
            except ValueError:
                pass
    return expand_stacked_fls(found)


def prefer_process_folio(numbers: Sequence[int]) -> Optional[int]:
    """Prefer the process folio when a document folio is also present."""
    values = [int(n) for n in numbers if n]
    if not values:
        return None
    return max(values)
_SIGNATURE_RE = re.compile(
    r"(?mi)^\s*Documento assinado eletronicamente por .+?(?:\n|$)",
)
_ANY_SIGNATURE_LINE_RE = re.compile(
    r"(?mi)^\s*(?:PJe['’]?\s+)?(?:Documento\s+)?Assinado eletronicamente por\b.+?(?:\n|$)",
)
_DIGITALLY_SIGNED_RE = re.compile(
    r"(?mi)^\s*Digitally signed by .+?(?:\n|$)",
)
_UNICO_SIGN_RE = re.compile(
    r"(?mi)^\s*unico\s*\|\s*sign.*?(?:\n|$)",
)
_UNICO_DATE_RE = re.compile(r"(?mi)^\s*Date:\s*.+$")
_UNICO_REASON_RE = re.compile(r"(?mi)^\s*Reason:\s*.+$")
_UNICO_LOCATION_RE = re.compile(r"(?mi)^\s*Location:\s*.*$")
_UNICO_CODIGO_RE = re.compile(
    r"(?mi)^\s*(?:unico\s*\|\s*sign\s*-?\s*)?C[oó]digo do documento\s*:.*$"
)
_UNICO_PAGINA_RE = re.compile(r"(?mi)^\s*P[aá]gina\s+\d+\s*$")
_PJE_URL_RE = re.compile(
    r"(?mi)^\s*https?://[^\s]*pje[^\s]*\.jus\.br\S*\s*$",
)
_DOC_NUMBER_RE = re.compile(
    r"(?mi)^\s*N[uú]mero do documento\s*:\s*\S+\s*$",
)
_PROC_NUMBER_LINE_RE = re.compile(
    r"(?mi)^\s*N[uú]mero do processo\s*:\s*\S+\s*$",
)
_PJE_FOOTER_BITS_RE = re.compile(
    r"(?mi)^\s*(?:PJe\s*-\s*\d|PROCESSO JUDICIAL ELETR[OÔ]NICO).*$",
)
_SERPRO_LINE_RE = re.compile(
    r"(?mi)^\s*(?:OBSERVA[CÇ][OÕ]ES|Assinador Serpro|Medida Provis[oó]ria).*$"
)


def extract_cnj_process_number(
    *sources: Optional[str],
    pdf_path: Optional[Path] = None,
) -> Optional[str]:
    """Extract CNJ process number from filename, metadata, or free text."""
    candidates: List[str] = [str(source) for source in sources if source]
    if pdf_path is not None:
        p = Path(pdf_path)
        candidates.extend((p.stem, p.name))

    for text in candidates:
        match = CNJ_PROCESS_RE.search(text)
        if match:
            return match.group(0)

    if pdf_path is not None:
        fields = _pdf_info_fields(Path(pdf_path), ("Title", "Subject"))
        for key in ("Title", "Subject"):
            val = fields.get(key)
            if not val:
                continue
            match = CNJ_PROCESS_RE.search(val)
            if match:
                return match.group(0)
    return None


def _pdf_info_fields(pdf_path: Path, fields: Sequence[str]) -> Dict[str, str]:
    pdfinfo = poppler_tool("pdfinfo")
    if pdfinfo is None:
        return {}
    try:
        output = subprocess.check_output(
            [pdfinfo, str(pdf_path)],
            stderr=subprocess.DEVNULL,
            **subprocess_kwargs(text=True),
        )
    except (subprocess.CalledProcessError, OSError, UnicodeError):
        return {}
    wanted = {f"{field}:" for field in fields}
    found: Dict[str, str] = {}
    for line in output.splitlines():
        for prefix in wanted:
            if line.startswith(prefix):
                found[prefix[:-1]] = line.split(":", 1)[1].strip()
    return found


def _pdf_info_field(pdf_path: Path, field: str) -> Optional[str]:
    return _pdf_info_fields(pdf_path, (field,)).get(field)


def extract_pje_stamp(text: str) -> PJeStampMeta:
    """Parse Fls. / signature / validation metadata from page text."""
    from core.pje_sumario import extract_signature_ids, extract_stamp_document_ids

    sanitized = (text or "").replace("\u00a0", " ")
    stamp = PJeStampMeta()

    stamp.fls = prefer_process_folio(collect_fls_numbers(sanitized))

    sig_match = _SIGNATURE_RE.search(sanitized) or _ANY_SIGNATURE_LINE_RE.search(sanitized)
    if sig_match:
        stamp.signature = sig_match.group(0).strip()

    stamp.signature_ids = extract_signature_ids(sanitized)
    stamp.stamp_document_ids = extract_stamp_document_ids(sanitized)

    url_match = re.search(r"(?i)https?://[^\s]*pje[^\s]*\.jus\.br\S*", sanitized)
    if url_match:
        stamp.validation_url = url_match.group(0).rstrip(".,;)")

    doc_match = re.search(
        r"(?mi)N[uú]mero do documento\s*:\s*(\S+)",
        sanitized,
    )
    if doc_match:
        stamp.document_number = doc_match.group(1).strip()

    proc_match = re.search(
        r"(?mi)N[uú]mero do processo\s*:\s*(\S+)",
        sanitized,
    )
    if proc_match:
        stamp.process_number = proc_match.group(1).strip()
    else:
        cnj = CNJ_PROCESS_RE.search(sanitized)
        if cnj:
            stamp.process_number = cnj.group(0)

    stamp_parts = []
    if stamp.fls is not None:
        stamp_parts.append(f"Fls.: {stamp.fls}")
    if stamp.signature:
        stamp_parts.append(stamp.signature)
    if stamp.validation_url:
        stamp_parts.append(stamp.validation_url)
    if stamp.document_number:
        stamp_parts.append(f"Número do documento: {stamp.document_number}")
    if stamp.process_number:
        stamp_parts.append(f"Número do processo: {stamp.process_number}")
    stamp.raw_stamp = "\n".join(stamp_parts)
    return stamp


def strip_pje_boilerplate(text: str) -> Tuple[str, PJeStampMeta]:
    """Remove PJe + Unico stamp lines; return residual text and stamp metadata."""
    stamp = extract_pje_stamp(text or "")
    sanitized = (text or "").replace("\u00a0", " ")

    cleaned = _FLS_RE.sub("", sanitized)
    cleaned = _FLS_ANY_RE.sub("", cleaned)
    cleaned = _SIGNATURE_RE.sub("", cleaned)
    cleaned = _DIGITALLY_SIGNED_RE.sub("", cleaned)
    cleaned = _UNICO_SIGN_RE.sub("", cleaned)
    cleaned = _UNICO_DATE_RE.sub("", cleaned)
    cleaned = _UNICO_REASON_RE.sub("", cleaned)
    cleaned = _UNICO_LOCATION_RE.sub("", cleaned)
    cleaned = _UNICO_CODIGO_RE.sub("", cleaned)
    cleaned = _UNICO_PAGINA_RE.sub("", cleaned)
    cleaned = _PJE_URL_RE.sub("", cleaned)
    cleaned = _DOC_NUMBER_RE.sub("", cleaned)
    cleaned = _PROC_NUMBER_LINE_RE.sub("", cleaned)
    cleaned = _PJE_FOOTER_BITS_RE.sub("", cleaned)
    cleaned = _SERPRO_LINE_RE.sub("", cleaned)
    # Inline validation URLs
    cleaned = re.sub(r"(?i)https?://[^\s]*pje[^\s]*\.jus\.br\S*", "", cleaned)
    # Office letterhead URL often alone on a line
    cleaned = re.sub(
        r"(?mi)^\s*www\.[^\s]+\s*(?:AM\s*\|.*)?\s*$",
        "",
        cleaned,
    )

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, stamp


def residual_is_overlay_only(residual_text: str, min_chars: int = 200) -> bool:
    """True when leftover text is too short / only certificate fluff."""
    text = (residual_text or "").strip()
    if len(text) < min_chars:
        return True
    # Mostly date/reason remnants that escaped strip
    low = text.lower()
    fluff = ("date:", "reason:", "location:", "este material foi criado", "página ")
    non_fluff = [
        ln for ln in text.splitlines()
        if ln.strip() and not any(f in ln.lower() for f in fluff)
    ]
    joined = "\n".join(non_fluff).strip()
    return len(joined) < min_chars


# Real words (4+ letters). Used to reject encoding soup / vector-outline garbage.
_RESIDUAL_WORD_RE = re.compile(r"[A-Za-zÀ-ÿÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç]{4,}")

# Common PT / labor-law tokens that strongly signal a usable text layer.
_RESIDUAL_PT_HINTS = (
    "parágrafo",
    "paragrafo",
    "cláusula",
    "clausula",
    "empregado",
    "empresa",
    "trabalho",
    "convenção",
    "convencao",
    "contrato",
    "artigo",
    "salário",
    "salario",
    "hora",
    "sindicato",
    "fgts",
    "clt",
    "rescisão",
    "rescisao",
    "petição",
    "peticao",
    "contestação",
    "contestacao",
    "réplica",
    "replica",
    "intimação",
    "intimacao",
    "despacho",
    "audiência",
    "audiencia",
    "testemunha",
    "número",
    "numero",
    "registro",
)


_SPARSE_RESIDUAL_FLUFF_RE = re.compile(
    r"(?is)(?:Assinado eletronicamente por:.*?(?=\n\n|\Z)"
    r"|https?://\S+"
    r"|Número do (?:processo|documento)\s*:.*"
    r"|\bID\.\s*\S+\s*-\s*Pág\.\s*\d+)"
)


def residual_has_clean_content(residual_text: str, *, min_alnum: int = 12) -> bool:
    """True when residual (beyond PJe fluff) looks like real text, not soup."""
    text = _SPARSE_RESIDUAL_FLUFF_RE.sub(" ", residual_text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return False
    alnum = sum(1 for c in text if c.isalnum())
    if alnum < min_alnum:
        return False
    nonspace = sum(1 for c in text if not c.isspace())
    if nonspace == 0 or (alnum / nonspace) < 0.70:
        return False
    weird = sum(
        1
        for c in text
        if not (c.isalnum() or c.isspace() or c in "./\\-–—ºª°,;:()[]'")
    )
    if weird / max(1, len(text)) > 0.12:
        return False
    if re.search(r"[A-Za-zÀ-ÿ]{3,}", text):
        return True
    return bool(re.search(r"\d{5,}", text))


def residual_covers_sparse_scan(
    residual_text: str,
    content_images: Sequence[PageImageInfo],
) -> bool:
    """True when every content figure is a sparse scan already in the text layer."""
    if not content_images:
        return False
    if not all(img.is_sparse_full_page_scan() for img in content_images):
        return False
    if not residual_has_clean_content(residual_text):
        return False
    # Evita cabeçalho limpo ("PODER JUDICIÁRIO…") sobre scan com corpo real:
    # o residual precisa ser plausível para o tamanho comprimido da imagem.
    cleaned = _SPARSE_RESIDUAL_FLUFF_RE.sub(" ", residual_text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    alnum = sum(1 for c in cleaned if c.isalnum())
    max_size = max(int(img.compressed_bytes or 0) for img in content_images)
    min_alnum = max(12, (max_size - BLANK_PAGE_MAX_BYTES) // 120)
    return alnum >= min_alnum


_CORRUPTED_OCR_NOISE_CHARS = set("^~«»¬¦¤¢£¥•■□◆")


def embedded_ocr_is_corrupted(raw_text: str, residual_text: str) -> bool:
    """Detect broken legacy OCR layers over full-page scans (space explosion / char soup)."""
    raw = raw_text or ""
    if len(raw) >= 12_000 and (raw.count(" ") / len(raw)) >= 0.78:
        return True

    res = residual_text or ""
    tokens = res.split()
    if len(tokens) >= 40:
        short_ratio = sum(1 for tok in tokens if len(tok) <= 2) / len(tokens)
        word4_ratio = (
            sum(1 for tok in tokens if len(tok) >= 4 and tok.isalpha()) / len(tokens)
        )
        if short_ratio >= 0.55 and word4_ratio < 0.25:
            return True

    nonspace = sum(1 for c in res if not c.isspace())
    if nonspace >= 80:
        noise = sum(1 for c in res if c in _CORRUPTED_OCR_NOISE_CHARS)
        if (noise / nonspace) >= 0.03:
            return True
    return False


def mark_repeated_images(
    images: Sequence[PageImageInfo],
    *,
    min_pages: int = 3,
    max_compressed_bytes: int = 150_000,
) -> int:
    """Flag non-full-page images repeating across >= min_pages as chrome/watermarks."""
    obj_pages: Dict[Tuple[str, int, int], set[int]] = {}
    sig_pages: Dict[Tuple[int, int, Optional[int], str, int], set[int]] = {}

    candidates: List[PageImageInfo] = []
    for img in images:
        if img.is_full_page_scan():
            continue
        if img.compressed_bytes is not None and img.compressed_bytes > max_compressed_bytes:
            continue
        candidates.append(img)
        if img.object_id and img.object_id != "-":
            obj_pages.setdefault((img.object_id, img.width, img.height), set()).add(
                img.page
            )
        if img.compressed_bytes is not None:
            sig_pages.setdefault(
                (img.width, img.height, img.compressed_bytes, img.encoding, img.bpc),
                set(),
            ).add(img.page)

    repeated_objs = {k for k, pgs in obj_pages.items() if len(pgs) >= min_pages}
    repeated_sigs = {k for k, pgs in sig_pages.items() if len(pgs) >= min_pages}
    marked = 0
    for img in candidates:
        obj_key = (img.object_id, img.width, img.height)
        sig_key = (img.width, img.height, img.compressed_bytes, img.encoding, img.bpc)
        if (img.object_id and obj_key in repeated_objs) or (
            img.compressed_bytes is not None and sig_key in repeated_sigs
        ):
            if not img.is_repeated_chrome:
                img.is_repeated_chrome = True
                marked += 1
    return marked


def residual_text_is_usable(residual_text: str, min_chars: int = 200) -> bool:
    """
    True when pdftotext residual looks like real document text.

    Rejects short overlay-only leftovers and long garbage layers (broken
    encodings / vector outlines that yield symbol soup with few real words).
    """
    text = (residual_text or "").strip()
    if residual_is_overlay_only(text, min_chars):
        return False

    words = _RESIDUAL_WORD_RE.findall(text)
    if len(words) < 20:
        return False

    letters = sum(1 for c in text if c.isalpha())
    nonspace = sum(1 for c in text if not c.isspace())
    if nonspace == 0 or (letters / nonspace) < 0.45:
        return False

    # Control chars (other than whitespace) indicate a broken text layer.
    controls = sum(1 for c in text if ord(c) < 32 and c not in "\n\r\t")
    if controls > 20:
        return False

    low = text.lower()
    if any(hint in low for hint in _RESIDUAL_PT_HINTS):
        return True
    return len(words) >= 40


# ---------------------------------------------------------------------------
# pdfimages -list
# ---------------------------------------------------------------------------

def pdfimages_available() -> bool:
    return poppler_tool("pdfimages") is not None


def _parse_size_token(token: str) -> Optional[int]:
    """`296B` / `94.0K` / `1.5M` → bytes. `-` e lixo viram None."""
    raw = (token or "").strip()
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([BKM])", raw, flags=re.IGNORECASE)
    if not match:
        return None
    value = float(match.group(1))
    scale = {"B": 1, "K": 1024, "M": 1024 * 1024}[match.group(2).upper()]
    return int(value * scale)


def list_pdf_images(pdf_path: str | Path) -> List[PageImageInfo]:
    """Parse `pdfimages -list` into PageImageInfo rows (skips soft masks)."""
    pdf_path = Path(pdf_path)
    pdfimages = poppler_tool("pdfimages")
    if pdfimages is None:
        logger.warning("pdfimages not available; image coverage will be zero")
        return []

    try:
        output = subprocess.check_output(
            [pdfimages, "-list", str(pdf_path)],
            stderr=subprocess.DEVNULL,
            **subprocess_kwargs(text=True),
        )
    except (subprocess.CalledProcessError, OSError, UnicodeError) as exc:
        logger.warning("pdfimages -list failed for %s: %s", pdf_path.name, exc)
        return []

    images: List[PageImageInfo] = []
    current_page: Optional[int] = None
    row_in_page = 0
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("page") or stripped.startswith("-"):
            continue
        parts = stripped.split()
        if len(parts) < 10:
            continue
        try:
            page = int(parts[0])
            num = int(parts[1])
            img_type = parts[2].lower()
            width = int(parts[3])
            height = int(parts[4])
            bpc = int(parts[7]) if len(parts) > 7 else 0
            encoding = parts[8].lower() if len(parts) > 8 else ""
            object_id = parts[10] if len(parts) > 10 else ""
        except (ValueError, IndexError):
            continue

        if page != current_page:
            current_page = page
            row_in_page = 0
        stream_index = row_in_page
        row_in_page += 1
        # Máscaras e stencils viram arquivo na extração, mas não são conteúdo.
        if img_type in {"smask", "mask", "stencil"}:
            continue

        compressed = None
        if parts[-1].endswith("%") or parts[-1] == "-":
            compressed = _parse_size_token(parts[-2])

        x_ppi = None
        y_ppi = None
        if len(parts) >= 14:
            for idx_col, setter in ((12, "x"), (13, "y")):
                try:
                    val = float(parts[idx_col])
                    if val > 0:
                        if setter == "x":
                            x_ppi = val
                        else:
                            y_ppi = val
                except ValueError:
                    pass

        images.append(
            PageImageInfo(
                page=page,
                num=num,
                img_type=img_type,
                width=width,
                height=height,
                encoding=encoding,
                object_id=object_id,
                bpc=bpc,
                compressed_bytes=compressed,
                stream_index=stream_index,
                x_ppi=x_ppi,
                y_ppi=y_ppi,
            )
        )
    return images


def _image_index_from_name(path: Path) -> Optional[int]:
    match = re.search(r"-(\d+)$", path.stem)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _file_looks_like_logo(path: Path) -> bool:
    """True for social-icon / stamp sized files when pdfimages metadata is missing."""
    try:
        from PIL import Image

        with Image.open(path) as img:
            width, height = img.size
        if max(width, height) <= LOGO_MAX_SIDE and width * height <= LOGO_MAX_AREA:
            return True
        if width <= 150 and height <= 150:
            return True
    except Exception:
        if path.stat().st_size < 4000:
            return True
    return False


def extract_page_images_to_dir(
    pdf_path: str | Path,
    page_num: int,
    output_dir: Path,
    prefix: str = "page",
    *,
    skip_logos: bool = True,
    page_images: Optional[Sequence[PageImageInfo]] = None,
) -> List[Path]:
    """
    Extract embedded images for one physical page into output_dir.

    When skip_logos=True, drops tiny decorative icons and banner/footer images.
    """
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdfimages = poppler_tool("pdfimages")
    if pdfimages is None:
        return []

    root = output_dir / f"{prefix}_{page_num:04d}"
    try:
        subprocess.check_call(
            [
                pdfimages,
                "-f",
                str(page_num),
                "-l",
                str(page_num),
                "-png",
                "-j",
                str(pdf_path),
                str(root),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **subprocess_kwargs(),
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        logger.warning(
            "pdfimages extract failed for page %s: %s", page_num, exc
        )
        return []

    saved = sorted(
        p for p in output_dir.glob(f"{prefix}_{page_num:04d}*") if p.is_file()
    )
    if not skip_logos:
        return saved

    page_images = list(page_images or [])
    by_stream = {img.stream_index: img for img in page_images if img.stream_index >= 0}
    by_num = {img.num: img for img in page_images}
    use_stream = bool(by_stream)
    meaningful: List[Path] = []
    for path in saved:
        idx = _image_index_from_name(path)
        info = None
        is_mask_file = False
        if use_stream:
            if idx is not None and idx not in by_stream:
                # O pdfimages numera máscaras e stencils, que não têm imagem
                # de conteúdo nessa posição do fluxo.
                is_mask_file = True
            elif idx is not None:
                info = by_stream.get(idx)
        else:
            info = by_num.get(idx) if idx is not None else None
            if info is None and idx is not None:
                info = by_num.get(idx + 1)
        skip = is_mask_file or path.stat().st_size < 2048
        if not skip and info is not None and (
            info.is_logo_or_icon()
            or info.is_banner_or_footer_image()
            or not info.is_content_figure()
        ):
            skip = True
        if not skip and info is None and _file_looks_like_logo(path):
            skip = True
        if skip:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            continue
        meaningful.append(path)
    return meaningful


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

def _count_horizontal_strips(images: Sequence[PageImageInfo]) -> int:
    count = 0
    for img in images:
        if (
            img.width >= GOVBR_STRIP_MIN_WIDTH
            and img.height <= GOVBR_STRIP_MAX_HEIGHT
            and img.width > img.height * 2
        ):
            count += 1
    return count


def _infer_subtype(
    page_class: str,
    images: Sequence[PageImageInfo],
    content_images: Sequence[PageImageInfo],
    strip_count: int,
) -> str:
    if page_class == "hybrid":
        return "petition_hybrid"
    if page_class == "native":
        return "native_text"

    for img in content_images:
        if img.height >= PRINT_MIN_HEIGHT and img.aspect_hw >= PRINT_MIN_ASPECT:
            return "print_chat"

    if strip_count >= GOVBR_MIN_STRIPS:
        return "govbr_strip_id"

    if any(img.is_full_page_scan() for img in content_images):
        return "a4_scan"

    if not content_images:
        # Overlay-only text + logos, or text converted to vector outlines.
        return "vector_outline"

    if content_images or images:
        return "image_page"
    return "unknown"


def classify_page(
    page_num: int,
    raw_text: str,
    page_images: Sequence[PageImageInfo],
    *,
    residual_native_chars: int = 200,
    residual_hybrid_chars: int = 120,
    force_image_ocr: bool = False,
    doc_kind: Optional[str] = None,
    sumario_tipo: Optional[str] = None,
    sumario_titulo: Optional[str] = None,
    is_petition_like: bool = False,
) -> PageClassification:
    """Classify a single physical page."""
    residual_text, stamp = strip_pje_boilerplate(raw_text or "")
    residual_chars = len(residual_text)
    raw_chars = len((raw_text or "").strip())
    overlay_only = residual_is_overlay_only(residual_text, residual_native_chars)

    all_imgs = list(page_images)
    strip_count = _count_horizontal_strips(all_imgs)
    if strip_count >= GOVBR_MIN_STRIPS and overlay_only:
        for img in all_imgs:
            if img.is_govbr_strip():
                img.in_govbr_stack = True

    has_blank_scan = any(img.is_blank_page_image() for img in all_imgs)
    content_images = [
        img
        for img in all_imgs
        if (
            img.is_content_figure()
            and not img.is_blank_page_image()
            and not img.is_text_line_slice()
        )
    ]
    has_full_page = any(img.is_full_page_scan() for img in content_images)
    has_content_figures = bool(content_images)
    max_coverage = max((img.coverage for img in content_images), default=0.0)

    # SUMÁRIO may flag forms that are often scanned (TRCT, CCT, etc.). Only force
    # full-page OCR when the residual text layer is missing or unusable — a good
    # native layer (common on later CCT pages) must stay native/hybrid.
    usable_residual = residual_text_is_usable(
        residual_text, min_chars=residual_native_chars
    )
    if has_full_page and usable_residual and embedded_ocr_is_corrupted(raw_text, residual_text):
        usable_residual = False
    _ = residual_hybrid_chars  # kept for API compat; usability uses native floor

    _ = is_petition_like  # kept for API compat; usable text + figures is always hybrid
    if force_image_ocr and not usable_residual:
        page_class = "image_page"
    elif overlay_only and has_blank_scan and not has_content_figures:
        # Carimbo sobre um scan bitonal vazio: não há texto a recuperar e o
        # OCR+VLM gastaria segundos para descrever uma página em branco.
        page_class = "native"
    elif residual_covers_sparse_scan(residual_text, content_images):
        # Scan esparso (ex.: só o número AIRR) cuja camada de texto já traz
        # o mesmo conteúdo — OCR pela GPU só repetiria o pdftotext.
        page_class = "native"
    elif overlay_only:
        # Either overlay+figures (scanned/photo) or no text/figures (vector form)
        page_class = "image_page"
    elif usable_residual:
        if has_content_figures:
            if (
                all(img.is_full_page_scan() for img in content_images)
                and residual_chars >= 400
                and len(_RESIDUAL_WORD_RE.findall(residual_text)) >= 50
            ):
                page_class = "native"
            else:
                page_class = "hybrid"
        else:
            page_class = "native"
    elif residual_chars >= residual_native_chars and not has_full_page:
        # Long residual that failed usability (encoding soup) without a full-page
        # scan: OCR only when there are content figures; else keep native.
        page_class = "image_page" if has_content_figures else "native"
    else:
        page_class = "image_page" if has_content_figures else "native"

    subtype = _infer_subtype(page_class, all_imgs, content_images, strip_count)

    return PageClassification(
        page=page_num,
        page_class=page_class,
        subtype=subtype,
        residual_chars=residual_chars,
        raw_chars=raw_chars,
        max_image_coverage=round(max_coverage, 4),
        image_count=len(content_images),
        strip_count=strip_count,
        stamp=stamp,
        residual_text=residual_text,
        images=list(all_imgs),
        content_images=list(content_images),
        force_image_ocr=force_image_ocr,
        doc_kind=doc_kind,
        sumario_tipo=sumario_tipo,
        sumario_titulo=sumario_titulo,
    )


def classify_pdf_pages(
    pdf_path: str | Path,
    page_texts: Sequence[str],
    *,
    residual_native_chars: int = 200,
    residual_hybrid_chars: int = 120,
    sumario: Optional[Dict] = None,
    full_page_coverage: float = 0.40,  # kept for API compat; geometry used instead
    medium_figure_coverage: float = 0.08,
    layouts_out: Optional[Dict[int, Any]] = None,
) -> List[PageClassification]:
    """Classify every physical page given pdftotext output per page."""
    from core.pje_sumario import (
        extract_stamp_document_ids,
        is_letterhead_preserved_tipo,
        resolve_entry_for_page,
        tipo_to_kind,
    )

    _ = full_page_coverage, medium_figure_coverage  # legacy knobs unused

    pdf_path = Path(pdf_path)
    all_images = list_pdf_images(pdf_path)
    mark_repeated_images(all_images, min_pages=3)

    by_page: Dict[int, List[PageImageInfo]] = {}
    for img in all_images:
        by_page.setdefault(img.page, []).append(img)

    layout_candidate_pages: List[int] = []
    for idx, text in enumerate(page_texts, start=1):
        p_imgs = by_page.get(idx)
        if not p_imgs:
            continue
        residual_preview, _ = strip_pje_boilerplate(text or "")
        if residual_is_overlay_only(residual_preview, residual_native_chars):
            continue
        non_scan_fig = any(
            not img.is_repeated_chrome
            and not img.is_logo_or_icon()
            and not img.is_blank_page_image()
            and not img.is_text_line_slice()
            and not img.is_full_page_scan()
            for img in p_imgs
        )
        borderline_full_scan = (
            any(img.is_full_page_scan() and not img.is_blank_page_image() for img in p_imgs)
            and len(residual_preview) < 400
        )
        if non_scan_fig or borderline_full_scan:
            layout_candidate_pages.append(idx)

    try:
        from core.page_layout import attach_image_positions, load_pdf_layouts_for_pages

        layouts = load_pdf_layouts_for_pages(pdf_path, layout_candidate_pages)
        attach_image_positions(all_images, layouts)
        if layouts_out is not None:
            layouts_out.update(layouts)
    except Exception as exc:
        logger.debug("Page layout attach skipped: %s", exc)

    sumario = sumario or {}
    results: List[PageClassification] = []
    for idx, text in enumerate(page_texts, start=1):
        stamp_preview = extract_pje_stamp(text or "")
        entry = resolve_entry_for_page(stamp_preview.signature_ids, sumario)
        # Carimbo antigo não entra na classificação de OCR. Serve só para
        # reconhecer intimação e ato judicial e preservá-los no corte de timbre.
        preserved_entry = entry
        if preserved_entry is None:
            preserved_entry = resolve_entry_for_page(
                stamp_preview.stamp_document_ids or extract_stamp_document_ids(text or ""),
                sumario,
            )
        exempt = bool(
            preserved_entry
            and is_letterhead_preserved_tipo(preserved_entry.tipo)
        )
        force = bool(entry and entry.is_force_image_form())
        petition = bool(entry and entry.is_petition_like())
        kind = None
        tipo = None
        titulo = None
        if entry:
            tipo = entry.tipo
            titulo = entry.titulo
            kind = tipo_to_kind(entry.tipo, entry.titulo)
            # Documento Diverso / generic → don't force; leave kind None for OCR fallback
            if entry.is_generic() and not entry.is_force_image_form():
                force = False
                kind = None

        classified = classify_page(
            idx,
            text,
            by_page.get(idx, []),
            residual_native_chars=residual_native_chars,
            residual_hybrid_chars=residual_hybrid_chars,
            force_image_ocr=force,
            doc_kind=kind,
            sumario_tipo=tipo,
            sumario_titulo=titulo,
            is_petition_like=petition,
        )
        classified.letterhead_exempt = exempt
        results.append(classified)
    return results
